"""ЛР4. FP32 проти INT8.

Модель ЛР3 → ONNX FP32 (перевірка відповідності PyTorch) → статична квантизація після навчання (INT8, QDQ) → якість на test
з парним порівнянням → діапазони каналів і дослід із потензорними вагами → затримка на CPU (B = 1, 1 потік).
Усі числа пунктів 1–5 і параметри середовища записуються в lab4_results.json; файли .onnx лягають у --out.

    uv run python lab4.py --model ../lab3/lab3_model.pt --split ../lab3/split.csv --data <тека з seg_train/ і seg_test/>

--skip-per-tensor не будує lab4_int8_per_tensor.onnx (пункт 4). Цей режим потрібен один раз: щоб побачити діапазони каналів
і записати прогноз у README до запуску досліду.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision
from onnx import numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torchvision import transforms as T
from torchvision.models import resnet18

LAB_DIR = Path(__file__).resolve().parent

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
CHECKPOINT_KEYS = {"state_dict", "regime", "seed", "classes", "img_size"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Контрольні числа з умови
EXPECTED_SPLIT = {"train": (1200, 11_993_084), "test": (1502, 33_351_444)}
EXPECTED_CALIB = {"n": 200, "name_sum": 1_921_470,
                  "per_class": {"buildings": 40, "forest": 35, "glacier": 36, "mountain": 33, "sea": 29, "street": 27}}
EXPECTED_CONV, EXPECTED_BN = 20, 0
MAX_LOGIT_DIFF = 1e-3

# Фіксовані налаштування
OPSET = 17
N_CALIB = 200
CALIB_SEED = 0
EVAL_BATCH = 64
QUANT_KWARGS = dict(quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)  # per_channel задається окремо
ROUNDS, WARMUP, MEASURED = 3, 20, 100
THREADS = 1


def check(cond: bool, msg: str) -> None:
    """Перевірка, яка не зникає під python -O: невідповідність контролю зупиняє команду."""
    if not cond:
        sys.exit(f"ПОМИЛКА: {msg}")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- дані

def read_split(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def name_sum(rows: list[dict]) -> int:
    return sum(int(Path(r["file"]).stem) for r in rows)


def image_path(data_root: Path, row: dict) -> Path:
    sub = "seg_train/seg_train" if row["part"] == "train" else "seg_test/seg_test"
    return data_root / sub / row["label"] / row["file"]


def eval_transform(img_size: int) -> T.Compose:
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def load_images(data_root: Path, rows: list[dict], tf) -> np.ndarray:
    """(N, 3, H, W) float32 у порядку rows."""
    out = None
    for i, r in enumerate(rows):
        with Image.open(image_path(data_root, r)) as im:
            x = tf(im.convert("RGB")).numpy()
        if out is None:
            out = np.empty((len(rows), *x.shape), np.float32)
        out[i] = x
    return out


def calibration_rows(train_rows: list[dict]) -> list[dict]:
    """Крок 1: train, відсортований за іменем файлу як рядком. Крок 2: перші 200 номерів перестановки rng(0)."""
    names = [r["file"] for r in train_rows]
    check(len(set(names)) == len(names), "імена файлів train не унікальні, сортування за іменем неоднозначне")
    ordered = sorted(train_rows, key=lambda r: r["file"])
    idx = np.random.default_rng(CALIB_SEED).permutation(len(ordered))[:N_CALIB]
    return [ordered[i] for i in idx]


# ---------------------------------------------------------------- модель і сесії

def load_model(path: Path) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    check(set(ckpt) == CHECKPOINT_KEYS, f"ключі {path.name}: {sorted(ckpt)} замість {sorted(CHECKPOINT_KEYS)}")
    check(list(ckpt["classes"]) == CLASSES, f"порядок класів {ckpt['classes']} не збігається з ЛР3")
    model = resnet18(weights=None)
    model.fc = torch.nn.Linear(512, len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def session_options() -> ort.SessionOptions:
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = THREADS
    # graph_optimization_level не змінюється: за замовчуванням ORT_ENABLE_ALL
    return so


def make_session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), sess_options=session_options(), providers=["CPUExecutionProvider"])


@torch.no_grad()
def torch_logits(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    return np.concatenate([model(torch.from_numpy(x[i:i + EVAL_BATCH])).numpy()
                           for i in range(0, len(x), EVAL_BATCH)])


def onnx_logits(sess: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    return np.concatenate([sess.run(["logits"], {"input": x[i:i + EVAL_BATCH]})[0]
                           for i in range(0, len(x), EVAL_BATCH)])


def op_counts(path: Path) -> dict[str, int]:
    return dict(sorted(Counter(n.op_type for n in onnx.load(str(path)).graph.node).items()))


def optimized_op_counts(path: Path) -> dict[str, int]:
    """Вузли графа після оптимізацій ORT (тих самих, що й у виміряній сесії). Окрема сесія, лише для діагностики:
    показує, чи злито пари DequantizeLinear → Conv → QuantizeLinear у цілочисельні ядра (QLinearConv тощо)."""
    with tempfile.TemporaryDirectory() as tmp:
        so = session_options()
        so.log_severity_level = 3  # без попередження про апаратно-залежний збережений граф
        so.optimized_model_filepath = str(Path(tmp) / "optimized.onnx")
        ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        return op_counts(Path(so.optimized_model_filepath))


def file_mb(path: Path) -> float:
    return path.stat().st_size / 1e6


# ---------------------------------------------------------------- квантизація

class ImageReader(CalibrationDataReader):
    """Калібрувальні зображення по одному, форма 1 × 3 × H × W."""

    def __init__(self, images: np.ndarray):
        self.images = images
        self.i = 0

    def get_next(self):
        if self.i >= len(self.images):
            return None
        x = self.images[self.i:self.i + 1]
        self.i += 1
        return {"input": x}

    def rewind(self):
        self.i = 0


def quantize(prep: Path, out: Path, calib: np.ndarray, per_channel: bool) -> float:
    t0 = time.perf_counter()
    quantize_static(str(prep), str(out), ImageReader(calib), per_channel=per_channel, **QUANT_KWARGS)
    return time.perf_counter() - t0


def output_range(int8_path: Path) -> dict:
    """Діапазон логітів, який може видати INT8-модель: вихідний QuantizeLinear (QUInt8, 0…255) з масштабом і нульовою
    точкою, оціненими калібруванням. Логіт за межами діапазону насичується до найближчої межі."""
    g = onnx.load(str(int8_path)).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    producer = {o: n for n in g.node for o in n.output}
    dq = producer["logits"]
    q = producer[dq.input[0]]
    check(dq.op_type == "DequantizeLinear" and q.op_type == "QuantizeLinear",
          f"вихід INT8-моделі: {q.op_type} → {dq.op_type}, очікувалось QuantizeLinear → DequantizeLinear")
    scale, zp = float(init[q.input[1]]), int(init[q.input[2]])
    return {"node": q.name, "scale": scale, "zero_point": zp, "min": (0 - zp) * scale, "max": (255 - zp) * scale}


def logit_change(z: np.ndarray, z_fp32: np.ndarray, rng: dict) -> dict:
    """|z − z_FP32| по всіх 1502 × 6 логітах і насичення логітів на межах вихідного діапазону."""
    d = np.abs(z - z_fp32)
    tol = 1e-3 * rng["scale"]
    saturated = (np.abs(z - rng["min"]) < tol) | (np.abs(z - rng["max"]) < tol)
    changed = z.argmax(1) != z_fp32.argmax(1)
    return {
        "max_abs": float(d.max()),
        "p99_abs": float(np.percentile(d, 99)),
        "median_abs": float(np.median(d)),
        "output_range": [rng["min"], rng["max"]],
        "fp32_test_logit_range": [float(z_fp32.min()), float(z_fp32.max())],
        "n_saturated_logits": int(saturated.sum()),
        "n_images_with_saturated_logit": int(saturated.any(1).sum()),
        "n_saturated_images_with_changed_class": int((saturated.any(1) & changed).sum()),
    }


# ---------------------------------------------------------------- якість

def quality_row(y: np.ndarray, logits: np.ndarray, fp32_pred: np.ndarray) -> dict:
    """macro-F1, accuracy, згода з FP32 і парне порівняння з FP32 (b, c, Δacc ± SE, вердикт за правилом 2√(b+c))."""
    pred = logits.argmax(1)
    n = len(y)
    ok_new, ok_ref = pred == y, fp32_pred == y
    b = int(np.sum(ok_new & ~ok_ref))  # варіант правий, FP32 помиляється
    c = int(np.sum(~ok_new & ok_ref))  # навпаки
    threshold = 2 * math.sqrt(b + c)
    exceeds = abs(b - c) > threshold
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(len(CLASSES))))),
        "accuracy": float(accuracy_score(y, pred)),
        "agreement_with_fp32": float(np.mean(pred == fp32_pred)),
        "n_disagree_with_fp32": int(np.sum(pred != fp32_pred)),
        "b": b,
        "c": c,
        "delta_acc": (b - c) / n,
        "se_delta_acc": math.sqrt(b + c) / n,
        "abs_b_minus_c": abs(b - c),
        "two_sqrt_b_plus_c": threshold,
        "differs_from_noise": exceeds,
        "verdict": ("не відрізняється від шуму" if not exceeds
                    else "INT8 краща за FP32" if b > c else "INT8 гірша за FP32"),
    }


# ---------------------------------------------------------------- діапазони каналів

def channel_ranges(fp32_path: Path) -> dict:
    """α_c = max|w| за елементами вихідного каналу c, r = max_c α_c / median_c α_c для кожного Conv."""
    g = onnx.load(str(fp32_path)).graph
    inits = {t.name: t for t in g.initializer}
    convs = []
    for node in g.node:
        if node.op_type != "Conv":
            continue
        w = numpy_helper.to_array(inits[node.input[1]])
        check(w.ndim == 4, f"{node.name}: ваги форми {w.shape}, очікувалось (C_out, C_in, kH, kW)")
        alpha = np.abs(w).reshape(w.shape[0], -1).max(axis=1)
        r = float(alpha.max() / np.median(alpha))
        convs.append({
            "node": node.name,
            "weight": node.input[1],
            "shape": list(w.shape),
            "alpha_max": float(alpha.max()),
            "alpha_median": float(np.median(alpha)),
            "alpha_min": float(alpha.min()),
            "r": r,
            "log2_r": math.log2(r),
            # найгірший канал цієї згортки: скільки бітів йому коштує спільний потензорний крок
            "log2_max_over_min": math.log2(float(alpha.max() / alpha.min())),
        })
    median_r = float(np.median([c["r"] for c in convs]))
    top3 = sorted(convs, key=lambda c: c["r"], reverse=True)[:3]
    return {
        "n_conv": len(convs),
        "convs": convs,
        "top3": [{"node": c["node"], "r": c["r"], "log2_r": c["log2_r"]} for c in top3],
        "median_r": median_r,
        "median_r_bits": math.log2(median_r),
    }


# ---------------------------------------------------------------- затримка

def measure_latency(sessions: dict[str, ort.InferenceSession], x: np.ndarray) -> dict:
    """Протокол пункту 5: у кожному з 3 раундів спершу FP32, потім INT8; 20 прогрівів, 100 вимірів.
    Вимір — один sess.run між двома зчитуваннями perf_counter."""
    feed = {"input": x}
    out_names = ["logits"]
    times = {name: [] for name in sessions}  # name → [раунд][вимір], секунди
    for _ in range(ROUNDS):
        for name, sess in sessions.items():
            for _ in range(WARMUP):
                sess.run(out_names, feed)
            buf = [0.0] * MEASURED
            for i in range(MEASURED):
                t0 = time.perf_counter()
                sess.run(out_names, feed)
                t1 = time.perf_counter()
                buf[i] = t1 - t0
            times[name].append(buf)

    res = {}
    for name, rounds in times.items():
        ms = np.asarray(rounds) * 1e3  # (3, 100)
        round_p50 = [float(np.percentile(r, 50)) for r in ms]
        res[name] = {
            "p50_ms": float(np.percentile(ms, 50)),
            "p95_ms": float(np.percentile(ms, 95)),
            "mean_ms": float(ms.mean()),
            "min_ms": float(ms.min()),
            "max_ms": float(ms.max()),
            "round_p50_ms": round_p50,
            "round_p50_range_ms": [min(round_p50), max(round_p50)],
            "all_ms": ms.tolist(),
        }
    return res


# ---------------------------------------------------------------- середовище

def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def on_ac_power() -> bool | None:
    """Чи підключено живлення під час вимірювання (None — не вдалося визначити)."""
    try:
        if sys.platform == "win32":
            class SYSTEM_POWER_STATUS(ctypes.Structure):
                _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                            ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                            ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
            s = SYSTEM_POWER_STATUS()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)) and s.ACLineStatus in (0, 1):
                return bool(s.ACLineStatus)
        elif sys.platform == "darwin":
            return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        else:
            online = [p.read_text().strip() for p in Path("/sys/class/power_supply").glob("*/online")]
            if online:
                return "1" in online
    except Exception:
        pass
    return None


def environment() -> dict:
    so = session_options()
    return {
        "cpu": cpu_name(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "providers": ["CPUExecutionProvider"],
        "intra_op_num_threads": so.intra_op_num_threads,
        "inter_op_num_threads": so.inter_op_num_threads,
        "graph_optimization_level": str(so.graph_optimization_level),
        "latency_batch_size": 1,
        "torch_num_threads_for_reference_logits": torch.get_num_threads(),
    }


# ---------------------------------------------------------------- команда

def fmt(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path, help="lab3_model.pt з ЛР3")
    ap.add_argument("--split", required=True, type=Path, help="split.csv з ЛР3")
    ap.add_argument("--data", required=True, type=Path, help="тека з seg_train/ і seg_test/ набору Intel")
    ap.add_argument("--out", type=Path, default=LAB_DIR, help="куди писати .onnx і lab4_results.json (типово lab4/)")
    ap.add_argument("--skip-per-tensor", action="store_true",
                    help="не будувати lab4_int8_per_tensor.onnx (для запису прогнозу до досліду)")
    args = ap.parse_args()
    t_start = time.perf_counter()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "lab4_fp32.onnx"
    prep_path = out_dir / "lab4_fp32_prep.onnx"
    int8_path = out_dir / "lab4_int8.onnx"
    pt_path = out_dir / "lab4_int8_per_tensor.onnx"
    sys.stdout.reconfigure(encoding="utf-8")  # Δ, ×, → у консолі Windows (cp1251)

    results: dict = {"command": sys.argv, "environment": environment(),
                     "inputs": {"model": str(args.model.resolve()), "model_sha256": sha256_file(args.model),
                                "split": str(args.split.resolve()), "split_sha256": sha256_file(args.split),
                                "data": str(args.data.resolve())}}
    env = results["environment"]
    print(f"{env['cpu']} | {env['os']} | Python {env['python']}, PyTorch {env['torch']}, "
          f"ONNX {env['onnx']}, ONNX Runtime {env['onnxruntime']}")

    # ---- контроль поділу
    rows = read_split(args.split)
    parts = {p: [r for r in rows if r["part"] == p] for p in ("train", "test")}
    split_ctrl = {p: {"count": len(v), "name_sum": name_sum(v), "expected": list(EXPECTED_SPLIT[p]),
                      "ok": (len(v), name_sum(v)) == EXPECTED_SPLIT[p]} for p, v in parts.items()}
    results["split_control"] = split_ctrl
    for p, c in split_ctrl.items():
        print(f"split {p}: {c['count']} / {c['name_sum']}  {'OK' if c['ok'] else 'НЕ ЗБІГАЄТЬСЯ'}")
        check(c["ok"], f"контроль поділу {p}: {c['count']} / {c['name_sum']} замість {EXPECTED_SPLIT[p]}")

    # ---- модель і дані
    model, ckpt = load_model(args.model)
    img_size = int(ckpt["img_size"])
    tf = eval_transform(img_size)
    results["model"] = {"regime": ckpt["regime"], "seed": int(ckpt["seed"]), "classes": list(ckpt["classes"]),
                        "img_size": img_size, "transform": repr(tf)}

    calib = calibration_rows(parts["train"])
    calib_ctrl = {"n": len(calib), "name_sum": name_sum(calib),
                  "per_class": {c: sum(r["label"] == c for r in calib) for c in CLASSES},
                  "files": [r["file"] for r in calib]}
    calib_ctrl["ok"] = all(calib_ctrl[k] == EXPECTED_CALIB[k] for k in ("n", "name_sum", "per_class"))
    results["calibration_control"] = calib_ctrl
    print(f"калібрування: {calib_ctrl['n']} зображень, сума імен {calib_ctrl['name_sum']}, "
          f"{calib_ctrl['per_class']}  {'OK' if calib_ctrl['ok'] else 'НЕ ЗБІГАЄТЬСЯ'}")
    check(calib_ctrl["ok"], "контроль калібрувальної вибірки не збігається з умовою")

    test_rows = parts["test"]
    y = np.array([CLASSES.index(r["label"]) for r in test_rows])
    t0 = time.perf_counter()
    test_x = load_images(args.data, test_rows, tf)
    calib_x = load_images(args.data, calib, tf)
    print(f"зображення: test {test_x.shape}, калібрування {calib_x.shape} ({time.perf_counter() - t0:.1f} с)")

    # ---- 1. експорт і перевірка відповідності
    dummy = torch.from_numpy(test_x[:1].copy())
    t0 = time.perf_counter()
    torch.onnx.export(model, (dummy,), str(fp32_path), dynamo=False, opset_version=OPSET,
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    export_s = time.perf_counter() - t0
    onnx.checker.check_model(str(fp32_path))

    z_pt = torch_logits(model, test_x)
    sess_fp32 = make_session(fp32_path)
    z_fp32 = onnx_logits(sess_fp32, test_x)
    fp32_pred = z_fp32.argmax(1)
    ops_fp32 = op_counts(fp32_path)
    pt_pred = z_pt.argmax(1)
    export = {
        "export_seconds": export_s,
        "max_abs_logit_diff": float(np.abs(z_fp32 - z_pt).max()),
        "argmax_agreement": float(np.mean(fp32_pred == pt_pred)),
        "macro_f1_pytorch": float(f1_score(y, pt_pred, average="macro", labels=list(range(len(CLASSES))))),
        "macro_f1_onnx_fp32": float(f1_score(y, fp32_pred, average="macro", labels=list(range(len(CLASSES))))),
        "accuracy_pytorch": float(accuracy_score(y, pt_pred)),
        "n_conv": ops_fp32.get("Conv", 0),
        "n_batchnorm": ops_fp32.get("BatchNormalization", 0),
        "op_counts": ops_fp32,
        "settings": {"dynamo": False, "opset_version": OPSET, "input_names": ["input"], "output_names": ["logits"],
                     "dynamic_axes": {"input": {"0": "batch"}, "logits": {"0": "batch"}}, "model_mode": "eval"},
    }
    results["export"] = export
    print(f"[1] експорт {export_s:.2f} с; max|Δz| = {export['max_abs_logit_diff']:.3e}; "
          f"збіг argmax {export['argmax_agreement']:.4f}; macro-F1 PyTorch {fmt(export['macro_f1_pytorch'])}, "
          f"ONNX {fmt(export['macro_f1_onnx_fp32'])}; Conv {export['n_conv']}, BN {export['n_batchnorm']}")
    check(export["max_abs_logit_diff"] < MAX_LOGIT_DIFF, "різниця логітів PyTorch і ONNX ≥ 1e-3")
    check(export["argmax_agreement"] == 1.0, "передбачені класи PyTorch і ONNX FP32 різняться")
    check(export["n_conv"] == EXPECTED_CONV and export["n_batchnorm"] == EXPECTED_BN,
          f"у графі {export['n_conv']} Conv і {export['n_batchnorm']} BatchNormalization")

    # ---- 2. калібрування й квантизація
    t0 = time.perf_counter()
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
    prep_s = time.perf_counter() - t0
    quant_s = quantize(prep_path, int8_path, calib_x, per_channel=True)
    results["quantization"] = {
        "pre_process_seconds": prep_s,
        "quantize_static_seconds": quant_s,
        "total_seconds": prep_s + quant_s,
        "settings": {"pre_process": "quant_pre_process(fp32, prep, skip_symbolic_shape=True)",
                     "quant_format": "QDQ", "activation_type": "QUInt8", "weight_type": "QInt8",
                     "per_channel": True, "calibrate_method": "MinMax", "other_arguments": "за замовчуванням",
                     "calibration_batch": [1, 3, img_size, img_size], "calibration_images": N_CALIB},
        "op_counts_int8": op_counts(int8_path),
        "optimized_op_counts_int8": optimized_op_counts(int8_path),
    }
    print(f"[2] quant_pre_process {prep_s:.2f} с, quantize_static {quant_s:.2f} с")

    # ---- 3. якість
    sess_int8 = make_session(int8_path)
    z_int8 = onnx_logits(sess_int8, test_x)
    fp32_row = quality_row(y, z_fp32, fp32_pred)
    int8_row = quality_row(y, z_int8, fp32_pred)
    p = fp32_row["accuracy"]
    se_single = math.sqrt(p * (1 - p) / len(y))
    results["quality"] = {
        "n": len(y),
        "batch_size": EVAL_BATCH,
        "fp32": fp32_row,
        "int8": int8_row,
        "se_single_model_accuracy": se_single,
        "se_ratio_single_over_paired": se_single / int8_row["se_delta_acc"] if int8_row["se_delta_acc"] else None,
        "logit_change_int8_vs_fp32": logit_change(z_int8, z_fp32, output_range(int8_path)),
    }
    for name, r in (("FP32", fp32_row), ("INT8", int8_row)):
        print(f"[3] {name}: macro-F1 {fmt(r['macro_f1'])}, acc {fmt(r['accuracy'])}, згода {fmt(r['agreement_with_fp32'])}, "
              f"b={r['b']} c={r['c']}, Δacc = {r['delta_acc']:+.4f} ± {r['se_delta_acc']:.4f} → {r['verdict']}")
    print(f"    SE однієї моделі √(p(1−p)/n) = {se_single:.4f}")

    # ---- 4. діапазони каналів і дослід із потензорними вагами
    ranges = channel_ranges(fp32_path)
    per_tensor = {"channel_ranges": ranges}
    print(f"[4] r: " + ", ".join(f"{t['node']} {t['r']:.2f}" for t in ranges["top3"])
          + f"; медіана за {ranges['n_conv']} згортками {ranges['median_r']:.2f} = {ranges['median_r_bits']:.2f} біта")
    if args.skip_per_tensor:
        per_tensor["run"] = None
        print("    дослід per_channel=False пропущено (--skip-per-tensor)")
    else:
        pt_s = quantize(prep_path, pt_path, calib_x, per_channel=False)
        z_pt8 = onnx_logits(make_session(pt_path), test_x)
        pt_row = quality_row(y, z_pt8, fp32_pred)
        pt_row["agreement_with_int8_per_channel"] = float(np.mean(z_pt8.argmax(1) == z_int8.argmax(1)))
        per_tensor["run"] = {"quantize_static_seconds": pt_s, "per_channel": False, "row": pt_row,
                             "file_mb": file_mb(pt_path),
                             "logit_change_vs_fp32": logit_change(z_pt8, z_fp32, output_range(pt_path))}
        print(f"    INT8 per-tensor: macro-F1 {fmt(pt_row['macro_f1'])}, acc {fmt(pt_row['accuracy'])}, "
              f"згода {fmt(pt_row['agreement_with_fp32'])}, b={pt_row['b']} c={pt_row['c']}, "
              f"Δacc = {pt_row['delta_acc']:+.4f} ± {pt_row['se_delta_acc']:.4f} → {pt_row['verdict']}")
    results["per_tensor_experiment"] = per_tensor

    # ---- 5. затримка
    del sess_fp32, sess_int8
    x1 = np.ascontiguousarray(test_x[:1])  # перше зображення test у порядку split.csv
    check(x1.shape == (1, 3, img_size, img_size) and x1.dtype == np.float32, f"вхід затримки {x1.shape} {x1.dtype}")
    sessions = {"fp32": make_session(fp32_path), "int8": make_session(int8_path)}  # створюються до вимірювання
    ac = on_ac_power()
    lat = measure_latency(sessions, x1)
    lat["fp32"]["file_mb"] = file_mb(fp32_path)
    lat["int8"]["file_mb"] = file_mb(int8_path)
    lo_f, hi_f = lat["fp32"]["round_p50_range_ms"]
    lo_i, hi_i = lat["int8"]["round_p50_range_ms"]
    measured = hi_i < lo_f or hi_f < lo_i
    results["latency"] = {
        "protocol": {"batch_size": 1, "threads": THREADS, "rounds": ROUNDS, "warmup_per_round": WARMUP,
                     "measured_per_round": MEASURED, "order_in_round": ["fp32", "int8"],
                     "input": "перше зображення test у порядку split.csv, float32 (1, 3, H, W)",
                     "timer": "time.perf_counter() навколо одного sess.run", "percentiles": "numpy.percentile, linear"},
        "on_ac_power": ac,
        "variants": lat,
        "speedup_p50": lat["fp32"]["p50_ms"] / lat["int8"]["p50_ms"],
        "speedup_p95": lat["fp32"]["p95_ms"] / lat["int8"]["p95_ms"],
        "size_ratio": lat["fp32"]["file_mb"] / lat["int8"]["file_mb"],
        "round_ranges_overlap": not measured,
        "change_measured": measured,
    }
    for name in ("fp32", "int8"):
        v = lat[name]
        print(f"[5] {name.upper()}: {v['file_mb']:.2f} МБ, p50 {v['p50_ms']:.2f} мс, p95 {v['p95_ms']:.2f} мс, "
              f"p50 за раундами " + " / ".join(f"{t:.2f}" for t in v["round_p50_ms"]))
    print(f"    прискорення p50 ×{results['latency']['speedup_p50']:.2f}, p95 ×{results['latency']['speedup_p95']:.2f}; "
          f"розмір ×{results['latency']['size_ratio']:.2f} менший; зміна затримки "
          f"{'виміряна' if measured else 'не виміряна (відрізки перетинаються)'}; живлення: {ac}")

    results["command_seconds"] = time.perf_counter() - t_start
    res_path = out_dir / "lab4_results.json"
    res_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {res_path}")


if __name__ == "__main__":
    main()
