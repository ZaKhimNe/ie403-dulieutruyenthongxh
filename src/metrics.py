"""Chấm điểm Subtask B giống hệt script BTC (evaluation/task_b_evaluation.py).

- Nhãn dạng CHUỖI: "no", "yes_explicit", "yes_implicit".
- f1_score(labels=HATE_CLASSES, average="macro", zero_division=0): lớp vắng mặt vẫn được tính (F1 = 0).
- Thêm: F1 từng lớp, macro-F1 từng ngôn ngữ, confusion matrix.

Tự kiểm tra: python src/metrics.py
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

HATE_CLASSES = ["no", "yes_explicit", "yes_implicit"]   # đúng thứ tự trong script BTC
LANGS_ALL = ["EN", "IT", "NL", "FA"]


def macro_f1(y_true, y_pred) -> float:
    """Y hệt evaluate_task_b_macro_f1 của BTC."""
    return float(f1_score(list(y_true), list(y_pred), labels=HATE_CLASSES, average="macro", zero_division=0))


def f1_per_class(y_true, y_pred) -> dict[str, float]:
    s = f1_score(list(y_true), list(y_pred), labels=HATE_CLASSES, average=None, zero_division=0)
    return {c: float(v) for c, v in zip(HATE_CLASSES, s)}


def macro_f1_by_lang(y_true, y_pred, langs) -> dict[str, float]:
    y_true, y_pred, langs = np.asarray(y_true), np.asarray(y_pred), np.asarray(langs)
    return {l: macro_f1(y_true[langs == l], y_pred[langs == l]) for l in LANGS_ALL if (langs == l).any()}


def confusion(y_true, y_pred) -> list[list[int]]:
    """Hàng = nhãn thật, cột = nhãn đoán, theo thứ tự HATE_CLASSES."""
    return confusion_matrix(list(y_true), list(y_pred), labels=HATE_CLASSES).tolist()


def full_report(y_true, y_pred, langs=None) -> dict:
    out = {"macro_f1": macro_f1(y_true, y_pred), "f1_per_class": f1_per_class(y_true, y_pred),
           "confusion": confusion(y_true, y_pred), "n": len(y_true),
           "pred_classes": sorted(set(y_pred))}
    if langs is not None:
        out["macro_f1_by_lang"] = macro_f1_by_lang(y_true, y_pred, langs)
    return out


def run_scores(held_true=None, held_pred=None, held_langs=None, fa_true=None, fa_pred=None) -> dict:
    """Điểm phẳng để ghi vào results/runs/*.json (fold giữ lại + FA dev)."""
    out = {}
    if held_true is not None:
        out["macro_f1"] = macro_f1(held_true, held_pred)
        out.update({f"f1_{c}": v for c, v in f1_per_class(held_true, held_pred).items()})
        out.update({f"macro_f1_{l}": v for l, v in macro_f1_by_lang(held_true, held_pred, held_langs).items()})
        out["confusion"] = confusion(held_true, held_pred)
        out["pred_classes"] = sorted(set(held_pred))
    if fa_true is not None:
        out["macro_f1_FA"] = macro_f1(fa_true, fa_pred)
        out.update({f"FA_f1_{c}": v for c, v in f1_per_class(fa_true, fa_pred).items()})
        out["FA_confusion"] = confusion(fa_true, fa_pred)
        out["FA_pred_classes"] = sorted(set(fa_pred))
    return out


def warn_single_class(pred, where: str) -> bool:
    """In cảnh báo nếu model chỉ đoán 1 lớp (dấu hiệu model sập)."""
    classes = sorted(set(pred))
    if len(classes) <= 1:
        print(f"!!! CẢNH BÁO [{where}]: model chỉ đoán 1 lớp {classes}. Kiểm tra lr, số epoch, fp16 (NaN?).")
        return True
    return False


def _official_fn():
    """Nạp hàm chấm của BTC (file in ra 1 dòng khi nạp, nên tắt stdout)."""
    import contextlib, importlib.util, io
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "evaluation" / "task_b_evaluation.py"
    spec = importlib.util.spec_from_file_location("task_b_evaluation", path)
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod.evaluate_task_b_macro_f1


if __name__ == "__main__":
    # 1) Ví dụ trong script BTC: phải ra 0.6000
    y_true = ["no", "yes_explicit", "yes_implicit", "no"]
    y_pred = ["no", "yes_explicit", "no", "no"]
    score = macro_f1(y_true, y_pred)
    print(f"Ví dụ BTC: {score:.4f} (mong đợi 0.6000)")
    assert f"{score:.4f}" == "0.6000"

    # 2) So với hàm của BTC trên 500 bộ ngẫu nhiên, gồm cả trường hợp model chỉ đoán 1-2 lớp
    official = _official_fn()
    rng = np.random.default_rng(0)
    for _ in range(500):
        n = int(rng.integers(1, 60))
        t = rng.choice(HATE_CLASSES, n).tolist()
        p = rng.choice(HATE_CLASSES[: int(rng.integers(1, 4))], n).tolist()
        assert abs(macro_f1(t, p) - official(t, p)) < 1e-12
    print("Khớp hàm BTC trên 500 bộ ngẫu nhiên: OK")
    print(full_report(y_true, y_pred, ["EN", "EN", "IT", "IT"]))
