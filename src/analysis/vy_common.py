"""Hàm dùng chung cho các script phần việc của Vy (src/vy_*.py).

Quy tắc: mọi bảng/hình ghi ra results/members/vy/ CHỈ chứa ID, nhãn, số liệu, từ đơn lẻ — KHÔNG chứa câu bình luận.
File có câu bình luận (bài gán nhãn) chỉ ghi dạng .xlsx (bị .gitignore) và không đưa lên công cụ online.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]  # src/
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
from data import load_fa_dev, load_train  # noqa: E402,F401
from metrics import HATE_CLASSES, f1_per_class, macro_f1  # noqa: E402,F401

OUT = ROOT / "results" / "members" / "vy"
TABLES = OUT / "tables"
FIGS = OUT / "figures"
PROBS_DIR = ROOT / "results" / "probs"
PREDS_DIR = ROOT / "results" / "preds"
ANNOT = ROOT / "annotations"          # file .xlsx gán nhãn (bị .gitignore)
PROB_COLS = ["p_no", "p_implicit", "p_explicit"]          # cùng định dạng với train_transformer.py (Thơ)
PROB_LABELS = ["no", "yes_implicit", "yes_explicit"]      # thứ tự tương ứng PROB_COLS
LANGS = ["EN", "IT", "NL"]

for d in (TABLES, FIGS, ANNOT):
    d.mkdir(parents=True, exist_ok=True)


def save_table(df: pd.DataFrame, name: str, index: bool = False, floatfmt: int = 4) -> None:
    """Ghi cả .csv (đọc bằng máy) và .md (dán vào báo cáo)."""
    df.to_csv(TABLES / f"{name}.csv", index=index, encoding="utf-8")
    t = df.reset_index() if index else df
    t = t.copy()
    for c in t.columns:
        if pd.api.types.is_float_dtype(t[c]):
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    lines = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
    (TABLES / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def probs_to_pred(p: np.ndarray, implicit_shift: float = 0.0) -> np.ndarray:
    """p: (n, 3) theo PROB_COLS. Cộng hằng số vào cột implicit rồi argmax."""
    q = p.copy()
    q[:, 1] += implicit_shift
    return np.array(PROB_LABELS)[q.argmax(1)]


def scores(y_true, y_pred, langs=None) -> dict:
    out = {"macro_f1": macro_f1(y_true, y_pred)}
    out.update({f"f1_{k}": v for k, v in f1_per_class(y_true, y_pred).items()})
    if langs is not None:
        y_true, y_pred, langs = map(np.asarray, (y_true, y_pred, langs))
        for l in LANGS:
            m = langs == l
            if m.any():
                out[f"macro_f1_{l}"] = macro_f1(y_true[m], y_pred[m])
    return out


def parse_run_id(stem: str) -> dict:
    """E0__vy__tfidf_lr+demoji__none__EN-IT-NL__f0__s0 -> dict."""
    p = stem.split("__")
    if len(p) != 7:
        return {"run_id": stem}
    return {"run_id": stem, "exp_id": p[0], "member": p[1], "model": p[2], "context": p[3],
            "train_langs": p[4], "fold": p[5][1:], "seed": p[6][1:]}


def config_name(r: dict) -> str:
    return f"{r['exp_id']}|{r['member']}|{r['model']}|{r['context']}|{r['train_langs']}"


# ---------- đọc preds / probs của các run ----------
def list_runs(kind: str = "preds") -> pd.DataFrame:
    """Mọi file results/<kind>/*.csv -> bảng (run_id, exp_id, member, model, context, train_langs, fold, seed, path)."""
    d = PREDS_DIR if kind == "preds" else PROBS_DIR
    rows = [{**parse_run_id(p.stem), "path": p} for p in sorted(d.glob("*.csv"))]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.dropna(subset=["model"])
    df["config"] = df.apply(lambda r: config_name(r), axis=1)
    return df


def xlmr_majority(context: str = "none", pattern: str = "xlm-roberta", config: str | None = None,
                  verbose: bool = True) -> pd.Series:
    """Dự đoán đa số 3 seed của XLM-R (chỉ các fold số). Trả Series ID -> nhãn; rỗng nếu chưa có preds.

    Nhiều cấu hình XLM-R (vd 4 epoch cũ, 8 epoch mới) -> lấy `config` nếu cho, không thì cấu hình có nhiều run nhất.
    Hoà (3 seed đoán 3 nhãn khác nhau) -> lấy nhãn của seed nhỏ nhất.
    """
    runs = list_runs("preds")
    if runs.empty:
        return pd.Series(dtype=str)
    runs = runs[runs["model"].str.contains(pattern, case=False) & (runs["context"] == context)
                & (runs["fold"] != "full")]
    if config is not None:
        runs = runs[runs["config"] == config]
    if runs.empty:
        if verbose:
            print(f"!!! Chưa có preds XLM-R (context={context}) trong results/preds/")
        return pd.Series(dtype=str)
    if config is None:                      # mặc định: cấu hình train EN+IT+NL (không lấy E4 train riêng 1 ngôn ngữ)
        full = runs[runs["train_langs"] == "EN-IT-NL"]
        runs = full if not full.empty else runs
    best = runs["config"].value_counts().index[0]
    runs = runs[runs["config"] == best]
    out = []
    for fold, g in runs.groupby("fold"):
        g = g.sort_values("seed")
        p = pd.concat([pd.read_csv(r.path, dtype=str).set_index("StereoQueerEval_id")["pred"].rename(r.seed)
                       for r in g.itertuples()], axis=1)
        p = p[p.index.str.startswith("training_")]
        maj = p.apply(lambda row: row.value_counts().index[0] if row.value_counts().iloc[0] > 1 else row.iloc[0],
                      axis=1)
        out.append(maj)
        if verbose:
            print(f"XLM-R đa số: {best} | fold {fold} | seeds {list(g['seed'])} | {len(maj)} câu")
    return pd.concat(out)


def tfidf_oof(member: str = "vy", model: str = "tfidf_lr", context: str = "none", exp: str = "E0") -> pd.Series:
    """Dự đoán out-of-fold của TF-IDF (5 fold) -> Series ID -> nhãn (chỉ câu train)."""
    ps = [PREDS_DIR / f"{exp}__{member}__{model}__{context}__EN-IT-NL__f{f}__s0.csv" for f in range(5)]
    if not all(p.exists() for p in ps):
        ps = [PREDS_DIR / f"E0__khiem__tfidf_lr__none__EN-IT-NL__f{f}__s0.csv" for f in range(5)]
    p = pd.concat([pd.read_csv(x, dtype=str) for x in ps]).set_index("StereoQueerEval_id")["pred"]
    return p[p.index.str.startswith("training_")]
