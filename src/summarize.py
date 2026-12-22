"""Ghi và gom kết quả.

- Mỗi (fold, seed) = 1 file results/runs/<run_id>.json + 1 file results/preds/<run_id>.csv (StereoQueerEval_id, pred).
- Chạy thử (--limit) ghi vào results/smoke/ (bị .gitignore, không commit).
- Gom: python src/summarize.py [--exp E1] [--folds 0,1] [--md results/summary.md]
  -> bảng trung bình ± độ lệch chuẩn theo cấu hình (exp_id, model, context, train_langs, hparams).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Colab: đặt SQE_RESULTS_DIR trỏ vào Drive để mất kết nối không mất kết quả
RESULTS_DIR = Path(os.environ.get("SQE_RESULTS_DIR") or ROOT / "results")
CONFIG_KEYS = ["exp_id", "model", "context", "train_langs", "hparams"]
METRICS = ["macro_f1", "macro_f1_EN", "macro_f1_IT", "macro_f1_NL", "macro_f1_FA",
           "f1_no", "f1_yes_explicit", "f1_yes_implicit"]


def make_run_id(exp_id, member, model, context, train_langs, fold, seed) -> str:
    """Cố định theo cấu hình: chạy lại cùng cấu hình thì ghi đè, không bị đếm trùng."""
    langs = "-".join(train_langs) if isinstance(train_langs, (list, tuple)) else str(train_langs)
    return f"{exp_id}__{member}__{model.split('/')[-1]}__{context}__{langs}__f{fold}__s{seed}"


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def save_run(record: dict, preds: pd.DataFrame, smoke: bool = False, probs: pd.DataFrame | None = None) -> Path:
    """record phải có run_id. preds chỉ gồm 2 cột StereoQueerEval_id, pred (KHÔNG có nhãn gốc, KHÔNG có text).
    probs (tuỳ chọn): StereoQueerEval_id, p_no, p_implicit, p_explicit -> results/probs/<run_id>.csv."""
    assert list(preds.columns) == ["StereoQueerEval_id", "pred"], preds.columns
    base = RESULTS_DIR / "smoke" if smoke else RESULTS_DIR
    (base / "runs").mkdir(parents=True, exist_ok=True)
    (base / "preds").mkdir(parents=True, exist_ok=True)
    record = {**record, "git_commit": git_commit(), "finished_at": datetime.now().isoformat(timespec="seconds")}
    path = base / "runs" / f"{record['run_id']}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    preds.to_csv(base / "preds" / f"{record['run_id']}.csv", index=False, encoding="utf-8")
    if probs is not None:
        assert probs.columns[0] == "StereoQueerEval_id" and all(c.startswith("p_") for c in probs.columns[1:]), probs.columns
        (base / "probs").mkdir(parents=True, exist_ok=True)
        probs.to_csv(base / "probs" / f"{record['run_id']}.csv", index=False, encoding="utf-8")
    return path


def load_runs(runs_dir: Path = RESULTS_DIR / "runs") -> pd.DataFrame:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(runs_dir).glob("*.json"))]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in CONFIG_KEYS + METRICS:
        if c not in df:
            df[c] = None
    df["fold"] = df["fold"].astype(str)
    return df


def _fmt(s: pd.Series) -> str:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return "–"
    return f"{s.mean():.4f}" if len(s) == 1 else f"{s.mean():.4f} ± {s.std(ddof=1):.4f}"


def summarize(df: pd.DataFrame, folds=None) -> pd.DataFrame:
    """Gộp các run fold số (0–4). Run fold='full' (train toàn bộ, chỉ chấm FA) để riêng."""
    cv = df[df["fold"] != "full"]
    if folds is not None:
        cv = cv[cv["fold"].isin([str(f) for f in folds])]
    out = []
    for key, g in cv.groupby(CONFIG_KEYS, dropna=False, sort=False):
        row = dict(zip(CONFIG_KEYS, key))
        row["n"] = len(g)
        row["folds"] = ",".join(sorted(g["fold"].unique()))
        row["seeds"] = ",".join(sorted(g["seed"].astype(str).unique()))
        row["members"] = ",".join(sorted(g["member"].astype(str).unique()))
        row.update({m: _fmt(g[m]) for m in METRICS})
        row["_sort"] = pd.to_numeric(g["macro_f1"], errors="coerce").mean()
        out.append(row)
    if not out:
        return pd.DataFrame()
    return (pd.DataFrame(out).sort_values(["exp_id", "_sort"], ascending=[True, False])
            .drop(columns="_sort").reset_index(drop=True))


def to_markdown(t: pd.DataFrame) -> str:
    cols = list(t.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", default=str(RESULTS_DIR / "runs"))
    ap.add_argument("--exp", default=None, help="lọc exp_id, ví dụ E1 hoặc E1,E2")
    ap.add_argument("--folds", default=None, help="chỉ gộp các fold này, ví dụ 0,1 (để so cùng fold)")
    ap.add_argument("--md", default=None, help="ghi thêm bảng markdown, ví dụ results/summary.md")
    a = ap.parse_args()

    df = load_runs(Path(a.runs_dir))
    if df.empty:
        sys.exit(f"Chưa có file json nào trong {a.runs_dir}")
    if a.exp:
        df = df[df["exp_id"].isin(a.exp.split(","))]
    folds = a.folds.split(",") if a.folds else None
    t = summarize(df, folds)

    pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_colwidth", 40)
    print(f"Gộp {len(df)} file json. Mỗi ô: trung bình ± độ lệch chuẩn qua các (fold, seed).\n")
    show = ["exp_id", "model", "context", "train_langs", "hparams", "n", "folds", "seeds",
            "macro_f1", "macro_f1_EN", "macro_f1_IT", "macro_f1_NL", "macro_f1_FA"]
    print(t[show].to_string(index=False) if not t.empty else "(không có run CV nào)")
    if not t.empty:
        for exp, g in t.groupby("exp_id"):
            if g["folds"].nunique() > 1:
                print(f"\n!!! {exp}: các cấu hình chạy trên tập fold khác nhau -> so sánh bằng --folds (ví dụ --folds 0,1)")
        print("\nF1 từng lớp:")
        print(t[["exp_id", "model", "context", "train_langs", "f1_no", "f1_yes_explicit", "f1_yes_implicit"]]
              .to_string(index=False))

    full = df[df["fold"] == "full"]
    if not full.empty:
        print("\nTrain toàn bộ train -> chấm FA dev (fold = full):")
        print(full[["exp_id", "member", "model", "context", "train_langs", "macro_f1_FA"]].round(4).to_string(index=False))

    if a.md and not t.empty:
        Path(a.md).write_text("# Tổng hợp kết quả\n\n" + to_markdown(t[show]) + "\n", encoding="utf-8")
        print(f"\nĐã ghi {a.md}")


if __name__ == "__main__":
    main()
