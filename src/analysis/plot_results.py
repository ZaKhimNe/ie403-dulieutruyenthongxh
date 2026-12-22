"""Bảng + biểu đồ cột macro-F1 (trung bình ± độ lệch chuẩn qua các (fold, seed)) cho slide.

Chỉ đọc results/runs/*.json (không cần dữ liệu gốc). Chạy sau: git pull.

Ví dụ:
    python src/analysis/plot_results.py --exp E0,E1 --folds 0,1          # so cấu hình, cùng tập fold
    python src/analysis/plot_results.py --exp E0,E1,E2 --folds 0,1,2,3,4  # con số chính thức 5 fold
    python src/analysis/plot_results.py --e4 --folds 0,1                  # E4: train 1 ngôn ngữ vs gộp (dòng E1 XLM-R)

Đầu ra: results/figures/<tên>.png + .md (chỉ có điểm, được commit nếu nhóm muốn).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from summarize import CONFIG_KEYS, RESULTS_DIR, load_runs  # noqa: E402

LANGS = ["EN", "IT", "NL", "FA"]
BTC = {"EN": 0.4418, "IT": 0.5033, "NL": 0.4515, "FA": 0.4219}   # Qwen2.5-7B zero-shot
# dataviz/palette.md: 8 màu categorical theo thứ tự cố định, chữ dùng màu chữ
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#8f62d6", "#c46b00"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
XLMR = "FacebookAI/xlm-roberta-large"


def stats(df: pd.DataFrame, metrics) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(CONFIG_KEYS, dropna=False, sort=False):
        r = dict(zip(CONFIG_KEYS, key))
        r["n"] = len(g)
        for m in metrics:
            v = pd.to_numeric(g[m], errors="coerce").dropna()
            r[m] = v.mean() if len(v) else np.nan
            r[m + "_sd"] = v.std(ddof=1) if len(v) > 1 else 0.0
        rows.append(r)
    return pd.DataFrame(rows)


def label(t: pd.DataFrame) -> list[str]:
    """Tên ngắn: chỉ giữ các trường khác nhau giữa các dòng."""
    t = t.assign(model=t["model"].astype(str).str.split("/").str[-1])
    keys = [k for k in ["exp_id", "model", "context", "train_langs"] if t[k].nunique() > 1] or ["exp_id"]
    return [" · ".join(str(r[k]) for k in keys) for _, r in t.iterrows()]


def fmt(m, sd, n):
    return "–" if pd.isna(m) else (f"{m:.4f}" if n == 1 else f"{m:.4f} ± {sd:.4f}")


def to_md(t: pd.DataFrame, names, metrics) -> str:
    cols = ["cấu hình", "n"] + metrics
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for nm, (_, r) in zip(names, t.iterrows()):
        lines.append("| " + " | ".join([nm, str(r["n"])] + [fmt(r[m], r[m + "_sd"], r["n"]) for m in metrics]) + " |")
    return "\n".join(lines)


def grouped_bars(t: pd.DataFrame, names, groups, title, path: Path, btc=True, overall=None):
    import matplotlib.pyplot as plt

    k = len(t)
    if k > len(CAT):
        sys.exit(f"{k} cấu hình > {len(CAT)} màu: lọc bớt bằng --exp/--folds")
    width = min(0.8 / k, 0.22)
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(max(6.5, 1.6 * len(groups) + 0.5 * k), 4))
    for i, (nm, (_, r)) in enumerate(zip(names, t.iterrows())):
        means = [r[g] for g in groups]
        sds = [r[g + "_sd"] for g in groups]
        xs = x - 0.4 + width * (i + 0.5) + (0.8 - width * k) / 2
        ax.bar(xs, means, width * 0.92, yerr=sds, color=CAT[i], label=nm, zorder=2,
               error_kw=dict(ecolor=TEXT2, elinewidth=1, capsize=2.5))
        for xi, m, sd in zip(xs, means, sds):
            if not pd.isna(m) and k <= 4:          # nhiều cột thì bỏ số trên cột (đã có bảng .md)
                ax.text(xi, m + (sd if not pd.isna(sd) else 0) + 0.012, f"{m:.2f}", ha="center",
                        fontsize=7.5, color=TEXT)
    if btc:
        for xi, g in zip(x, groups):
            lang = g.replace("macro_f1_", "")
            if lang in BTC:
                ax.hlines(BTC[lang], xi - 0.42, xi + 0.42, colors=TEXT, linestyles=(0, (3, 2)), linewidth=1.2, zorder=3)
        ax.plot([], [], color=TEXT, linestyle=(0, (3, 2)), linewidth=1.2, label="mốc BTC (Qwen2.5-7B zero-shot)")
    ax.set_xticks(x, [g.replace("macro_f1_", "").replace("macro_f1", "tổng") for g in groups], color=TEXT2)
    ax.set_ylabel("macro-F1", color=TEXT2)
    top = np.nanmax([t[g].max() + t[g + "_sd"].fillna(0).max() for g in groups])
    ax.set_ylim(0, min(1, max(top, max(BTC.values())) + 0.1))
    ax.grid(axis="y", color=GRID, zorder=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2, length=0)
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0), labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", default=str(RESULTS_DIR / "runs"))
    ap.add_argument("--exp", default=None, help="ví dụ E0,E1")
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--e4", action="store_true", help="bảng chéo ngôn ngữ E4 + dòng gộp EN,IT,NL của E1 XLM-R")
    ap.add_argument("--out", default=str(Path(RESULTS_DIR) / "figures"))
    ap.add_argument("--name", default=None, help="tên file đầu ra")
    a = ap.parse_args()

    df = load_runs(Path(a.runs_dir))
    if df.empty:
        sys.exit("Chưa có run nào")
    folds = a.folds.split(",")
    df = df[df["fold"].isin(folds)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = ["macro_f1_" + l for l in LANGS]
    ftag = "f" + "".join(folds)

    if a.e4:
        e4 = df[(df["exp_id"] == "E4")]
        pooled = df[(df["exp_id"] == "E1") & (df["model"] == XLMR) & (df["context"] == "none")
                    & (df["train_langs"] == "EN,IT,NL")]
        if not pooled.empty and not e4.empty:
            hp = set(e4["hparams"]) & set(pooled["hparams"])
            if not hp:
                print(f"!!! hparams E4 {set(e4['hparams'])} khác E1 {set(pooled['hparams'])}: so sánh không công bằng")
        t = stats(pd.concat([e4, pooled]), ["macro_f1"] + metrics)
        if t.empty:
            sys.exit("Chưa có run E4/E1 trên các fold này")
        order = {"EN": 0, "IT": 1, "NL": 2, "EN,IT,NL": 3}
        t = t.assign(_o=t["train_langs"].map(order)).sort_values("_o").drop(columns="_o").reset_index(drop=True)
        names = [("train " + r["train_langs"].replace(",", "+")) + (" (E1)" if r["exp_id"] == "E1" else "")
                 for _, r in t.iterrows()]
        name = a.name or f"E4_cross_lingual_{ftag}"
        lines = [f"# E4: ngôn ngữ train → macro-F1 từng ngôn ngữ (fold {a.folds})\n",
                 "Hàng = ngôn ngữ train, cột = ngôn ngữ chấm. Đường chéo = cùng ngôn ngữ; ngoài đường chéo = chuyển giao chéo.\n",
                 to_md(t, names, ["macro_f1"] + metrics)]
        pooled_row = t[t["train_langs"] == "EN,IT,NL"]
        if len(pooled_row):
            p = pooled_row.iloc[0]
            lines.append("\n## Gộp 3 ngôn ngữ lợi hơn train riêng bao nhiêu (gộp − cùng ngôn ngữ)\n")
            lines.append("| ngôn ngữ chấm | train riêng | gộp | chênh |\n|---|---|---|---|")
            for l in ["EN", "IT", "NL"]:
                s = t[t["train_langs"] == l]
                if len(s):
                    a_, b_ = s.iloc[0][f"macro_f1_{l}"], p[f"macro_f1_{l}"]
                    lines.append(f"| {l} | {a_:.4f} | {b_:.4f} | {b_ - a_:+.4f} |")
            lines.append("\n## FA (không có train FA): train riêng từng ngôn ngữ vs gộp\n")
            lines.append("| train | FA |\n|---|---|")
            for nm, (_, r) in zip(names, t.iterrows()):
                lines.append(f"| {nm} | {fmt(r['macro_f1_FA'], r['macro_f1_FA_sd'], r['n'])} |")
        (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        grouped_bars(t, names, metrics, f"E4 · XLM-R large · train 1 ngôn ngữ vs gộp (fold {a.folds})",
                     out / f"{name}.png")
    else:
        if a.exp:
            df = df[df["exp_id"].isin(a.exp.split(","))]
        t = stats(df, ["macro_f1"] + metrics)
        if t.empty:
            sys.exit("Không có run nào khớp --exp/--folds")
        t = t.sort_values(["exp_id", "macro_f1"], ascending=[True, False]).reset_index(drop=True)
        names = label(t)
        name = a.name or f"{(a.exp or 'all').replace(',', '-')}_{ftag}"
        (out / f"{name}.md").write_text(f"# macro-F1 (fold {a.folds}), trung bình ± độ lệch chuẩn qua (fold, seed)\n\n"
                                        + to_md(t, names, ["macro_f1"] + metrics) + "\n", encoding="utf-8")
        grouped_bars(t, names, ["macro_f1"] + metrics, f"macro-F1 theo ngôn ngữ (fold {a.folds})", out / f"{name}.png")
    print(open(out / f"{name}.md", encoding="utf-8").read())
    print(f"Đã ghi {out / name}.png và .md")


if __name__ == "__main__":
    main()
