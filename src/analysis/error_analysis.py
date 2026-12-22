"""Phân tích lỗi Subtask B từ results/preds (chạy trên máy, CẦN data/processed/train.csv).

Một "cấu hình" = phần run_id bỏ đuôi __f<fold>__s<seed>, ví dụ
    E0__khiem__tfidf_lr__none__EN-IT-NL
Script lấy mọi file results/preds/<cấu hình>__f<0-4>__s*.csv, chỉ giữ các dòng thuộc fold giữ lại
(dự đoán out-of-fold), gộp nhiều seed bằng bầu chọn đa số (hoà thì lấy seed nhỏ nhất).
FA: lấy run fold "full" nếu có (E0), không thì bầu chọn qua mọi run fold.

Ví dụ:
    python src/analysis/error_analysis.py --run E0__khiem__tfidf_lr__none__EN-IT-NL
    python src/analysis/error_analysis.py --run <cấu hình thắng> --compare E0__khiem__tfidf_lr__none__EN-IT-NL

Đầu ra trong analysis_local/<cấu hình>/ (thư mục tự có .gitignore = *, KHÔNG commit, KHÔNG gửi ra ngoài nhóm):
    numbers.md            chỉ có số (ma trận nhầm lẫn, tỉ lệ sai theo độ dài, so sánh) -> dùng cho báo cáo
    examples_PRIVATE.md   câu comment thật bị nhầm -> chỉ đọc trong nhóm
    confusion_by_lang.png, error_by_length.png
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from data import ID_COL, load_fa_dev, load_train  # noqa: E402
from metrics import HATE_CLASSES, macro_f1  # noqa: E402
from summarize import RESULTS_DIR, ROOT  # noqa: E402

SHORT = {"no": "no", "yes_explicit": "explicit", "yes_implicit": "implicit"}
LANG_ORDER = ["EN", "IT", "NL", "FA"]
LEN_BINS = [0, 5, 10, 20, 40, np.inf]
LEN_LABELS = ["1–5", "6–10", "11–20", "21–40", ">40"]
FILE_RE = re.compile(r"__f(?P<fold>[^_]+)__s(?P<seed>\d+)\.csv$")

# màu theo dataviz/palette.md (nhãn số luôn in bằng màu chữ, không dùng màu series)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
SEQ_BLUE = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be"]


# ---------------------------------------------------------------- đọc dự đoán
def _vote(g: pd.DataFrame) -> str:
    counts = g["pred"].value_counts()
    top = counts[counts == counts.max()].index
    return g[g["pred"].isin(top)].sort_values("seed")["pred"].iloc[0]


def load_config_preds(config: str, train: pd.DataFrame, fa: pd.DataFrame, preds_dir: Path) -> pd.DataFrame:
    files = sorted(preds_dir.glob(f"{config}__f*__s*.csv"))
    files = [f for f in files if FILE_RE.search(f.name) and f.name[: FILE_RE.search(f.name).start()] == config]
    if not files:
        sys.exit(f"Không thấy file nào khớp {preds_dir}/{config}__f*__s*.csv")
    fold_of = train.set_index(ID_COL)["fold"]
    held, fa_rows, full_fa = [], [], None
    for f in files:
        m = FILE_RE.search(f.name)
        fold, seed = m["fold"], int(m["seed"])
        p = pd.read_csv(f, dtype={ID_COL: str, "pred": str}, keep_default_na=False)
        p["seed"] = seed
        is_fa = p[ID_COL].isin(fa[ID_COL])
        if fold == "full":
            full_fa = p[is_fa]
            continue
        tr = p[~is_fa & p[ID_COL].isin(fold_of.index)]
        tr = tr[fold_of.loc[tr[ID_COL]].to_numpy() == int(fold)]      # chỉ dòng của fold giữ lại
        held.append(tr.assign(fold=int(fold)))
        fa_rows.append(p[is_fa])
    if not held:
        sys.exit(f"{config}: chỉ có run fold=full, không có dự đoán out-of-fold")
    held = pd.concat(held)
    folds = sorted(int(x) for x in held["fold"].unique())
    seeds = sorted(int(x) for x in held["seed"].unique())
    out = held.groupby(ID_COL).apply(_vote, include_groups=False).rename("pred").reset_index()
    fa_src = full_fa if full_fa is not None else pd.concat(fa_rows)
    if len(fa_src):
        fa_pred = fa_src.groupby(ID_COL).apply(_vote, include_groups=False).rename("pred").reset_index()
        out = pd.concat([out, fa_pred], ignore_index=True)
    print(f"{config}: {len(files)} file | fold {folds} | seed {seeds} | "
          f"FA từ {'run full' if full_fa is not None else 'bầu chọn các fold'}")
    return out, folds, seeds


def merge_gold(pred: pd.DataFrame, train: pd.DataFrame, fa: pd.DataFrame) -> pd.DataFrame:
    gold = pd.concat([train[[ID_COL, "lang", "yt_comment", "label_str"]],
                      fa[[ID_COL, "yt_comment", "label_str"]].assign(lang="FA")], ignore_index=True)
    df = pred.merge(gold, on=ID_COL, how="inner", validate="one_to_one")
    df["n_words"] = df["yt_comment"].str.split().str.len().fillna(0).astype(int)
    df["len_bin"] = pd.cut(df["n_words"], LEN_BINS, labels=LEN_LABELS, right=True, include_lowest=True)
    df["correct"] = df["pred"] == df["label_str"]
    return df


# ---------------------------------------------------------------- bảng
def confusion_table(d: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(d["label_str"], d["pred"]).reindex(index=HATE_CLASSES, columns=HATE_CLASSES, fill_value=0)
    t.index = [f"thật: {SHORT[c]}" for c in t.index]
    t.columns = [f"đoán: {SHORT[c]}" for c in t.columns]
    return t


def top_confusions(d: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    wrong = d[~d["correct"]]
    pairs = (wrong.groupby(["label_str", "pred"]).size().rename("n").reset_index()
             .sort_values("n", ascending=False))
    pairs["% số lỗi"] = (pairs["n"] / max(len(wrong), 1) * 100).round(1)
    pairs["% của lớp thật"] = [round(n / max((d["label_str"] == t).sum(), 1) * 100, 1)
                               for t, n in zip(pairs["label_str"], pairs["n"])]
    pairs["cặp"] = pairs["label_str"].map(SHORT) + " → " + pairs["pred"].map(SHORT)
    return pairs[["cặp", "n", "% số lỗi", "% của lớp thật"]].head(k)


def length_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for b, g in d.groupby("len_bin", observed=False):
        if len(g) == 0:
            continue
        rows.append({"số từ": b, "n": len(g), "tỉ lệ sai (%)": round((~g["correct"]).mean() * 100, 1),
                     "macro-F1": round(macro_f1(g["label_str"], g["pred"]), 4),
                     "% lớp no": round((g["label_str"] == "no").mean() * 100, 1)})
    return pd.DataFrame(rows)


def md(t: pd.DataFrame, index=True) -> str:
    if index:
        t = t.rename_axis(t.index.name or "").reset_index()
    cols = [str(c) for c in t.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(lines)


def clean(s: str, n: int = 300) -> str:
    s = re.sub(r"\s+", " ", str(s)).replace("|", "/").strip()
    return s if len(s) <= n else s[:n] + "…"


# ---------------------------------------------------------------- hình
def plot_confusions(d: pd.DataFrame, title: str, path: Path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    langs = [l for l in LANG_ORDER if (d["lang"] == l).any()]
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    fig, axes = plt.subplots(1, len(langs), figsize=(3.3 * len(langs), 3.4), squeeze=False)
    for ax, lang in zip(axes[0], langs):
        g = d[d["lang"] == lang]
        cm = pd.crosstab(g["label_str"], g["pred"]).reindex(index=HATE_CLASSES, columns=HATE_CLASSES, fill_value=0)
        pct = cm.div(cm.sum(axis=1).replace(0, 1), axis=0).to_numpy() * 100
        ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{pct[i, j]:.0f}%\n({cm.iat[i, j]})", ha="center", va="center", fontsize=8.5,
                        color="#ffffff" if pct[i, j] > 60 else TEXT)
        lab = [SHORT[c] for c in HATE_CLASSES]
        ax.set_xticks(range(3), lab, fontsize=8.5, color=TEXT2)
        ax.set_yticks(range(3), lab, fontsize=8.5, color=TEXT2)
        ax.set_title(f"{lang}  ·  macro-F1 {macro_f1(g['label_str'], g['pred']):.3f}", fontsize=10, color=TEXT)
        ax.set_xlabel("dự đoán", fontsize=8.5, color=TEXT2)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0][0].set_ylabel("nhãn thật", fontsize=8.5, color=TEXT2)
    fig.suptitle(f"{title}: ma trận nhầm lẫn theo ngôn ngữ (% theo hàng)", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_length(t: pd.DataFrame, title: str, path: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = np.arange(len(t))
    ax.bar(x, t["tỉ lệ sai (%)"], width=0.6, color="#257de0", zorder=2)
    for xi, v, n in zip(x, t["tỉ lệ sai (%)"], t["n"]):
        ax.text(xi, v + 1, f"{v:.0f}%", ha="center", fontsize=9, color=TEXT)
        ax.text(xi, -6, f"n={n}", ha="center", fontsize=7.5, color=TEXT2)
    ax.set_xticks(x, t["số từ"].astype(str), color=TEXT2)
    ax.set_xlabel("độ dài comment (số từ)", color=TEXT2, labelpad=14)
    ax.set_ylabel("tỉ lệ sai (%)", color=TEXT2)
    ax.set_ylim(0, max(100, t["tỉ lệ sai (%)"].max() + 8))
    ax.grid(axis="y", color=GRID, zorder=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2, length=0)
    ax.set_title(f"{title}: tỉ lệ sai theo độ dài comment (EN/IT/NL)", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- so sánh 2 cấu hình
def compare(new: pd.DataFrame, base: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    m = new.merge(base[[ID_COL, "pred", "correct"]], on=ID_COL, suffixes=("", "_base"))
    m = m[m["lang"] != "FA"]
    state = np.select([m["correct_base"] & m["correct"], ~m["correct_base"] & m["correct"],
                       m["correct_base"] & ~m["correct"]], ["cả hai đúng", "SỬA ĐƯỢC", "MỚI SAI"], "cả hai sai")
    m["state"] = state
    order = ["cả hai đúng", "SỬA ĐƯỢC", "MỚI SAI", "cả hai sai"]
    out = []
    out.append("### Tổng (EN/IT/NL, cùng tập ID)\n")
    out.append(md(m["state"].value_counts().reindex(order, fill_value=0).rename("n").to_frame()))
    for col, name in [("label_str", "lớp thật"), ("lang", "ngôn ngữ"), ("len_bin", "độ dài (số từ)")]:
        t = pd.crosstab(m[col], m["state"]).reindex(columns=order, fill_value=0)
        t["sửa − mới sai"] = t["SỬA ĐƯỢC"] - t["MỚI SAI"]
        if col == "label_str":
            t.index = [SHORT[i] for i in t.index]
        out.append(f"\n### Theo {name}\n")
        out.append(md(t))
    # lỗi explicit↔implicit của baseline còn lại bao nhiêu
    ei = m[(m["label_str"] != "no") & (m["pred_base"] != "no") & (m["pred_base"] != m["label_str"])]
    if len(ei):
        out.append(f"\n### {len(ei)} câu baseline nhầm explicit↔implicit: cấu hình mới đoán gì\n")
        t = pd.crosstab(ei["label_str"].map(SHORT), ei["pred"].map(SHORT))
        out.append(md(t))
    return "\n".join(out), m


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="cấu hình, ví dụ E0__khiem__tfidf_lr__none__EN-IT-NL")
    ap.add_argument("--compare", default=None, help="cấu hình mốc để so (thường là E0)")
    ap.add_argument("--preds_dir", default=str(RESULTS_DIR / "preds"))
    ap.add_argument("--out", default=None, help="mặc định analysis_local/<run>")
    ap.add_argument("--n_examples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42, help="seed chọn ngẫu nhiên câu ví dụ")
    ap.add_argument("--data_dir", default=None)
    a = ap.parse_args()

    train, fa = load_train(langs=None, path=a.data_dir), load_fa_dev(a.data_dir)
    out = Path(a.out) if a.out else ROOT / "analysis_local" / a.run
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / ".gitignore").write_text("*\n", encoding="utf-8")       # chặn commit nhầm
    title = a.run.split("__")[0] + " " + a.run.split("__")[2]

    pred, folds, seeds = load_config_preds(a.run, train, fa, Path(a.preds_dir))
    d = merge_gold(pred, train, fa)
    tr = d[d["lang"] != "FA"]

    num = [f"# Phân tích lỗi: `{a.run}`\n",
           f"Dự đoán out-of-fold, fold {folds}, seed {seeds} (nhiều seed: bầu chọn đa số). "
           f"EN/IT/NL n = {len(tr)}, FA n = {(d['lang'] == 'FA').sum()}.",
           "Lưu ý: macro-F1 ở đây tính trên các dự đoán gộp, nên lệch nhẹ so với bảng summarize "
           "(bảng đó lấy trung bình từng (fold, seed)).\n",
           "## 1. Ma trận nhầm lẫn theo ngôn ngữ (hàng = nhãn thật, cột = nhãn đoán)\n"]
    for lang in LANG_ORDER:
        g = d[d["lang"] == lang]
        if len(g):
            num.append(f"**{lang}** (n = {len(g)}, macro-F1 {macro_f1(g['label_str'], g['pred']):.4f})\n")
            num.append(md(confusion_table(g)) + "\n")
    num.append("## 2. Cặp nhầm nhiều nhất (EN/IT/NL)\n")
    num.append(md(top_confusions(tr, 6), index=False) + "\n")
    lt = length_table(tr)
    num.append("## 3. Tỉ lệ sai theo độ dài comment (EN/IT/NL)\n")
    num.append(md(lt, index=False) + "\n")
    by_lang_len = (tr.groupby(["lang", "len_bin"], observed=False)["correct"]
                   .apply(lambda s: round((~s).mean() * 100, 1) if len(s) else np.nan).unstack())
    num.append("Tỉ lệ sai (%) theo ngôn ngữ × độ dài:\n")
    num.append(md(by_lang_len) + "\n")
    short = tr["n_words"] <= tr["n_words"].median()
    num.append(f"Comment ngắn (≤ trung vị {int(tr['n_words'].median())} từ): sai {(~tr[short]['correct']).mean()*100:.1f}% "
               f"| dài hơn: sai {(~tr[~short]['correct']).mean()*100:.1f}%\n")

    # ví dụ explicit <-> implicit
    rng = np.random.default_rng(a.seed)
    ex = ["# Câu bị nhầm explicit ↔ implicit — CHỈ DÙNG TRONG NHÓM, KHÔNG đưa lên GitHub/slide công khai\n",
          f"Cấu hình `{a.run}`, chọn ngẫu nhiên (seed {a.seed}).\n"]
    half = a.n_examples // 2
    for t_, p_ in [("yes_explicit", "yes_implicit"), ("yes_implicit", "yes_explicit")]:
        g = tr[(tr["label_str"] == t_) & (tr["pred"] == p_)]
        k = min(half if t_ == "yes_explicit" else a.n_examples - half, len(g))
        pick = g.iloc[rng.choice(len(g), k, replace=False)] if k else g
        ex.append(f"\n## thật {SHORT[t_]} → đoán {SHORT[p_]} (có {len(g)} câu, lấy {k})\n")
        ex.append("| ID | lang | số từ | comment |\n|---|---|---|---|")
        ex += [f"| {r.StereoQueerEval_id} | {r.lang} | {r.n_words} | {clean(r.yt_comment)} |" for r in pick.itertuples()]

    if a.compare:
        bpred, _, _ = load_config_preds(a.compare, train, fa, Path(a.preds_dir))
        base = merge_gold(bpred, train, fa)
        text, m = compare(d, base)
        num.append(f"## 4. So với `{a.compare}`\n\n" + text + "\n")
        for st in ["SỬA ĐƯỢC", "MỚI SAI", "cả hai sai"]:
            g = m[m["state"] == st]
            pick = g.iloc[rng.choice(len(g), min(5, len(g)), replace=False)] if len(g) else g
            ex.append(f"\n## So với mốc: {st} (có {len(g)} câu, lấy {len(pick)})\n")
            ex.append("| ID | lang | thật | mốc đoán | mới đoán | comment |\n|---|---|---|---|---|---|")
            ex += [f"| {r.StereoQueerEval_id} | {r.lang} | {SHORT[r.label_str]} | {SHORT[r.pred_base]} | {SHORT[r.pred]} | "
                   f"{clean(r.yt_comment)} |" for r in pick.itertuples()]

    (out / "numbers.md").write_text("\n".join(num), encoding="utf-8")
    (out / "examples_PRIVATE.md").write_text("\n".join(ex) + "\n", encoding="utf-8")
    plot_confusions(d, title, out / "confusion_by_lang.png")
    plot_length(lt, title, out / "error_by_length.png")
    print(f"Xong -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/")
    print("  numbers.md, confusion_by_lang.png, error_by_length.png: chỉ có số, dùng cho báo cáo")
    print("  examples_PRIVATE.md: có comment thật, KHÔNG commit, KHÔNG gửi ra ngoài nhóm")


if __name__ == "__main__":
    main()
