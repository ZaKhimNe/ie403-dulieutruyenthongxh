"""Vy – Giai đoạn A, việc 4: các hàng TF-IDF, mỗi hàng đổi 1 thứ so với baseline (E0), 5 fold.

1) EDA chữ bị che: nếu < 2% bình luận có chữ bị che thì BỎ hàng "chuẩn hoá" (theo giao việc).
2) Chạy src/baseline_tfidf.py cho từng hàng (bỏ qua hàng đã có đủ 5 json, thêm --rerun để chạy lại).
3) Bảng: trung bình ± độ lệch chuẩn qua 5 fold, chênh so với baseline, cờ "tăng > 1 SD của baseline".

Lưu ý: baseline E0 ĐÃ dùng class_weight="balanced", nên hàng class_weight="balanced" trùng hệt baseline
(không chạy lại, lấy số của baseline).

Ra: results/members/vy/tables/A4_eda_chu_bi_che.*, A4_tfidf_hang.*, figures/A4_tfidf_hang.png
Chạy: python src/analysis/vy_tfidf_rows.py [--rerun] [--only_table]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from vy_common import FIGS, ROOT, load_train, save_table  # noqa: E402

MEMBER = "vy"
EXP = "E0"
FOLDS = [0, 1, 2, 3, 4]
# (tên hàng, tham số thêm, model, context)
ROWS = [
    ("baseline", [], "tfidf_lr", "none"),
    ("title", ["--context", "ctx_title"], "tfidf_lr", "ctx_title"),
    ("title + desc", ["--context", "ctx_title_desc"], "tfidf_lr", "ctx_title_desc"),
    ("emoji -> chữ", ["--demojize"], "tfidf_lr+demoji", "none"),
    ("chuẩn hoá che chữ + kéo dài", ["--normalize"], "tfidf_lr+norm", "none"),
    ("class_weight=\"balanced\" (= baseline)", None, "tfidf_lr", "none"),   # E0 đã dùng balanced -> trùng baseline
    ("nhân đôi implicit", ["--dup_implicit"], "tfidf_lr+dup_impl", "none"),
]
METRICS = ["macro_f1", "macro_f1_EN", "macro_f1_IT", "macro_f1_NL", "f1_no", "f1_yes_explicit", "f1_yes_implicit",
           "macro_f1_FA"]

MASKED = re.compile(r"[^\W\d_][*#@$0-9]+[^\W\d_]|[^\W\d_][*#]+(?=\W|$)|(?<!\w)[*#]{2,}[^\W\d_]")


def eda() -> float:
    d = load_train(langs=None)
    m = d["yt_comment"].str.contains(MASKED)
    t = pd.DataFrame({"ngon_ngu": ["Tất cả"] + sorted(d["lang"].unique()),
                      "n": [len(d)] + d.groupby("lang").size().tolist(),
                      "%_co_chu_bi_che": [m.mean() * 100] + (m.groupby(d["lang"]).mean() * 100).tolist()})
    save_table(t, "A4_eda_chu_bi_che", floatfmt=2)
    print(t.to_string(index=False))
    return float(m.mean() * 100)


def run_ids(model, ctx):
    return [f"{EXP}__{MEMBER}__{model}__{ctx}__EN-IT-NL__f{f}__s0" for f in FOLDS]


def load_row(model, ctx) -> pd.DataFrame | None:
    paths = [ROOT / "results" / "runs" / f"{r}.json" for r in run_ids(model, ctx)]
    if not all(p.exists() for p in paths):
        return None
    return pd.DataFrame([json.loads(p.read_text(encoding="utf-8")) for p in paths])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--only_table", action="store_true")
    a = ap.parse_args()

    pct = eda()
    rows = ROWS
    if pct < 2:
        print(f"Chữ bị che: {pct:.2f}% < 2% -> bỏ hàng chuẩn hoá.")
        rows = [r for r in ROWS if r[0] != "chuẩn hoá che chữ + kéo dài"]

    if not a.only_table:
        for name, extra, model, ctx in rows:
            if extra is None:
                continue
            if load_row(model, ctx) is not None and not a.rerun:
                print(f"[{name}] đã có đủ 5 fold, bỏ qua")
                continue
            cmd = [sys.executable, str(ROOT / "src" / "baseline_tfidf.py"), "--member", MEMBER, "--exp_id", EXP,
                   "--folds", ",".join(map(str, FOLDS)), "--skip_full", *extra]
            print(f"[{name}]", " ".join(cmd[1:]), flush=True)
            subprocess.run(cmd, check=True, cwd=ROOT)

    base = load_row(*ROWS[0][2:])
    bmean, bsd = base[METRICS].mean(), base[METRICS].std(ddof=1)
    out = []
    for name, _, model, ctx in rows:
        g = load_row(model, ctx)
        if g is None:
            continue
        r = {"hang": name, "model": model, "context": ctx, "n_fold": len(g)}
        for m in ["macro_f1", "f1_yes_implicit", "macro_f1_EN", "macro_f1_IT", "macro_f1_NL", "macro_f1_FA"]:
            r[m] = g[m].mean()
            r[f"{m}_sd"] = g[m].std(ddof=1)
        r["chenh_macro_f1"] = r["macro_f1"] - bmean["macro_f1"]
        r["chenh_f1_implicit"] = r["f1_yes_implicit"] - bmean["f1_yes_implicit"]
        # chênh từng fold (ghép cặp) -> bao nhiêu fold tăng
        diff = g.set_index("fold")["macro_f1"] - base.set_index("fold")["macro_f1"]
        r["so_fold_tang_macro"] = int((diff > 0).sum())
        r["tang_hon_1SD_macro"] = bool(r["chenh_macro_f1"] > bsd["macro_f1"])
        r["tang_hon_1SD_implicit"] = bool(r["chenh_f1_implicit"] > bsd["f1_yes_implicit"])
        out.append(r)
    t = pd.DataFrame(out)
    save_table(t, "A4_tfidf_hang")
    show = t[["hang", "macro_f1", "macro_f1_sd", "f1_yes_implicit", "f1_yes_implicit_sd", "chenh_macro_f1",
              "chenh_f1_implicit", "so_fold_tang_macro", "tang_hon_1SD_macro", "tang_hon_1SD_implicit"]]
    print(show.to_string(index=False))
    print(f"SD baseline: macro-F1 {bsd['macro_f1']:.4f}, F1 implicit {bsd['f1_yes_implicit']:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, m, title in [(axes[0], "macro_f1", "macro-F1"), (axes[1], "f1_yes_implicit", "F1 implicit")]:
        ax.barh(t["hang"], t[m], xerr=t[f"{m}_sd"], color=["#718096"] + ["#2b6cb0"] * (len(t) - 1), capsize=3)
        ax.axvline(bmean[m], color="k", lw=0.8, ls="--")
        ax.axvspan(bmean[m] - bsd[m], bmean[m] + bsd[m], color="#cbd5e0", alpha=0.4)
        ax.set_title(f"{title} (5 fold, TB ± SD); vùng xám = baseline ± 1 SD", fontsize=9)
        lo = (t[m] - t[f"{m}_sd"]).min()
        ax.set_xlim(lo - 0.02, (t[m] + t[f"{m}_sd"]).max() + 0.01)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIGS / "A4_tfidf_hang.png", dpi=150)


if __name__ == "__main__":
    main()
