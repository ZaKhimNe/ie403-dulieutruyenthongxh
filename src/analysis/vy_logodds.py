"""Vy – Giai đoạn A, việc 3: từ đặc trưng bằng log-odds có prior Dirichlet (Monroe et al. 2008).

Làm riêng EN, IT, NL. Prior thông tin (informative Dirichlet) = số đếm từ của TOÀN BỘ bình luận cùng ngôn ngữ.
  δ_w = log[(y_iw+α_w)/(n_i+α0−y_iw−α_w)] − log[(y_jw+α_w)/(n_j+α0−y_jw−α_w)],  Var ≈ 1/(y_iw+α_w) + 1/(y_jw+α_w)
  z_w = δ_w / sqrt(Var). Top 20 từ mỗi phía của mỗi cặp (theo z).
3 cặp:
  1) yes_explicit vs no
  2) yes_implicit vs no
  3) implicit bị CẢ TF-IDF (out-of-fold, E0) VÀ XLM-R (đa số 3 seed) đoán sai vs implicit cả hai đoán đúng.
     Chưa có preds XLM-R -> tạm dùng riêng TF-IDF (ghi rõ trong bảng, cột "nguon_sai").
Thêm: từ CHỈ gặp ở explicit (>= 5 lần ở explicit, 0 lần ở no và implicit).

Bảng chỉ chứa TỪ (không chứa câu).
Ra: results/members/vy/tables/A3_logodds_<lang>.{csv,md}, A3_chi_o_explicit.*, figures/A3_logodds_<lang>.png
Chạy: python src/analysis/vy_logodds.py [--xlmr_config "<exp|member|model|context|langs>"]
"""
from __future__ import annotations

import argparse
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vy_common import FIGS, LANGS, load_train, save_table, tfidf_oof, xlmr_majority  # noqa: E402

TOKEN = re.compile(r"[^\W\d_]{2,}")            # chữ cái (mọi ngôn ngữ), >= 2 ký tự
PLACEHOLDER = re.compile(r"\[[A-Z_]+\]|https?://\S+|@\w+")
TOP = 20


def tokenize(s: str) -> list[str]:
    return TOKEN.findall(PLACEHOLDER.sub(" ", s).lower())


def count(texts) -> Counter:
    c = Counter()
    for t in texts:
        c.update(tokenize(t))
    return c


def log_odds(ci: Counter, cj: Counter, prior: Counter, min_count: int = 3, a0: float | None = None) -> pd.DataFrame:
    """Monroe (2008) phương trình 16, 22, 23: α_w = α0 · p̂_w (p̂ = tần suất trong toàn bộ bình luận cùng ngôn ngữ).
    a0 = None -> α0 = tổng số từ của cả ngôn ngữ (α_w = số đếm nền; prior mạnh, co mạnh về 0)."""
    vocab = [w for w in prior if ci[w] + cj[w] >= min_count]
    cnt = np.array([prior[w] for w in vocab], float)
    total = float(sum(prior.values()))
    a = cnt if a0 is None else a0 * cnt / total
    a0 = a.sum()
    yi = np.array([ci[w] for w in vocab], float)
    yj = np.array([cj[w] for w in vocab], float)
    ni, nj = sum(ci.values()), sum(cj.values())
    d = np.log((yi + a) / (ni + a0 - yi - a)) - np.log((yj + a) / (nj + a0 - yj - a))
    z = d / np.sqrt(1 / (yi + a) + 1 / (yj + a))
    return pd.DataFrame({"tu": vocab, "z": z, "delta": d, "dem_i": yi.astype(int), "dem_j": yj.astype(int),
                         "co_y_nghia": np.abs(z) > 1.96})


def top_table(lo: pd.DataFrame, pair: str, side_i: str, side_j: str) -> pd.DataFrame:
    a = lo.nlargest(TOP, "z").assign(phia=side_i)
    b = lo.nsmallest(TOP, "z").assign(phia=side_j)
    t = pd.concat([a, b]).assign(cap=pair)
    t["hang"] = t.groupby("phia").cumcount() + 1
    return t[["cap", "phia", "hang", "tu", "z", "delta", "dem_i", "dem_j", "co_y_nghia"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlmr_config", default="E1x8|tho|xlm-roberta-large|none|EN-IT-NL")
    a = ap.parse_args()

    df = load_train(langs=None).set_index("StereoQueerEval_id")
    tf = tfidf_oof()
    xl = xlmr_majority(config=a.xlmr_config)
    df["pred_tfidf"] = tf
    df["pred_xlmr"] = xl if not xl.empty else np.nan
    has_x = not xl.empty
    src = "TF-IDF + XLM-R (đa số 3 seed)" if has_x else "CHỈ TF-IDF (chưa có preds XLM-R)"

    only_expl, summary = [], []
    for lang in LANGS:
        g = df[df["lang"] == lang]
        cnt = {k: count(g.loc[g["label_str"] == k, "yt_comment"]) for k in ["no", "yes_implicit", "yes_explicit"]}
        prior = count(g["yt_comment"])
        imp = g[g["label_str"] == "yes_implicit"]
        if has_x:
            imp = imp[imp["pred_xlmr"].notna()]          # chỉ các fold có preds XLM-R
            miss = (imp["pred_tfidf"] != "yes_implicit") & (imp["pred_xlmr"] != "yes_implicit")
            hit = (imp["pred_tfidf"] == "yes_implicit") & (imp["pred_xlmr"] == "yes_implicit")
        else:
            miss = imp["pred_tfidf"] != "yes_implicit"
            hit = imp["pred_tfidf"] == "yes_implicit"
        c_miss, c_hit = (count(imp.loc[m, "yt_comment"]) for m in (miss, hit))
        summary.append({"ngon_ngu": lang, "n_no": int((g["label_str"] == "no").sum()),
                        "n_implicit": int((g["label_str"] == "yes_implicit").sum()),
                        "n_explicit": int((g["label_str"] == "yes_explicit").sum()),
                        "n_implicit_xet_cap3": len(imp), "n_implicit_doan_sai": int(miss.sum()),
                        "n_implicit_doan_dung": int(hit.sum()),
                        "nguon_sai": src})

        t = pd.concat([
            top_table(log_odds(cnt["yes_explicit"], cnt["no"], prior), "1_explicit_vs_no", "explicit", "no"),
            top_table(log_odds(cnt["yes_implicit"], cnt["no"], prior), "2_implicit_vs_no", "implicit", "no"),
            top_table(log_odds(c_miss, c_hit, prior), "3_implicit_sai_vs_dung", "implicit_doan_sai",
                      "implicit_doan_dung"),
        ]).assign(ngon_ngu=lang, nguon_sai=src)
        save_table(t, f"A3_logodds_{lang}")

        ex = [(w, n) for w, n in cnt["yes_explicit"].items() if n >= 5 and cnt["no"][w] == 0
              and cnt["yes_implicit"][w] == 0]
        ex = sorted(ex, key=lambda x: -x[1])[:TOP]
        only_expl += [{"ngon_ngu": lang, "hang": i + 1, "tu": w, "dem_explicit": n} for i, (w, n) in enumerate(ex)]

        # Hình: 4 cặp, mỗi cặp 2 cột từ
        fig, axes = plt.subplots(1, 3, figsize=(15, 7))
        for ax, (pair, gp) in zip(axes, t.groupby("cap", sort=True)):
            gp = gp.sort_values("z")
            colors = ["#c53030" if z > 0 else "#2b6cb0" for z in gp["z"]]
            ax.barh(range(len(gp)), gp["z"], color=colors)
            ax.set_yticks(range(len(gp)), gp["tu"], fontsize=7)
            sides = gp["phia"].unique()
            ax.set_title(f"{pair}\nđỏ: {sides[-1]} | xanh: {sides[0]}", fontsize=8)
            ax.axvline(0, color="k", lw=0.5)
            ax.set_xlabel("z (log-odds, prior Dirichlet)")
        fig.suptitle(f"{lang}: top {TOP} từ đặc trưng mỗi phía ({src})")
        fig.tight_layout()
        fig.savefig(FIGS / f"A3_logodds_{lang}.png", dpi=130)
        plt.close(fig)

    save_table(pd.DataFrame(only_expl), "A3_chi_o_explicit")
    s = pd.DataFrame(summary)
    save_table(s, "A3_so_cau")
    print(s.to_string(index=False))
    print("Đã ghi results/members/vy/tables/A3_*.")


if __name__ == "__main__":
    main()
