"""Vy – Giai đoạn A, việc 1: nhãn B có tụ theo video không?

Với từng ngôn ngữ: tỉ lệ cặp bình luận CÙNG video có CÙNG nhãn B.
Kiểm định hoán vị: xáo nhãn B 1.000 lần trong cùng ngôn ngữ, giữ nguyên video của từng bình luận.
p = (1 + #{tỉ lệ khi xáo >= tỉ lệ thật}) / (1 + 1000)   (một phía).

Ra: results/members/vy/tables/A1_nhan_theo_video.{csv,md}, results/members/vy/figures/A1_nhan_theo_video.png
Chạy: python src/analysis/vy_video_labels.py [--n_perm 1000] [--seed 0]
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vy_common import FIGS, load_train, save_table  # noqa: E402


def same_label_pair_rate(video_codes: np.ndarray, labels: np.ndarray, n_videos: int, n_labels: int = 3) -> float:
    """Σ_v Σ_k C(n_vk, 2) / Σ_v C(n_v, 2)."""
    cnt = np.zeros((n_videos, n_labels))
    np.add.at(cnt, (video_codes, labels), 1)
    n_v = cnt.sum(1)
    total = (n_v * (n_v - 1) / 2).sum()
    return float((cnt * (cnt - 1) / 2).sum() / total)


def analyse(df: pd.DataFrame, n_perm: int, rng: np.random.Generator) -> dict:
    vid = pd.factorize(df["video_id"])[0]
    lab = pd.factorize(df["label_str"])[0]
    nv = vid.max() + 1
    real = same_label_pair_rate(vid, lab, nv)
    perm = np.array([same_label_pair_rate(vid, rng.permutation(lab), nv) for _ in range(n_perm)])
    return {"ti_le_that": real, "tb_khi_xao": perm.mean(), "p_value": (1 + (perm >= real).sum()) / (1 + n_perm)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    tr = load_train(langs=None)
    parts = {l: g for l, g in tr.groupby("lang")}
    rows = [{"ngon_ngu": l, **analyse(g, a.n_perm, rng)} for l, g in parts.items()]
    t = pd.DataFrame(rows)
    save_table(t, "A1_nhan_theo_video")
    print(t.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(t))
    ax.bar(x - 0.2, t["ti_le_that"], 0.4, label="Thật", color="#2b6cb0")
    ax.bar(x + 0.2, t["tb_khi_xao"], 0.4, label=f"Trung bình khi xáo ({a.n_perm} lần)", color="#a0aec0")
    for i, r in t.iterrows():
        ax.text(i - 0.2, r["ti_le_that"] + 0.01, f"p={r['p_value']:.3g}", ha="center", fontsize=8)
    ax.set_xticks(x, t["ngon_ngu"])
    ax.set_ylabel("Tỉ lệ cặp cùng video có cùng nhãn B")
    ax.set_title("Nhãn B tụ theo video: thật so với khi xáo nhãn")
    ax.set_ylim(0, t["ti_le_that"].max() * 1.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "A1_nhan_theo_video.png", dpi=150)
    print("Đã ghi results/members/vy/tables/A1_nhan_theo_video.* và figures/A1_nhan_theo_video.png")


if __name__ == "__main__":
    main()
