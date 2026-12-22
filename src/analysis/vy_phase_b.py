"""Vy – Giai đoạn B: chỉnh ngưỡng (M0), ensemble (M4), chấm theo tập con (Đ2).

M0: cộng hằng số c vào p_implicit rồi argmax. Chọn c (lưới −0.5..0.5, bước 0.01) theo macro-F1 trên fold 0,
    áp sang fold 1; và ngược lại. Làm cho TF-IDF baseline và XLM-R chỉ comment (train EN+IT+NL).
M4: p = w·p_TFIDF + (1−w)·p_XLMR (XLM-R: trung bình xác suất 3 seed). Chọn w (0..1, bước 0.05) chéo fold như M0.
    Nếu XLM-R chỉ có fold 0: chia fold 0 làm 2 nửa theo video (chẵn/lẻ theo thứ tự video_id), chọn chéo 2 nửa.
Đ2: chấm mọi cấu hình có results/preds/ (gộp đa số các seed) trên từng tập con:
    - nguoc_da_so_video: nhãn khác nhãn đa số (duy nhất) của các bình luận KHÁC cùng video (video có >= 3 bình luận)
    - chu_de=<k> (D5, của Thơ): file results/members/tho/topics/video_topics.csv (cột video_id, topic) — nếu có
    - kieu_implicit=<k> (D1): annotations/D1_kieu_implicit.xlsx (cột StereoQueerEval_id, kieu) — nếu có
    - can_ngu_canh (D2, của Vân): annotations/D2_can_ngu_canh.xlsx — nếu có. "Cần ngữ cảnh" = nhãn lượt 1
      (sheet Luot_1, chỉ đọc comment) khác nhãn lượt 2 (sheet Luot_2, đọc thêm title + mô tả)
    Các câu D1 đều có nhãn thật yes_implicit nên macro-F1 vô nghĩa: để trống, đọc cột do_chinh_xac (= recall implicit).

Ra: results/members/vy/tables/B_M0_chinh_nguong.*, B_M4_ensemble.*, B_D2_tap_con.*, figures/B_D2_tap_con.png
Chạy: python src/analysis/vy_phase_b.py [--topics PATH] [--d1 PATH] [--d2 PATH] [--tfidf_config ...]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vy_common import (ANNOT, FIGS, PROB_COLS, ROOT, list_runs, load_train, macro_f1, probs_to_pred,  # noqa: E402
                       save_table, scores)

GRID_C = np.round(np.arange(-0.5, 0.5001, 0.01), 2)
GRID_W = np.round(np.arange(0, 1.0001, 0.05), 2)
TFIDF_BASE = "E0|vy|tfidf_lr|none|EN-IT-NL"


def load_probs(paths) -> pd.DataFrame:
    """Trung bình xác suất qua các file (các seed); chỉ câu train."""
    ps = [pd.read_csv(p).set_index("StereoQueerEval_id")[PROB_COLS] for p in paths]
    p = sum(ps) / len(ps)
    return p[p.index.str.startswith("training_")]


def best_on(y, P, fn, grid):
    s = [macro_f1(y, fn(P, g)) for g in grid]
    return grid[int(np.argmax(s))]


def cross_select(parts: dict, y: pd.Series, fn, grid, name: str, param: str) -> list[dict]:
    """parts: {tên phần: DataFrame xác suất (hoặc tuple)}; chọn tham số trên phần này, chấm phần kia."""
    keys = list(parts)
    rows = []
    for src, dst in [(keys[0], keys[1]), (keys[1], keys[0])]:
        Ps, Pd = parts[src], parts[dst]
        ids_s = Ps[0].index if isinstance(Ps, tuple) else Ps.index
        ids_d = Pd[0].index if isinstance(Pd, tuple) else Pd.index
        g = best_on(y.loc[ids_s], Ps, fn, grid)
        before = scores(y.loc[ids_d], fn(Pd, grid[0] if param == "w" and False else None))
        after = scores(y.loc[ids_d], fn(Pd, g))
        rows.append({"cau_hinh": name, "chon_tren": src, "cham_tren": dst, param: g,
                     "macro_f1_truoc": before["macro_f1"], "macro_f1_sau": after["macro_f1"],
                     "f1_implicit_truoc": before["f1_yes_implicit"], "f1_implicit_sau": after["f1_yes_implicit"],
                     "f1_explicit_sau": after["f1_yes_explicit"], "f1_no_sau": after["f1_no"]})
    return rows


# ------------------------------------------------------------------ M0
def run_m0(y: pd.Series, df: pd.DataFrame, tfidf_config: str) -> pd.DataFrame:
    runs = list_runs("probs")
    runs = runs[runs["fold"].isin(["0", "1"])]
    is_xlmr = (runs["model"].str.contains("xlm-roberta", case=False) & (runs["context"] == "none")
               & (runs["train_langs"] == "EN-IT-NL"))
    runs = runs[(runs["config"] == tfidf_config) | is_xlmr]
    rows = []
    for cfg, g in runs.groupby("config"):
        if set(g["fold"]) == {"0", "1"}:
            parts = {f"fold {f}": load_probs(gg["path"]) for f, gg in g.groupby("fold")}
        elif set(g["fold"]) == {"0"}:        # chỉ có fold 0 (vd XLM-R): chia đôi theo video, chọn chéo 2 nửa
            P = load_probs(g["path"])
            order = {v: i for i, v in enumerate(sorted(df.loc[P.index, "video_id"].unique()))}
            half = df.loc[P.index, "video_id"].map(order) % 2
            parts = {f"fold 0 nửa {h}": P.loc[half.index[half == h]] for h in (0, 1)}
        else:
            continue
        fn = lambda P, c: probs_to_pred(P.to_numpy(), 0.0 if c is None else c)  # noqa: E731
        rows += cross_select(parts, y, fn, GRID_C, cfg, "c")
    t = pd.DataFrame(rows)
    if not t.empty:
        t["tang_macro_f1"] = t["macro_f1_sau"] - t["macro_f1_truoc"]
        t["tang_f1_implicit"] = t["f1_implicit_sau"] - t["f1_implicit_truoc"]
    return t


# ------------------------------------------------------------------ M4
def run_m4(y: pd.Series, df: pd.DataFrame, tfidf_config: str) -> pd.DataFrame:
    runs = list_runs("probs")
    runs = runs[runs["fold"] != "full"]
    tf = runs[runs["config"] == tfidf_config]
    xl = runs[runs["model"].str.contains("xlm-roberta", case=False) & (runs["context"] == "none")
              & (runs["train_langs"] == "EN-IT-NL")]
    if xl.empty:
        print("!!! M4: chưa có results/probs của XLM-R (chỉ comment) -> bỏ qua ensemble.")
        return pd.DataFrame()
    xcfg = xl["config"].value_counts().index[0]
    xl = xl[xl["config"] == xcfg]
    folds = sorted(set(xl["fold"]) & set(tf["fold"]))
    P_tf = {f: load_probs(tf.loc[tf["fold"] == f, "path"]) for f in folds}
    P_xl = {f: load_probs(xl.loc[xl["fold"] == f, "path"]) for f in folds}
    if {"0", "1"} <= set(folds):
        parts = {f"fold {f}": (P_tf[f].loc[P_xl[f].index], P_xl[f]) for f in ["0", "1"]}
    else:
        f = folds[0]
        vids = df.loc[P_xl[f].index, "video_id"]
        order = {v: i for i, v in enumerate(sorted(vids.unique()))}
        half = vids.map(order) % 2
        parts = {}
        for h in (0, 1):
            ids = half.index[half == h]
            parts[f"fold {f} nửa {h}"] = (P_tf[f].loc[ids], P_xl[f].loc[ids])

    def fn(P, w):
        a, b = P
        if w is None:            # "trước" = XLM-R một mình
            w = 0.0
        return probs_to_pred(w * a.to_numpy() + (1 - w) * b.to_numpy())

    t = pd.DataFrame(cross_select(parts, y, fn, GRID_W, f"{tfidf_config} + {xcfg}", "w"))
    t = t.rename(columns={"macro_f1_truoc": "macro_f1_xlmr", "f1_implicit_truoc": "f1_implicit_xlmr"})
    # điểm TF-IDF một mình trên cùng phần
    t["f1_implicit_tfidf"] = [scores(y.loc[parts[d][0].index], probs_to_pred(parts[d][0].to_numpy()))
                              ["f1_yes_implicit"] for d in t["cham_tren"]]
    t["tang_f1_implicit_so_voi_xlmr"] = t["f1_implicit_sau"] - t["f1_implicit_xlmr"]
    return t


# ------------------------------------------------------------------ Đ2
def subsets(df: pd.DataFrame, a) -> dict[str, pd.Index]:
    out = {}
    # ngược đa số video (leave-one-out)
    lab = df["label_str"]
    flags = pd.Series(np.nan, index=df.index)
    for vid, g in df.groupby("video_id"):
        if len(g) < 3:
            continue
        cnt = g["label_str"].value_counts()
        for i, l in g["label_str"].items():
            c = cnt.copy()
            c[l] -= 1
            c = c[c > 0].sort_values(ascending=False)
            if len(c) == 0 or (len(c) > 1 and c.iloc[0] == c.iloc[1]):
                continue
            flags[i] = float(l != c.index[0])
    out["nguoc_da_so_video"] = flags.index[flags == 1]

    tp = Path(a.topics)
    if tp.exists():
        vt = pd.read_csv(tp, dtype={"video_id": str})
        col = "topic" if "topic" in vt.columns else "topic_id"
        topics = vt.set_index("video_id")[col]
        t = df["video_id"].map(topics)
        for k, idx in t.groupby(t).groups.items():
            out[f"chu_de={k}" + (" (nhiễu)" if str(k) == "-1" else "")] = pd.Index(idx)
    else:
        print(f"!!! Đ2: chưa có file chủ đề D5 ({tp.relative_to(ROOT)}) -> bỏ tập con chủ đề.")
    d1, d2 = Path(a.d1), Path(a.d2)
    if d1.exists():
        x = pd.read_excel(d1).dropna(subset=["kieu"])
        for k, g in x[x["StereoQueerEval_id"].isin(df.index)].groupby("kieu"):
            out[f"kieu_implicit={k}"] = pd.Index(g["StereoQueerEval_id"])
    else:
        print(f"!!! Đ2: chưa có {d1} -> bỏ tập con này.")
    if d2.exists():
        l1 = pd.read_excel(d2, sheet_name="Luot_1").set_index("StereoQueerEval_id")["nhan_luot_1"]
        l2 = pd.read_excel(d2, sheet_name="Luot_2").set_index("StereoQueerEval_id")["nhan_luot_2"]
        doi = l1 != l2.reindex(l1.index)
        out["can_ngu_canh"] = doi.index[doi].intersection(df.index)
    else:
        print(f"!!! Đ2: chưa có {d2} -> bỏ tập con này.")
    return out


def config_preds() -> dict[str, pd.Series]:
    runs = list_runs("preds")
    runs = runs[runs["fold"] != "full"]
    out = {}
    groups = sorted(runs.groupby("config"), key=lambda kv: kv[0] != TFIDF_BASE)   # baseline của Vy đứng đầu
    for cfg, g in groups:
        per_fold = []
        for _, gg in g.groupby("fold"):
            p = pd.concat([pd.read_csv(r.path, dtype=str).set_index("StereoQueerEval_id")["pred"].rename(r.seed)
                           for r in gg.sort_values("seed").itertuples()], axis=1)
            p = p[p.index.str.startswith("training_")]
            per_fold.append(p.apply(lambda row: row.value_counts().index[0] if row.value_counts().iloc[0] > 1
                                    else row.iloc[0], axis=1))
        pred = pd.concat(per_fold).sort_index()
        dup = [k for k, v in out.items() if v.index.equals(pred.index) and (v == pred).all()]
        if dup:                                   # vd E0 của Khiêm và của Vy: cùng cấu hình, preds trùng hệt
            print(f"  (bỏ {cfg}: preds trùng hệt {dup[0]})")
            continue
        out[cfg] = pred
    return out


def run_d2(df: pd.DataFrame, a) -> pd.DataFrame:
    subs = subsets(df, a)
    rows = []
    for cfg, pred in config_preds().items():
        for name, idx in [("TẤT CẢ (các fold có preds)", pred.index)] + list(subs.items()):
            ids = pd.Index(idx).intersection(pred.index)
            if len(ids) == 0:
                continue
            y, p = df.loc[ids, "label_str"], pred.loc[ids]
            s = scores(y, p)
            rows.append({"cau_hinh": cfg, "tap_con": name, "n": len(ids), "do_chinh_xac": float((y == p).mean()),
                         "macro_f1": np.nan if name.startswith("kieu_implicit=") else s["macro_f1"],
                         "f1_implicit": np.nan if name.startswith("kieu_implicit=") else s["f1_yes_implicit"],
                         "recall_implicit": float((p[y == "yes_implicit"] == "yes_implicit").mean())
                         if (y == "yes_implicit").any() else np.nan,
                         "n_nhan_that": int(y.nunique())})
    return pd.DataFrame(rows)


def plot_d2(d2: pd.DataFrame):
    """Trái: macro-F1 các tập con. Phải: tỉ lệ bắt đúng theo kiểu implicit (D1, mọi câu đều yes_implicit)."""
    kieu = d2["tap_con"].str.startswith("kieu_implicit=")
    fig, axes = plt.subplots(1, 2, figsize=(16, 17))
    for ax, d, col, title in [(axes[0], d2[~kieu], "macro_f1", "macro-F1 theo tập con"),
                              (axes[1], d2[kieu], "do_chinh_xac", "Tỉ lệ bắt đúng theo kiểu implicit (D1)")]:
        if d.empty:
            ax.axis("off")
            continue
        n = d.groupby("tap_con")["n"].max()
        piv = d.pivot(index="tap_con", columns="cau_hinh", values=col)
        if col == "do_chinh_xac":
            piv.index = [f"{k.split('=')[1]} (n={n[k]})" for k in piv.index]
        piv.plot.barh(ax=ax, width=0.8, colormap="tab20", legend=col == "do_chinh_xac")
        ax.set_xlabel(col)
        ax.set_ylabel("")
        ax.set_title(title)
    if axes[1].get_legend():
        axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(FIGS / "B_D2_tap_con.png", dpi=110)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topics", default=str(ROOT / "results" / "members" / "tho" / "topics" / "video_topics.csv"))
    ap.add_argument("--d1", default=str(ANNOT / "D1_kieu_implicit.xlsx"))
    ap.add_argument("--d2", default=str(ANNOT / "D2_can_ngu_canh.xlsx"))
    ap.add_argument("--tfidf_config", default=TFIDF_BASE)
    a = ap.parse_args()

    df = load_train(langs=None).set_index("StereoQueerEval_id")
    y = df["label_str"]

    m0 = run_m0(y, df, a.tfidf_config)
    save_table(m0, "B_M0_chinh_nguong")
    print("M0 – trung bình 2 chiều chọn chéo fold:")
    print(m0.groupby("cau_hinh")[["c", "macro_f1_truoc", "macro_f1_sau", "tang_macro_f1", "f1_implicit_truoc",
                                  "f1_implicit_sau", "tang_f1_implicit"]].mean().round(4).to_string())

    m4 = run_m4(y, df, a.tfidf_config)
    if not m4.empty:
        save_table(m4, "B_M4_ensemble")
        print(m4.round(4).to_string(index=False))

    d2 = run_d2(df, a)
    save_table(d2, "B_D2_tap_con")
    print(d2[d2["cau_hinh"] == f"{a.tfidf_config}"].round(4).to_string(index=False))

    plot_d2(d2)


if __name__ == "__main__":
    main()
