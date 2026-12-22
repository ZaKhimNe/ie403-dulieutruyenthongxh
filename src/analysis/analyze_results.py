"""Phân tích kết quả E0–E4 (chương 6): ngữ cảnh giúp comment nào, lỗi lớp implicit, lỗi theo video/ngôn ngữ,
so TF-IDF với XLM-R trên từng câu, độ ổn định theo seed.

Đầu vào : results/preds/*.csv, results/runs/*.json, data/processed/train.csv, fa_dev.csv
Đầu ra  : results/analysis/*.csv (chỉ số liệu + ID, KHÔNG có text) và in tóm tắt.
          results/analysis/_examples_PRIVATE.csv có comment thật -> bị .gitignore (*.csv ngoài preds), KHÔNG commit.

Chạy: python src/analysis/analyze_results.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "analysis"
CLASSES = ["no", "yes_explicit", "yes_implicit"]
LEN_BINS = [0, 5, 10, 20, 40, 10_000]
LEN_LABELS = ["1-5", "6-10", "11-20", "21-40", ">40"]


def mf1(y, p):
    return f1_score(list(y), list(p), labels=CLASSES, average="macro", zero_division=0)


def load_gold() -> pd.DataFrame:
    d = ROOT / "data" / "processed"
    lm = json.loads((d / "label_maps.json").read_text(encoding="utf-8"))
    i2l = {v: k for k, v in lm["label_B"].items()}
    tr = pd.read_csv(d / "train.csv", dtype=str, keep_default_na=False)
    fa = pd.read_csv(d / "fa_dev.csv", dtype=str, keep_default_na=False)
    g = pd.concat([tr, fa], ignore_index=True)
    g["gold"] = g["label_B"].astype(int).map(i2l)
    g["n_words"] = g["yt_comment"].str.split().str.len()
    g["len_bin"] = pd.cut(g["n_words"], LEN_BINS, labels=LEN_LABELS)
    g["stereo"] = g["label_A"].astype(int)
    # nhãn đa số của các comment KHÁC cùng video (leave-one-out) -> "chủ đề video nghiêng về nhãn nào"
    def loo(grp):
        out = []
        for i in range(len(grp)):
            rest = grp["gold"].drop(grp.index[i])
            out.append(rest.mode().iloc[0] if len(rest) else None)
        return pd.Series(out, index=grp.index)
    g["video_major"] = g.groupby("video_id", group_keys=False).apply(loo)
    g["follows_video"] = g["gold"] == g["video_major"]
    return g


def load_runs() -> pd.DataFrame:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "results" / "runs").glob("*.json")]
    r = pd.DataFrame(rows)
    r = r[r["fold"].astype(str) != "full"].copy()
    r["fold"] = r["fold"].astype(int)
    r["model_s"] = r["model"].str.split("/").str[-1].replace({"xlm-roberta-large": "XLM-R", "mdeberta-v3-base": "mDeBERTa",
                                                              "tfidf_lr": "TF-IDF"})
    r["cfg"] = r["model_s"] + " | " + r["context"] + " | " + r["train_langs"]
    return r


def long_preds(runs: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """1 dòng = 1 (run, comment). Chỉ fold 0,1 để mọi cấu hình so trên cùng tập."""
    parts = []
    for _, r in runs[runs["fold"].isin([0, 1])].iterrows():
        p = pd.read_csv(ROOT / "results" / "preds" / f"{r['run_id']}.csv", dtype=str)
        p["run_id"], p["cfg"], p["fold"], p["seed"] = r["run_id"], r["cfg"], r["fold"], r["seed"]
        parts.append(p)
    lp = pd.concat(parts, ignore_index=True).merge(
        gold[["StereoQueerEval_id", "lang", "video_id", "gold", "n_words", "len_bin", "stereo", "follows_video"]],
        on="StereoQueerEval_id", how="left")
    lp["is_fa"] = lp["lang"] == "FA"
    lp["correct"] = lp["pred"] == lp["gold"]
    return lp


def per_run(lp: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """macro-F1 trong từng nhóm, tính riêng từng run (mỗi run giữ đúng fold của nó)."""
    return (lp.groupby(["cfg", "fold", "seed"] + by, observed=True)
            .apply(lambda g: pd.Series({"macro_f1": mf1(g["gold"], g["pred"]), "acc": g["correct"].mean(), "n": len(g)}))
            .reset_index())


def mean_sd(df, keys, col="macro_f1"):
    return df.groupby(keys, observed=True)[col].agg(["mean", "std", "count"]).round(4).reset_index()


def paired_delta(pr: pd.DataFrame, a: str, b: str, by: list[str]) -> pd.DataFrame:
    """b - a, ghép cặp theo (fold, seed): cùng dữ liệu train/test, cùng seed -> loại bớt nhiễu giữa các fold."""
    x = pr[pr["cfg"] == a].set_index(["fold", "seed"] + by)["macro_f1"]
    y = pr[pr["cfg"] == b].set_index(["fold", "seed"] + by)["macro_f1"]
    d = (y - x).dropna().rename("delta").reset_index()
    out = d.groupby(by, observed=True)["delta"].agg(["mean", "std", "count"]).reset_index() if by else \
        pd.DataFrame([d["delta"].agg(["mean", "std", "count"])])
    out["win_runs"] = (d.groupby(by, observed=True)["delta"].apply(lambda s: int((s > 0).sum())).values if by
                       else int((d["delta"] > 0).sum()))
    return out.round(4)


def majority(lp: pd.DataFrame, cfg: str) -> pd.DataFrame:
    """Dự đoán theo đa số 3 seed (hoà -> lấy seed 42)."""
    s = lp[lp["cfg"] == cfg]
    def vote(g):
        m = g["pred"].mode()
        return m.iloc[0] if len(m) == 1 else g.sort_values("seed")["pred"].iloc[0]
    v = {k: vote(g) for k, g in s.groupby(["StereoQueerEval_id", "fold"])}
    return pd.DataFrame([(k[0], k[1], p) for k, p in v.items()], columns=["StereoQueerEval_id", "fold", "pred"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, runs = load_gold(), load_runs()
    lp = long_preds(runs, gold)
    held, fa = lp[~lp["is_fa"]], lp[lp["is_fa"]]
    X0, XT, XD = "XLM-R | none | EN,IT,NL", "XLM-R | ctx_title | EN,IT,NL", "XLM-R | ctx_title_desc | EN,IT,NL"
    M0, MT, MD = "mDeBERTa | none | EN,IT,NL", "mDeBERTa | ctx_title | EN,IT,NL", "mDeBERTa | ctx_title_desc | EN,IT,NL"
    E0 = "TF-IDF | none | EN,IT,NL"
    res = {}

    # 1. Bảng tổng, fold 0,1 (E0 cũng chỉ lấy fold 0,1 cho công bằng)
    pr_all = per_run(held, [])
    pr_fa = per_run(fa, [])
    t1 = mean_sd(pr_all, ["cfg"]).merge(mean_sd(pr_fa, ["cfg"])[["cfg", "mean", "std"]], on="cfg", suffixes=("", "_FA"))
    cls = (held.groupby(["cfg", "fold", "seed"]).apply(lambda g: pd.Series(
        dict(zip(["f1_" + c for c in CLASSES], f1_score(g["gold"], g["pred"], labels=CLASSES, average=None, zero_division=0)))))
        .groupby("cfg").mean().round(4).reset_index())
    t1 = t1.merge(cls, on="cfg").sort_values("mean", ascending=False)
    t1.to_csv(OUT / "01_overall_f01.csv", index=False)
    res["overall"] = t1

    # 2. Ngữ cảnh: chênh ghép cặp + theo độ dài comment + theo ngôn ngữ
    pr_len = per_run(held, ["len_bin"])
    pr_lang = per_run(lp, ["lang"])
    rows = []
    for name, a, b in [("XLM-R title-none", X0, XT), ("XLM-R desc-none", X0, XD), ("XLM-R desc-title", XT, XD),
                       ("mDeBERTa title-none", M0, MT), ("mDeBERTa desc-none", M0, MD)]:
        d = paired_delta(pr_all, a, b, []); d.insert(0, "so_sanh", name); rows.append(d)
    t2 = pd.concat(rows); t2.to_csv(OUT / "02_context_paired.csv", index=False); res["ctx_paired"] = t2
    rows = []
    for name, a, b in [("XLM-R title-none", X0, XT), ("XLM-R desc-none", X0, XD), ("mDeBERTa title-none", M0, MT)]:
        d = paired_delta(pr_len, a, b, ["len_bin"]); d.insert(0, "so_sanh", name); rows.append(d)
    t3 = pd.concat(rows)
    sizes = held[held["cfg"] == X0].drop_duplicates("StereoQueerEval_id")["len_bin"].value_counts().rename("n_comment")
    t3 = t3.merge(sizes, left_on="len_bin", right_index=True)
    t3.to_csv(OUT / "03_context_by_length.csv", index=False); res["ctx_len"] = t3
    t3b = mean_sd(pr_len[pr_len["cfg"].isin([E0, X0, XT])], ["cfg", "len_bin"])
    t3b.to_csv(OUT / "03b_f1_by_length.csv", index=False); res["f1_len"] = t3b
    rows = []
    for name, a, b in [("XLM-R title-none", X0, XT), ("XLM-R desc-none", X0, XD)]:
        d = paired_delta(pr_lang, a, b, ["lang"]); d.insert(0, "so_sanh", name); rows.append(d)
    t4 = pd.concat(rows); t4.to_csv(OUT / "04_context_by_lang.csv", index=False); res["ctx_lang"] = t4

    # 3. Ngữ cảnh và "chủ đề video": comment có nhãn trùng / khác đa số của video
    pr_fv = per_run(held, ["follows_video"])
    t5 = mean_sd(pr_fv[pr_fv["cfg"].isin([E0, X0, XT, XD])], ["cfg", "follows_video"], "acc")
    t5.to_csv(OUT / "05_video_majority.csv", index=False); res["video_major"] = t5
    share = held.drop_duplicates("StereoQueerEval_id")["follows_video"].mean()
    res["share_follows_video"] = round(float(share), 3)
    # model có "đoán theo video" nhiều hơn khi có title không: tỉ lệ pred == nhãn đa số video
    vm = gold.set_index("StereoQueerEval_id")["video_major"]
    held = held.assign(pred_eq_video=held["pred"].values == vm.reindex(held["StereoQueerEval_id"]).values)
    t5b = held[held["cfg"].isin([E0, X0, XT, XD])].groupby(["cfg", "fold", "seed"])["pred_eq_video"].mean() \
        .groupby("cfg").agg(["mean", "std"]).round(4).reset_index()
    t5b.to_csv(OUT / "05b_pred_follows_video.csv", index=False); res["pred_follows_video"] = t5b

    # 4. Ma trận nhầm lẫn (cộng 6 run, chuẩn hoá theo hàng = nhãn thật)
    def cm(cfg, sub):
        s = sub[sub["cfg"] == cfg]
        m = pd.crosstab(s["gold"], s["pred"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        return (m.div(m.sum(1), axis=0) * 100).round(1)
    cms = {}
    for cfg in [E0, X0, XT]:
        cms[cfg] = cm(cfg, held); cms[cfg + " (FA)"] = cm(cfg, fa)
    pd.concat(cms).to_csv(OUT / "06_confusion_pct.csv"); res["cm"] = cms

    # 5. Định kiến (nhãn A) và lỗi: comment có định kiến nhưng không thù ghét bị đoán là hate?
    pr_st = held[held["cfg"].isin([E0, X0, XT])].assign(
        grp=lambda d: np.select([(d.gold == "no") & (d.stereo == 1), (d.gold == "no") & (d.stereo == 0),
                                 (d.gold != "no") & (d.stereo == 1), (d.gold != "no") & (d.stereo == 0)],
                                ["no + định kiến", "no, không định kiến", "hate + định kiến", "hate, không định kiến"], "?"))
    pr_st["pred_hate"] = pr_st["pred"] != "no"
    t7 = pr_st.groupby(["cfg", "grp", "fold", "seed"])["pred_hate"].mean().groupby(["cfg", "grp"]).agg(["mean", "std"]) \
        .round(3).reset_index()
    t7 = t7.merge(pr_st[pr_st.cfg == X0].drop_duplicates("StereoQueerEval_id")["grp"].value_counts().rename("n"),
                  left_on="grp", right_index=True)
    t7.to_csv(OUT / "07_stereotype_pred_hate.csv", index=False); res["stereo"] = t7

    # 6. Theo video: video khó nhất (độ chính xác trung bình, cấu hình XLM-R title)
    vid = held[held["cfg"] == XT].groupby("video_id").agg(acc=("correct", "mean"), n=("StereoQueerEval_id", "nunique"),
                                                          lang=("lang", "first"))
    vg = gold.groupby("video_id").agg(hate_rate=("gold", lambda s: (s != "no").mean()),
                                      impl_rate=("gold", lambda s: (s == "yes_implicit").mean()),
                                      n_labels=("gold", "nunique"))
    vid = vid.join(vg)
    vid = vid[vid["n"] >= 5]
    vid["purity"] = held[held.cfg == XT].drop_duplicates("StereoQueerEval_id").groupby("video_id")["follows_video"].mean()
    res["video_corr"] = vid[["acc", "hate_rate", "impl_rate", "purity"]].corr(method="spearman")["acc"].round(3)
    vid.sort_values("acc").to_csv(OUT / "08_video_difficulty.csv"); res["video"] = vid

    # 7. TF-IDF vs XLM-R + title trên từng câu (đa số 3 seed cho XLM-R)
    vx = majority(lp, XT).rename(columns={"pred": "pred_x"})
    e0 = lp[lp["cfg"] == E0][["StereoQueerEval_id", "fold", "pred"]].rename(columns={"pred": "pred_t"})
    both = vx.merge(e0, on=["StereoQueerEval_id", "fold"]).merge(
        gold[["StereoQueerEval_id", "gold", "lang", "n_words", "yt_comment", "ctx_title"]], on="StereoQueerEval_id")
    both = both[both["lang"] != "FA"].drop_duplicates("StereoQueerEval_id")
    both["kq"] = np.select([(both.pred_x == both.gold) & (both.pred_t == both.gold), both.pred_x == both.gold,
                            both.pred_t == both.gold], ["cả hai đúng", "chỉ XLM-R đúng", "chỉ TF-IDF đúng"], "cả hai sai")
    t9 = pd.crosstab(both["gold"], both["kq"], margins=True)
    t9.to_csv(OUT / "09_tfidf_vs_xlmr.csv"); res["vs"] = t9
    res["mf1_vote"] = round(mf1(both.gold, both.pred_x), 4)

    # 8. Độ ổn định: run sập / chưa học (loss cuối)
    runs["loss_end"] = runs["train_loss_per_epoch"].apply(lambda x: x[-1] if isinstance(x, list) and x else np.nan)
    t10 = runs[runs["model_s"] != "TF-IDF"].groupby("cfg").agg(
        loss_end=("loss_end", "mean"), loss_max=("loss_end", "max"), min_f1=("macro_f1", "min"),
        n_collapse=("single_class_warning", "sum"), phut_moi_run=("time_sec", lambda s: s.mean() / 60)).round(3)
    t10.to_csv(OUT / "10_stability.csv"); res["stab"] = t10

    # 9. E4: train 1 ngôn ngữ -> chấm từng ngôn ngữ (ma trận chuyển giao)
    e4 = pr_lang[pr_lang["cfg"].str.startswith("XLM-R | none")]
    t11 = e4.groupby(["cfg", "lang"])["macro_f1"].mean().unstack().round(3)
    t11.to_csv(OUT / "11_cross_lingual.csv"); res["xling"] = t11

    # Ví dụ để đọc tay (CÓ TEXT THẬT -> chỉ để trong máy, không commit)
    ex = both[(both.kq == "cả hai sai") | ((both.gold == "yes_implicit") & (both.pred_x == "no"))]
    ex[["StereoQueerEval_id", "lang", "gold", "pred_x", "pred_t", "n_words", "yt_comment", "ctx_title"]] \
        .to_csv(OUT / "_examples_PRIVATE.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    for k, v in res.items():
        print(f"\n===== {k}")
        if isinstance(v, dict):
            for kk, vv in v.items():
                print("--", kk); print(vv)
        else:
            print(v)


if __name__ == "__main__":
    main()
