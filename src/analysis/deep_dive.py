"""Phân tích lỗi sâu một thí nghiệm (gộp mọi member) trên dự đoán out-of-fold. CẦN data/processed/train.csv.

Khác error_analysis.py (một cấu hình, ma trận nhầm + độ dài), script này hỏi "sai ở đâu":
  1. Ma trận nhầm lẫn và phân bố khối lỗi theo cặp (thật -> đoán), theo ngôn ngữ.
  2. Đường tắt theo video:
     - nhãn đa số video tính leave-one-out (bỏ chính câu đó);
     - so độ chính xác câu "thuận" và "ngược" đa số TRONG CÙNG nhãn thật (đối chứng cân lớp);
     - tỉ lệ câu ngược đa số bị đoán đúng bằng nhãn đa số video, so với mức kỳ vọng
       từ thói quen lỗi của nhóm thuận.
  3. Độ "thuần" và kích thước video; lỗi có dồn vào vài video không.
  4. Nhãn stereotype (Subtask A) × nhãn hate; theo target và nhóm danh tính (C_*).
  5. Độ dài câu, độ ổn định qua seed, câu trùng lặp.
  6. (--compare) So với thí nghiệm khác trên các fold chung: sửa / làm hỏng bao nhiêu câu, theo lớp và theo nhóm.

Gộp seed bằng bầu chọn đa số (hoà thì lấy seed nhỏ nhất). Chỉ lấy dòng EN/IT/NL thuộc fold giữ lại.

Ví dụ:
    python src/analysis/deep_dive.py --exp E1x8
    python src/analysis/deep_dive.py --exp E7 --compare E1x8

Đầu ra trong analysis_local/deep_dive_<exp>/ (gitignored, KHÔNG commit, KHÔNG gửi ra ngoài nhóm):
    numbers.md                 chỉ có số -> dùng cho báo cáo
    always_wrong_PRIVATE.csv   câu sai ở mọi seed (có comment thật) -> để nhóm đọc tay
    worst_videos_PRIVATE.csv   các video model sai nhiều nhất
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from data import ID_COL, load_train  # noqa: E402
from summarize import RESULTS_DIR, ROOT  # noqa: E402

L = ["no", "yes_implicit", "yes_explicit"]
SHORT = {"no": "no", "yes_implicit": "imp", "yes_explicit": "exp"}
ID_COLS = ["C_l", "C_g", "C_b", "C_t", "C_q", "C_i", "C_a", "C_nb", "C_lgbtqia"]
FILE_RE = re.compile(r"__f(?P<fold>\d+)__s(?P<seed>\d+)\.csv$")


def load_exp(exp: str, train: pd.DataFrame, folds: list[int] | None) -> pd.DataFrame:
    """Mọi file results/preds/<exp>__*__f<k>__s<seed>.csv (mọi member) -> 1 dòng / câu."""
    files = [f for f in sorted((RESULTS_DIR / "preds").glob(f"{exp}__*__f*__s*.csv")) if FILE_RE.search(f.name)]
    fold_of = train.set_index(ID_COL)["fold"]
    parts = []
    for f in files:
        m = FILE_RE.search(f.name)
        k = int(m["fold"])
        if folds is not None and k not in folds:
            continue
        p = pd.read_csv(f, dtype={ID_COL: str, "pred": str}, keep_default_na=False)
        p = p[p[ID_COL].isin(fold_of.index)]
        p = p[fold_of.loc[p[ID_COL]].to_numpy() == k]  # chỉ dòng của fold giữ lại
        parts.append(p.assign(seed=int(m["seed"])))
    if not parts:
        sys.exit(f"Không thấy dự đoán out-of-fold nào cho {exp} (folds={folds})")
    d = pd.concat(parts).sort_values("seed")
    vote = d.groupby(ID_COL)["pred"].agg(lambda s: s.value_counts(sort=True).index[0])  # hoà -> seed nhỏ nhất
    gold = train.set_index(ID_COL)["label_str"]
    d["ok"] = d["pred"].to_numpy() == gold.loc[d[ID_COL]].to_numpy()
    g = d.groupby(ID_COL)
    out = pd.DataFrame({"pred": vote, "nseed": g.size(), "ncorrect": g["ok"].sum()}).reset_index()
    return train.merge(out, on=ID_COL).rename(columns={"label_str": "gold"})


def mf1(d: pd.DataFrame) -> float:
    return f1_score(d["gold"], d["pred"], labels=L, average="macro", zero_division=0)


def acc_table(d: pd.DataFrame, col: str, min_n: int = 30) -> pd.DataFrame:
    g = d.assign(ok=d["gold"] == d["pred"]).groupby(col, observed=True)
    t = pd.DataFrame({"n": g.size(), "acc": g["ok"].mean().round(3)})
    return t[t["n"] >= min_n]


def cm_table(d: pd.DataFrame) -> pd.DataFrame:
    c = confusion_matrix(d["gold"], d["pred"], labels=L)
    return pd.DataFrame(c, index=[f"gold {SHORT[x]}" for x in L], columns=[f"pred {SHORT[x]}" for x in L])


def add_video_cols(E: pd.DataFrame) -> pd.DataFrame:
    oh = pd.get_dummies(E["gold"]).reindex(columns=L, fill_value=0).astype(int)
    others = oh.groupby(E["video_id"]).transform("sum") - oh  # bỏ chính câu đó
    has = others.sum(axis=1) > 0
    E["loo_major"] = "none"
    E.loc[has, "loo_major"] = others[has].idxmax(axis=1)
    E["counter"] = np.select([E["loo_major"] == "none", E["loo_major"] == E["gold"]],
                             ["single", "consistent"], "counter")
    E["vsize"] = E.groupby("video_id")["gold"].transform("size")
    E["purity"] = E["video_id"].map(E.groupby("video_id")["gold"].agg(lambda s: s.value_counts(normalize=True).iloc[0]))
    return E


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="exp_id, ví dụ E1x8 (gộp mọi member)")
    ap.add_argument("--folds", default=None, help="ví dụ 0,1 (mặc định: mọi fold có dự đoán)")
    ap.add_argument("--compare", default=None, help="exp_id để so trên các fold chung, ví dụ E1x8")
    ap.add_argument("--out", default=None, help="mặc định analysis_local/deep_dive_<exp>")
    ap.add_argument("--data_dir", default=None)
    a = ap.parse_args()

    folds = [int(x) for x in a.folds.split(",")] if a.folds else None
    out = Path(a.out) if a.out else ROOT / "analysis_local" / f"deep_dive_{a.exp}"
    out.mkdir(parents=True, exist_ok=True)
    if out.parent.name == "analysis_local":
        (out.parent / ".gitignore").write_text("*\n")
    tr = load_train(path=a.data_dir)
    E = add_video_cols(load_exp(a.exp, tr, folds))
    lines: list[str] = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        lines.append(s)

    def table(t: pd.DataFrame):
        say("```\n" + t.to_string() + "\n```")

    used = sorted(E["fold"].unique().tolist())
    say(f"# Deep dive {a.exp}: fold {used}, n={len(E)}, macro-F1 (bầu chọn seed) {mf1(E):.4f}")
    say("Theo ngôn ngữ:", {k: round(mf1(g), 3) for k, g in E.groupby("lang")})

    say("\n## 1. Ma trận nhầm lẫn (hàng = thật, cột = đoán)")
    table(cm_table(E))
    err = E[E["gold"] != E["pred"]]
    pairs = (err["gold"].map(SHORT) + "->" + err["pred"].map(SHORT)).value_counts(normalize=True).round(3)
    say(f"Tỉ lệ sai {len(err) / len(E):.1%}. Khối lỗi theo cặp:", pairs.to_dict())
    for k, g in E.groupby("lang"):
        e = g[g["gold"] != g["pred"]]
        top = (e["gold"].map(SHORT) + "->" + e["pred"].map(SHORT)).value_counts(normalize=True).round(2).head(3)
        say(f"- {k}: sai {len(e) / len(g):.1%}; cặp lớn nhất {top.to_dict()}")

    say("\n## 2. Đường tắt theo video (đa số video leave-one-out)")
    say("Số câu theo nhóm:", E["counter"].value_counts().to_dict())
    b = E[E["loo_major"] != "none"]
    say(f"Baseline chỉ đoán nhãn đa số video (oracle, dùng nhãn thật cùng video): macro-F1 "
        f"{f1_score(b['gold'], b['loo_major'], labels=L, average='macro'):.4f}; model {mf1(b):.4f}")
    cons, cnt = E[E["counter"] == "consistent"], E[E["counter"] == "counter"]
    say(f"Macro-F1 thuận {mf1(cons):.4f} | ngược {mf1(cnt):.4f}")
    t = (E[E["counter"] != "single"].assign(ok=lambda x: x["gold"] == x["pred"])
         .pivot_table(index="gold", columns="counter", values="ok", aggfunc=["mean", "size"]))
    t.columns = [f"{x}_{y}" for x, y in t.columns]
    t["chênh"] = t["mean_consistent"] - t["mean_counter"]
    say("Độ chính xác trong cùng nhãn thật (đối chứng cân lớp):")
    table(t.round(3))
    w = cons["gold"].value_counts(normalize=True)
    acc_s = cons.assign(ok=cons["gold"] == cons["pred"]).groupby("gold")["ok"].mean()
    acc_c = cnt.assign(ok=cnt["gold"] == cnt["pred"]).groupby("gold")["ok"].mean()
    say(f"Độ chính xác thuận {(acc_s * w).sum():.3f} | ngược, quy về cùng tỉ lệ lớp với nhóm thuận "
        f"{(acc_c * w).sum():.3f}")
    say("Tỉ lệ lớp, thuận:", w.round(3).to_dict(), "| ngược:", cnt["gold"].value_counts(normalize=True).round(3).to_dict())
    ec = cnt[cnt["gold"] != cnt["pred"]]
    habit = (cons[cons["gold"] != cons["pred"]].groupby("gold")["pred"].value_counts(normalize=True))
    expect = ec.apply(lambda r: habit.get((r["gold"], r["loo_major"]), 0.0), axis=1)
    say(f"Câu ngược đa số bị đoán sai: {(ec['pred'] == ec['loo_major']).mean():.1%} đoán đúng nhãn đa số video, "
        f"kỳ vọng {expect.mean():.1%} theo thói quen lỗi của nhóm thuận (n={len(ec)})")
    for gl, s in ec.groupby("gold"):
        say(f"- thật {SHORT[gl]}: {(s['pred'] == s['loo_major']).mean():.1%} so với kỳ vọng {expect[s.index].mean():.1%} (n={len(s)})")

    say("\n## 3. Theo độ thuần và kích thước video")
    table(acc_table(E.assign(purity_bin=pd.cut(E["purity"], [0, .5, .7, .9, 1.0], include_lowest=True)), "purity_bin"))
    table(acc_table(E.assign(vsize_bin=pd.cut(E["vsize"], [0, 5, 10, 20, 50, 10_000])), "vsize_bin"))
    pv = E.assign(ok=E["gold"] == E["pred"]).groupby("video_id").agg(n=("ok", "size"), acc=("ok", "mean"),
                                                                       lang=("lang", "first"), title=("ctx_title", "first"))
    pv = pv[pv["n"] >= 10].sort_values("acc")
    worst = pv.head(15)
    n_err = (E["gold"] != E["pred"]).sum()
    say(f"Video ≥10 câu: {len(pv)}; độ chính xác p10 {pv['acc'].quantile(.1):.2f} / trung vị {pv['acc'].median():.2f} / "
        f"p90 {pv['acc'].quantile(.9):.2f}. 15 video tệ nhất chứa {worst['n'].sum()} câu và "
        f"{((1 - worst['acc']) * worst['n']).sum() / n_err:.1%} tổng số lỗi")

    say("\n## 4. Stereotype (Subtask A) × hate, target, nhóm danh tính")
    table(pd.crosstab(E["stereotype"], E["gold"], margins=True))
    table(E.assign(ok=E["gold"] == E["pred"]).groupby(["gold", "stereotype"])["ok"].agg(["size", "mean"]).round(3))
    no = E[E["gold"] == "no"]
    say("Tỉ lệ báo nhầm (thật no, đoán hate) theo stereotype:",
        no.assign(fp=no["pred"] != "no").groupby("stereotype")["fp"].mean().round(3).to_dict())
    table(acc_table(E.assign(target=E["target"].replace("", "none")), "target", 40).sort_values("acc"))
    rows = []
    for c in [c for c in ID_COLS if c in E]:
        s = E[E[c] > 0]
        if len(s) >= 30:
            rows.append({"nhóm": c, "n": len(s), "acc": round((s["gold"] == s["pred"]).mean(), 3),
                         "macro_f1": round(mf1(s), 3), "tỉ lệ exp": round((s["gold"] == "yes_explicit").mean(), 2)})
    if rows:
        table(pd.DataFrame(rows).set_index("nhóm"))

    say("\n## 5. Độ dài, độ ổn định qua seed, câu trùng")
    E["n_words"] = E["yt_comment"].str.split().str.len().fillna(0)
    t = acc_table(E.assign(len_bin=pd.cut(E["n_words"], [-1, 5, 10, 20, 40, 80, 100_000])), "len_bin")
    t["tỉ lệ imp"] = (E.assign(len_bin=pd.cut(E["n_words"], [-1, 5, 10, 20, 40, 80, 100_000]))
                      .groupby("len_bin", observed=True)["gold"].apply(lambda s: (s == "yes_implicit").mean()).round(3))
    table(t)
    always = E["ncorrect"] == 0
    say("Số seed đoán đúng:", E["ncorrect"].value_counts().sort_index().to_dict(),
        f"-> sai ở mọi seed {always.mean():.1%}, dao động {((E['ncorrect'] > 0) & (E['ncorrect'] < E['nseed'])).mean():.1%}")
    say("Sai ở mọi seed, theo nhãn thật:", E.loc[always, "gold"].value_counts().to_dict())
    norm = E["yt_comment"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    dup = E.assign(norm=norm).groupby("norm").filter(lambda g: len(g) > 1)
    conf = dup.groupby("norm").filter(lambda g: g["gold"].nunique() > 1)
    say(f"Câu trùng: {dup['norm'].nunique()} nội dung / {len(dup)} dòng; nhãn mâu thuẫn: {conf['norm'].nunique()} nội dung")

    if a.compare:
        say(f"\n## 6. {a.exp} so với {a.compare} trên fold chung")
        B = load_exp(a.compare, tr, used).set_index(ID_COL)
        common = B.index.intersection(E[ID_COL])
        A_ = E.set_index(ID_COL).loc[common]
        B = B.loc[common]
        okA, okB = A_["gold"] == A_["pred"], B["gold"] == B["pred"]
        say(f"Fold {sorted(B['fold'].unique().tolist())}, n={len(common)}: macro-F1 {a.compare} {mf1(B):.4f} -> "
            f"{a.exp} {mf1(A_):.4f}; {a.exp} sửa {(~okB & okA).sum()} câu, làm hỏng {(okB & ~okA).sum()} câu")
        for gl in L:
            m = A_["gold"] == gl
            say(f"- thật {SHORT[gl]}: độ chính xác {okB[m].mean():.3f} -> {okA[m].mean():.3f} (n={m.sum()})")
        for grp in ["consistent", "counter"]:
            m = A_["counter"] == grp
            say(f"- nhóm {grp}: macro-F1 {mf1(B[m]):.3f} -> {mf1(A_[m]):.3f} (n={m.sum()})")

    (out / "numbers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cols = [ID_COL, "lang", "video_id", "gold", "pred", "ncorrect", "loo_major", "counter", "stereotype", "target",
            "ctx_title", "yt_comment"]
    E.loc[always, cols].sort_values(["gold", "pred", "lang"]).to_csv(out / "always_wrong_PRIVATE.csv", index=False)
    worst.to_csv(out / "worst_videos_PRIVATE.csv")
    print(f"\nĐã ghi {out} (numbers.md chỉ có số; *_PRIVATE.csv có comment thật, không commit)")


if __name__ == "__main__":
    main()
