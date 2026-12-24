"""Ghép (ensemble) xác suất của nhiều thí nghiệm: đánh giá lồng theo fold (eval) và tạo file nộp tập test (predict).

Thành phần ghép (--members) là TIỀN TỐ run_id, không phải tên người: E7, E1x8, E0__vy__tfidf_lr__none.
Mỗi thành phần lấy mọi file <tiền tố>__*__f<k>__s<seed>.csv của mọi người chạy (E1x8: Thọ chạy f0-1, Khiêm f2-4).
Tiền tố khớp nhiều cấu hình khác nhau (ví dụ "E0" khớp cả tfidf_lr lẫn tfidf_lr+demoji) -> báo lỗi.
File fold "full" (train toàn bộ) không bao giờ được dùng.

Các bước:
1. Mỗi thành phần, mỗi fold: trung bình cộng xác suất các seed có sẵn (căn theo ID; mọi seed phải cùng tập ID).
2. Ghép các thành phần (--method):
   - mean : trung bình cộng xác suất;
   - geo  : trung bình log-xác suất, trọng số bằng nhau (trung bình nhân, chuẩn hoá lại tổng = 1);
   - stack: LogisticRegression đa lớp trên log-xác suất (3 cột / thành phần), class_weight="balanced".
     Stacker chỉ học trên dòng EN/IT/NL có nhãn, không bao giờ học trên FA.
     eval   : lồng theo fold, fold k được chấm bằng stacker học trên các fold còn lại;
     predict: học trên TOÀN BỘ dòng OOF EN/IT/NL (results/probs).
   File xác suất làm tròn 6 chữ số nên kẹp dưới ở 1e-6 trước khi lấy log.
3. Dòng FA chỉ ghép thành phần transformer: thành phần có "tfidf" trong tên cấu hình bị bỏ ở dòng FA
   (stack: một stacker riêng chỉ gồm thành phần transformer, học trên cùng các dòng EN/IT/NL).

eval: bảng macro-F1 (src/metrics.py) từng fold + TB ± SD qua fold (SD mẫu, ddof=1):
  macro = chung các dòng EN/IT/NL của fold giữ lại; EN / IT / NL = từng ngôn ngữ; FA = 100 dòng dev, mỗi fold
  chấm bằng các model của fold đó (chỉ để tham khảo). Δ = chênh lệch ghép cặp theo fold so với thành phần đầu
  tiên (TB seed, không ghép), kèm số fold thắng. Thêm dòng "FA gộp các fold": trung bình xác suất FA của các
  fold rồi mới chấm, đúng cách predict làm với tập test. Chỉ dùng các fold mà MỌI thành phần đều có file.

predict (tập test, BTC phát hành 10/1/2027): CV bagging. Mỗi thành phần, mỗi fold: trung bình seed trên file
  xác suất test (--test_glob, mặc định results/test_probs/<run_id>.csv do train_transformer.py --test_file ghi;
  cùng 4 cột với results/probs, có thể thêm cột lang); ghép theo --method
  (stack: stacker học trên toàn bộ OOF); trung bình xác suất của các fold; argmax.
  GIẢ ĐỊNH định dạng file nộp: evaluation/task_b_evaluation.py chỉ nhận 2 list nhãn chuỗi
  "no" / "yes_explicit" / "yes_implicit" (y_true, y_pred), không quy định tên file hay tên cột. Ta ghi 2 cột
  StereoQueerEval_id, hate_speech (đúng tên cột nhãn B trong TSV của BTC), mỗi ID test đúng 1 dòng, theo thứ
  tự file xác suất test đầu tiên; UTF-8; đuôi .tsv thì ngăn cách bằng tab, còn lại dấu phẩy.
  Sửa lại khi BTC công bố hướng dẫn nộp bài.
  GIẢ ĐỊNH ngôn ngữ từng dòng test (để bỏ TF-IDF ở dòng FA): lấy cột lang nếu file xác suất test có; nếu không,
  suy từ ID giống fa_dev (development_FA_0001 -> FA): đoạn EN/IT/NL/FA đứng giữa các dấu "_".
  Có thành phần TF-IDF mà một dòng không rõ ngôn ngữ -> báo lỗi (không đoán).
  Mọi file xác suất test (mọi thành phần, fold, seed) phải cùng tập ID.

Ví dụ:
    python src/ensemble.py eval --members E7,E1x8 --method geo
    python src/ensemble.py eval --members E7,E1x8,E0__vy__tfidf_lr__none --method stack --out results/analysis/ens.md
    python src/ensemble.py predict --members E7,E1x8 --method geo \\
        --test_glob "results/test_probs/{exp}__*__f{k}__s*.csv" --out submission.csv
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ID_COL, TRAIN_LANGS, parse_list  # noqa: E402
from metrics import macro_f1  # noqa: E402
from summarize import RESULTS_DIR, to_markdown  # noqa: E402

PROB_COLS = ["p_no", "p_implicit", "p_explicit"]
LABELS = ["no", "yes_implicit", "yes_explicit"]      # cùng thứ tự PROB_COLS (label_B 0, 1, 2)
METHODS = ("geo", "mean", "stack")
EPS = 1e-6
LABEL_COL = "hate_speech"                             # tên cột nhãn B trong TSV của BTC
PROBS_GLOB = str(RESULTS_DIR / "probs" / "{exp}__*__f{k}__s*.csv")
TEST_GLOB = str(RESULTS_DIR / "test_probs" / "{exp}__*__f{k}__s*.csv")   # train_transformer.py --test_file ghi vào đây
FILE_RE = re.compile(r"__f(?P<fold>\d+)__s(?P<seed>\d+)\.csv$")
LANG_RE = re.compile(r"(?:^|_)(EN|IT|NL|FA)(?:_|$)", re.IGNORECASE)


@dataclass
class Member:
    """Một thành phần ghép. probs: fold -> DataFrame xác suất đã trung bình seed (index = ID)."""
    name: str
    probs: dict[int, pd.DataFrame]
    n_files: dict[int, int]
    tfidf: bool


# ---------------------------------------------------------------- đọc file

def read_probs(path) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={ID_COL: str, "lang": str}, keep_default_na=False)
    miss = [c for c in [ID_COL, *PROB_COLS] if c not in d]
    if miss:
        raise ValueError(f"{path}: thiếu cột {miss}")
    if d[ID_COL].duplicated().any():
        raise ValueError(f"{path}: có ID trùng")
    return d.set_index(ID_COL)


def seed_mean(paths) -> pd.DataFrame:
    """Trung bình cộng xác suất các file cùng thành phần, cùng fold. Giữ thứ tự dòng và cột lang của file đầu."""
    frames = [read_probs(p) for p in paths]
    first = frames[0]
    for p, d in zip(paths[1:], frames[1:]):
        if len(d) != len(first) or not d.index.isin(first.index).all():
            raise ValueError(f"{p}: tập ID khác {paths[0]}")
    P = np.mean([d.loc[first.index, PROB_COLS].to_numpy(float) for d in frames], axis=0)
    out = pd.DataFrame(P, index=first.index, columns=PROB_COLS)
    if "lang" in first:
        out["lang"] = first["lang"].str.strip().str.upper()
    return out


def _config(path) -> str:
    """run_id bỏ người chạy, fold, seed: E1x8 của Thọ và của Khiêm là cùng một cấu hình."""
    parts = FILE_RE.sub("", Path(path).name).split("__")
    return "__".join(parts[:1] + parts[2:])


def load_member(name: str, pattern: str, folds) -> Member:
    """Mọi file khớp pattern ({exp} -> name, {k} -> fold). Fold không có file thì bỏ qua."""
    if "{exp}" not in pattern or "{k}" not in pattern:
        raise ValueError(f"pattern phải chứa {{exp}} và {{k}}: {pattern}")
    probs, n_files, configs = {}, {}, set()
    for k in folds:
        paths = sorted(p for p in glob.glob(pattern.replace("{exp}", name).replace("{k}", str(k)))
                       if (m := FILE_RE.search(Path(p).name)) and int(m["fold"]) == k)
        if paths:
            probs[k], n_files[k] = seed_mean(paths), len(paths)
            configs |= {_config(p) for p in paths}
    if not probs:
        raise FileNotFoundError(f"Không thấy file nào cho '{name}' (pattern {pattern}, fold {list(folds)})")
    if len(configs) > 1:
        raise ValueError(f"'{name}' khớp nhiều cấu hình {sorted(configs)}: ghi tiền tố cụ thể hơn")
    return Member(name, probs, n_files, tfidf=any("tfidf" in c.lower() for c in configs))


def common_folds(members, folds=None) -> list[int]:
    ks = set.intersection(*(set(m.probs) for m in members))
    if folds is not None:
        ks &= set(folds)
    if not ks:
        raise ValueError("Không có fold nào mà mọi thành phần đều có file")
    return sorted(ks)


def load_gold() -> pd.DataFrame:
    """Nhãn thật: train EN/IT/NL (fold từ data/folds.csv) + FA dev. Cột ID, lang, fold, label. Cần data/processed/."""
    from data import load_fa_dev, load_train
    tr, fa = load_train(), load_fa_dev().assign(fold=-1)
    return (pd.concat([tr, fa], ignore_index=True)[[ID_COL, "lang", "fold", "label_str"]]
            .rename(columns={"label_str": "label"}))


def infer_lang(sid: str) -> str:
    """development_FA_0001 -> FA; không nhận ra -> '?'."""
    m = LANG_RE.search(str(sid))
    return m.group(1).upper() if m else "?"


# ---------------------------------------------------------------- ghép

def _log(P):
    return np.log(np.clip(P, EPS, 1.0))


def combine(mats, method: str) -> np.ndarray:
    """mean / geo của các ma trận xác suất (n, 3) cùng thứ tự dòng -> (n, 3), mỗi dòng tổng = 1."""
    if method == "mean":
        return np.mean(mats, axis=0)
    if method == "geo":
        z = np.mean([_log(m) for m in mats], axis=0)
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)
    raise ValueError(f"combine chỉ nhận mean/geo, nhận '{method}'")


def fit_stacker(mats, y) -> LogisticRegression:
    """mats: list ma trận (n, 3) từng thành phần; y: chỉ số nhãn 0/1/2 theo LABELS."""
    return LogisticRegression(class_weight="balanced", max_iter=2000).fit(np.hstack([_log(m) for m in mats]), y)


def stack_proba(clf: LogisticRegression, mats) -> np.ndarray:
    out = np.zeros((len(mats[0]), len(LABELS)))
    out[:, clf.classes_] = clf.predict_proba(np.hstack([_log(m) for m in mats]))
    return out


def _mats(members, k, ids) -> list[np.ndarray]:
    out = []
    for m in members:
        d = m.probs[k]
        miss = ~pd.Index(ids).isin(d.index)
        if miss.any():
            raise ValueError(f"{m.name} fold {k}: thiếu {int(miss.sum())} ID")
        out.append(d.loc[ids, PROB_COLS].to_numpy(float))
    return out


def _labeled_folds(members, gold, folds):
    """Mỗi fold k: (các dòng EN/IT/NL của fold k, ma trận xác suất từng thành phần, nhãn 0/1/2)."""
    bad = set(gold["label"]) - set(LABELS)
    if bad:
        raise ValueError(f"nhãn lạ trong gold: {bad}")
    lab = {l: i for i, l in enumerate(LABELS)}
    out = {}
    for k in folds:
        rows = gold[(gold["lang"] != "FA") & (gold["fold"] == k)]
        out[k] = (rows, _mats(members, k, rows[ID_COL]), rows["label"].map(lab).to_numpy())
    return out


def _frame(rows, k, P) -> pd.DataFrame:
    d = rows[[ID_COL, "lang", "label"]].reset_index(drop=True).assign(fold=k)
    d[PROB_COLS] = P
    return d


def oof_combined(members, method: str, gold: pd.DataFrame, folds=None) -> pd.DataFrame:
    """Xác suất đã ghép trên dữ liệu có nhãn, lồng theo fold.

    Mỗi fold k: các dòng EN/IT/NL của fold k (mọi thành phần) + các dòng FA lấy từ file fold k (chỉ thành phần
    transformer; bỏ nếu file thiếu dòng FA). Trả DataFrame: ID, lang, label, fold, p_no, p_implicit, p_explicit.
    """
    if method not in METHODS:
        raise ValueError(f"method phải là một trong {METHODS}")
    folds = common_folds(members, folds)
    data = _labeled_folds(members, gold, folds)
    fa_idx = [i for i, m in enumerate(members) if not m.tfidf]
    fa_rows = gold[gold["lang"] == "FA"]
    parts = []
    for k in folds:
        rows, X, _ = data[k]
        if method == "stack":
            tr = [j for j in folds if j != k]
            if not tr:
                raise ValueError("stack cần ít nhất 2 fold")
            Xtr = [np.vstack([data[j][1][i] for j in tr]) for i in range(len(members))]
            ytr = np.concatenate([data[j][2] for j in tr])
            clf = fit_stacker(Xtr, ytr)
            P = stack_proba(clf, X)
        else:
            P = combine(X, method)
        parts.append(_frame(rows, k, P))

        fa_members = [members[i] for i in fa_idx]
        if fa_members and len(fa_rows) and all(fa_rows[ID_COL].isin(m.probs[k].index).all() for m in fa_members):
            Xfa = _mats(fa_members, k, fa_rows[ID_COL])
            if method == "stack":
                clf_fa = clf if len(fa_idx) == len(members) else fit_stacker([Xtr[i] for i in fa_idx], ytr)
                Pfa = stack_proba(clf_fa, Xfa)
            else:
                Pfa = combine(Xfa, method)
            parts.append(_frame(fa_rows, k, Pfa))
    return pd.concat(parts, ignore_index=True)


def _pred(d: pd.DataFrame) -> np.ndarray:
    return np.asarray(LABELS)[d[PROB_COLS].to_numpy(float).argmax(axis=1)]


def fold_scores(comb: pd.DataFrame) -> pd.DataFrame:
    """macro-F1 từng fold: macro (EN/IT/NL chung), EN, IT, NL, FA. index = fold."""
    comb = comb.assign(pred=_pred(comb))
    rows = {}
    for k, g in comb.groupby("fold"):
        h, f = g[g["lang"] != "FA"], g[g["lang"] == "FA"]
        r = {"macro": macro_f1(h["label"], h["pred"])}
        for l in TRAIN_LANGS:
            s = h[h["lang"] == l]
            r[l] = macro_f1(s["label"], s["pred"]) if len(s) else np.nan
        r["FA"] = macro_f1(f["label"], f["pred"]) if len(f) else np.nan
        rows[k] = r
    return pd.DataFrame.from_dict(rows, orient="index")


def bagged_fa(comb: pd.DataFrame) -> float:
    """FA khi trung bình xác suất của mọi fold rồi mới chấm (giống predict)."""
    f = comb[comb["lang"] == "FA"]
    if f.empty:
        return np.nan
    g = f.groupby(ID_COL).agg({**{c: "mean" for c in PROB_COLS}, "label": "first"})
    return macro_f1(g["label"], _pred(g))


def eval_table(comb: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Bảng số: fold 0..4 + 'mean' + 'std'. Cột macro, EN, IT, NL, FA, ref (macro thành phần đầu), delta."""
    s, r = fold_scores(comb), fold_scores(ref)
    s["ref"] = r["macro"].reindex(s.index)
    s["delta"] = s["macro"] - s["ref"]
    return pd.concat([s, s.agg(["mean", "std"])])


# ---------------------------------------------------------------- predict

def predict(test_members, method: str, oof_members=None, gold=None, folds=None) -> pd.DataFrame:
    """CV bagging trên tập test. Trả DataFrame StereoQueerEval_id, hate_speech, lang (lang chỉ để in thống kê)."""
    if method not in METHODS:
        raise ValueError(f"method phải là một trong {METHODS}")
    folds = common_folds(test_members, folds)
    first = test_members[0].probs[folds[0]]
    ids = first.index
    for m in test_members:
        for k in folds:
            d = m.probs[k]
            if len(d) != len(ids) or not d.index.isin(ids).all():
                raise ValueError(f"{m.name} fold {k}: tập ID test khác file đầu tiên")
    lang = first["lang"] if "lang" in first else pd.Series([infer_lang(i) for i in ids], index=ids)
    is_fa = (lang == "FA").to_numpy()
    all_idx = list(range(len(test_members)))
    fa_idx = [i for i, m in enumerate(test_members) if not m.tfidf]
    has_tfidf = len(fa_idx) < len(all_idx)
    if has_tfidf and (lang == "?").any():
        raise ValueError(f"{int((lang == '?').sum())} dòng test không rõ ngôn ngữ: không thể bỏ TF-IDF ở dòng FA")
    if is_fa.any() and not fa_idx:
        raise ValueError("Tập test có dòng FA nhưng không có thành phần transformer nào")
    # (dòng nào, ghép thành phần nào): có TF-IDF thì dòng FA chỉ ghép transformer
    groups = [(~is_fa, all_idx), (is_fa, fa_idx)] if has_tfidf else [(np.ones(len(ids), bool), all_idx)]

    clfs = []
    if method == "stack":
        if oof_members is None or gold is None:
            raise ValueError("stack cần xác suất OOF (results/probs) và nhãn thật để học stacker")
        if [m.name for m in oof_members] != [m.name for m in test_members]:
            raise ValueError("thành phần OOF và test phải cùng thứ tự")
        data = _labeled_folds(oof_members, gold, common_folds(oof_members))
        Xtr = [np.vstack([X[i] for _, X, _ in data.values()]) for i in all_idx]
        ytr = np.concatenate([y for _, _, y in data.values()])
        clfs = [fit_stacker([Xtr[i] for i in sel], ytr) for _, sel in groups]

    P = np.zeros((len(ids), len(LABELS)))
    for k in folds:
        for g, (mask, sel) in enumerate(groups):
            if mask.any():
                X = _mats([test_members[i] for i in sel], k, ids[mask])
                P[mask] += stack_proba(clfs[g], X) if method == "stack" else combine(X, method)
    P /= len(folds)
    return pd.DataFrame({ID_COL: ids, LABEL_COL: np.asarray(LABELS)[P.argmax(axis=1)], "lang": lang.to_numpy()})


def write_submission(sub: pd.DataFrame, out) -> None:
    sep = "\t" if str(out).lower().endswith(".tsv") else ","
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sub[[ID_COL, LABEL_COL]].to_csv(out, sep=sep, index=False, encoding="utf-8", lineterminator="\n")


# ---------------------------------------------------------------- CLI

def _f(x, sign=False) -> str:
    return "–" if pd.isna(x) else (f"{x:+.4f}" if sign else f"{x:.4f}")


def _describe(members) -> list[str]:
    lines = [f"  {m.name}: " + " ".join(f"f{k}:{n}" for k, n in sorted(m.n_files.items())) + " file"
             + (" (TF-IDF, không dùng cho FA)" if m.tfidf else "") for m in members]
    return lines


def report(table: pd.DataFrame, members, method, comb, ref) -> str:
    ref_name = members[0].name
    folds = [k for k in table.index if k not in ("mean", "std")]
    cols = ["macro", "EN", "IT", "NL", "FA", "ref", "delta"]
    head = ["fold", "macro", "EN", "IT", "NL", "FA", f"macro {ref_name}", f"Δ macro vs {ref_name}"]
    rows = [[str(k)] + [_f(table.loc[k, c], c == "delta") for c in cols] for k in folds]
    mean, std = table.loc["mean"], table.loc["std"]
    rows.append(["TB ± SD"] + [f"{_f(mean[c], c == 'delta')} ± {_f(std[c])}" for c in cols])
    md = to_markdown(pd.DataFrame(rows, columns=head))
    fa_names = [m.name for m in members if not m.tfidf]
    s_ref = fold_scores(ref)
    won = int((table.loc[folds, "delta"] > 0).sum())
    lines = [f"Ghép {' + '.join(m.name for m in members)} | cách: {method} | fold: {','.join(map(str, folds))}",
             "Số file (seed) mỗi fold:", *_describe(members),
             f"FA chỉ ghép: {', '.join(fa_names) if fa_names else '(không có transformer -> bỏ FA)'}", "", md, "",
             f"Thắng {ref_name} (TB seed) ở {won}/{len(folds)} fold; Δ macro = {_f(mean['delta'], True)} ± "
             f"{_f(std['delta'])}.",
             f"{ref_name} một mình (TB seed): " + " | ".join(
                 f"{c} {_f(s_ref[c].mean())} ± {_f(s_ref[c].std())}" for c in ["macro", "EN", "IT", "NL", "FA"]),
             f"FA gộp các fold (như predict): ghép {_f(bagged_fa(comb))} | {ref_name} {_f(bagged_fa(ref))}"]
    return "\n".join(lines)


def cmd_eval(a) -> None:
    names = parse_list(a.members)
    members = [load_member(n, a.probs_glob, parse_list(a.folds, int)) for n in names]
    folds = common_folds(members)
    gold = load_gold()
    comb = oof_combined(members, a.method, gold, folds)
    ref = oof_combined(members[:1], "mean", gold, folds)
    table = eval_table(comb, ref)
    text = report(table, members, a.method, comb, ref)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        if a.out.lower().endswith(".csv"):
            table.rename_axis("fold").to_csv(a.out, encoding="utf-8")
        else:
            Path(a.out).write_text(text + "\n", encoding="utf-8")
        print(f"\nĐã ghi {a.out}")


def cmd_predict(a) -> None:
    names = parse_list(a.members)
    folds = parse_list(a.folds, int)
    test = [load_member(n, a.test_glob, folds) for n in names]
    oof = gold = None
    if a.method == "stack":
        oof = [load_member(n, a.probs_glob, folds) for n in names]
        gold = load_gold()
    sub = predict(test, a.method, oof, gold)
    write_submission(sub, a.out)
    used = common_folds(test, folds)
    print(f"Ghép {' + '.join(names)} | cách: {a.method} | gộp fold {','.join(map(str, used))}")
    print("Số file (seed) mỗi fold:", *_describe(test), sep="\n")
    if len(used) < 5:
        print(f"!!! Chỉ có {len(used)} fold chung cho mọi thành phần")
    print(f"\n{len(sub)} dòng -> {a.out}. Số nhãn theo ngôn ngữ:")
    print(pd.crosstab(sub["lang"], sub[LABEL_COL]).to_string())


def main(argv=None) -> None:
    for s in (sys.stdout, sys.stderr):   # in được ±, Δ, tiếng Việt trên console Windows
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("eval", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--members", required=True, help="tiền tố run_id, cách nhau dấu phẩy, ví dụ E7,E1x8")
        p.add_argument("--method", choices=METHODS, default="geo")
        p.add_argument("--folds", default="0,1,2,3,4")
        p.add_argument("--probs_glob", default=PROBS_GLOB, help="file xác suất OOF; {exp}, {k} được thay")
    sub.choices["eval"].add_argument("--out", default=None, help=".csv -> bảng số; đuôi khác -> markdown như in ra")
    sub.choices["predict"].add_argument("--test_glob", default=TEST_GLOB,
                                        help="file xác suất tập test; mặc định results/test_probs/{exp}__*__f{k}__s*.csv")
    sub.choices["predict"].add_argument("--out", required=True, help="file nộp (.csv hoặc .tsv)")
    a = ap.parse_args(argv)
    cmd_eval(a) if a.cmd == "eval" else cmd_predict(a)


if __name__ == "__main__":
    main()
