"""E0: TF-IDF (word 1–2 + char 2–5) + LogisticRegression(class_weight="balanced").

- 5-fold CV theo data/folds.csv: mỗi fold ghi 1 json (chấm fold giữ lại + FA dev).
- Sau đó train trên toàn bộ train -> dự đoán FA dev, ghi 1 json với fold = "full".
- Có ngữ cảnh: comment và ngữ cảnh có bộ TF-IDF riêng (từ trong tiêu đề không trộn với từ trong comment).
- Mỗi fold ghi thêm results/probs/<run_id>.csv: StereoQueerEval_id, p_no, p_implicit, p_explicit
  (cùng định dạng với train_transformer.py) để chỉnh ngưỡng (M0) và ensemble (M4).
- Tuỳ chọn biến thể (mỗi biến thể đổi 1 thứ, tên biến thể tự thêm vào tên model -> run_id không ghi đè nhau):
  --demojize (emoji -> chữ), --normalize (bỏ che chữ, rút ký tự kéo dài), --class_weight none,
  --dup_implicit (nhân đôi câu implicit trong phần train).

Ví dụ: python src/baseline_tfidf.py --context none --member khiem
       python src/baseline_tfidf.py --member vy --demojize
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CONTEXTS, TRAIN_LANGS, get_inputs, load_fa_dev, load_train, parse_list  # noqa: E402
from metrics import run_scores, warn_single_class  # noqa: E402
from summarize import RESULTS_DIR, make_run_id, save_run  # noqa: E402

MODEL_NAME = "tfidf_lr"
PROB_COLS = {"no": "p_no", "yes_implicit": "p_implicit", "yes_explicit": "p_explicit"}

# Chuẩn hoá chữ bị che / kéo dài (chỉ dùng khi --normalize)
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "@": "a", "$": "s"})
_MASKED = re.compile(r"(?<=[^\W\d_])[*#@$0-9]+(?=[^\W\d_])")   # ký tự che nằm giữa 2 chữ cái: f*ck, h0mo
_ELONG = re.compile(r"(.)\1{2,}")                                 # >= 3 ký tự giống nhau -> 2


def normalize_text(s: str) -> str:
    s = _MASKED.sub(lambda m: m.group(0).translate(_LEET) if m.group(0).isdigit() or "@" in m.group(0)
                    or "$" in m.group(0) else "", s)
    return _ELONG.sub(r"\1\1", s)


def demojize_text(s: str) -> str:
    import emoji
    return emoji.demojize(s, delimiters=(" ", " "))


def preprocess(texts: list[str], demojize: bool, normalize: bool) -> list[str]:
    if demojize:
        texts = [demojize_text(t) for t in texts]
    if normalize:
        texts = [normalize_text(t) for t in texts]
    return texts


def save_probs(run_id: str, ids, proba, classes) -> Path:
    out = pd.DataFrame({"StereoQueerEval_id": list(ids)})
    for i, c in enumerate(classes):
        out[PROB_COLS[c]] = proba[:, i]
    out = out[["StereoQueerEval_id", "p_no", "p_implicit", "p_explicit"]]
    d = RESULTS_DIR / "probs"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{run_id}.csv"
    out.to_csv(path, index=False, encoding="utf-8", float_format="%.6f")
    return path


def build_pipeline(context: str, C: float, class_weight: str | None = "balanced") -> Pipeline:
    def word():
        return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)

    def char():
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)

    blocks = [("comment_word", word(), "comment"), ("comment_char", char(), "comment")]
    if context != "none":
        blocks += [("ctx_word", word(), "ctx"), ("ctx_char", char(), "ctx")]
    clf = LogisticRegression(class_weight=class_weight, C=C, max_iter=3000)
    return Pipeline([("tfidf", ColumnTransformer(blocks)), ("clf", clf)])


def to_frame(df: pd.DataFrame, context: str, demojize: bool = False, normalize: bool = False) -> pd.DataFrame:
    comments, ctx = get_inputs(df, context)
    comments = preprocess(comments, demojize, normalize)
    if ctx is not None:
        ctx = preprocess(ctx, demojize, normalize)
    return pd.DataFrame({"comment": comments, "ctx": ctx if ctx is not None else [""] * len(df)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--context", default="none", choices=CONTEXTS)
    ap.add_argument("--member", required=True, help="tên người chạy, ví dụ khiem")
    ap.add_argument("--exp_id", default="E0")
    ap.add_argument("--train_langs", default=",".join(TRAIN_LANGS))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--data_dir", default=None, help="mặc định data/processed hoặc biến SQE_DATA_DIR")
    ap.add_argument("--class_weight", default="balanced", choices=["balanced", "none"])
    ap.add_argument("--demojize", action="store_true", help="emoji -> chữ (emoji.demojize)")
    ap.add_argument("--normalize", action="store_true", help="chuẩn hoá chữ bị che và ký tự kéo dài")
    ap.add_argument("--dup_implicit", action="store_true", help="nhân đôi câu yes_implicit trong phần train")
    ap.add_argument("--skip_full", action="store_true", help="bỏ bước train toàn bộ -> FA (đỡ tốn RAM)")
    a = ap.parse_args()

    variant = [t for t, on in [("demoji", a.demojize), ("norm", a.normalize),
                               ("cw_none", a.class_weight == "none"), ("dup_impl", a.dup_implicit)] if on]
    model_name = "+".join([MODEL_NAME] + variant)
    cw = None if a.class_weight == "none" else "balanced"
    frame = lambda d: to_frame(d, a.context, a.demojize, a.normalize)  # noqa: E731

    def train_set(d: pd.DataFrame) -> pd.DataFrame:
        if a.dup_implicit:
            d = pd.concat([d, d[d["label_str"] == "yes_implicit"]], ignore_index=True)
        return d

    langs = parse_list(a.train_langs)
    folds = parse_list(a.folds, int)
    all_train = load_train(langs=None, path=a.data_dir)       # fold giữ lại luôn chấm đủ EN/IT/NL
    train_pool = all_train[all_train["lang"].isin(langs)]
    fa = load_fa_dev(a.data_dir)
    X_fa = frame(fa)
    hp = f"word1-2+char2-5_C{a.C}" + "".join(f"+{v}" for v in variant)
    base = {"exp_id": a.exp_id, "member": a.member, "model": model_name, "context": a.context,
            "train_langs": ",".join(langs), "hparams": hp, "seed": 0}
    print(f"E0 | context={a.context} | train_langs={langs} | train={len(train_pool)} | FA={len(fa)}")

    for fold in folds:
        t0 = time.time()
        tr = train_set(train_pool[train_pool["fold"] != fold])
        te = all_train[all_train["fold"] == fold]
        pipe = build_pipeline(a.context, a.C, cw).fit(frame(tr), tr["label_str"])
        X_te = frame(te)
        pred = pipe.predict(X_te)
        pred_fa = pipe.predict(X_fa)
        warn_single_class(pred, f"fold {fold}")
        scores = run_scores(te["label_str"], pred, te["lang"], fa["label_str"], pred_fa)
        rec = {**base, "run_id": make_run_id(a.exp_id, a.member, model_name, a.context, langs, fold, 0),
               "fold": fold, "n_train": len(tr), "n_eval": len(te), **scores, "time_sec": round(time.time() - t0, 1)}
        preds = pd.DataFrame({"StereoQueerEval_id": list(te["StereoQueerEval_id"]) + list(fa["StereoQueerEval_id"]),
                              "pred": list(pred) + list(pred_fa)})
        path = save_run(rec, preds)
        proba = pipe.predict_proba(pd.concat([X_te, X_fa], ignore_index=True))
        save_probs(rec["run_id"], preds["StereoQueerEval_id"], proba, pipe.classes_)
        print(f"  fold {fold}: macro-F1 {scores['macro_f1']:.4f} | EN {scores.get('macro_f1_EN', float('nan')):.4f} "
              f"IT {scores.get('macro_f1_IT', float('nan')):.4f} NL {scores.get('macro_f1_NL', float('nan')):.4f} "
              f"| FA {scores['macro_f1_FA']:.4f} | {rec['time_sec']}s -> {path.name}")

    # Train toàn bộ -> FA dev
    if a.skip_full:
        return
    full_tr = train_set(train_pool)
    pipe = build_pipeline(a.context, a.C, cw).fit(frame(full_tr), full_tr["label_str"])
    pred_fa = pipe.predict(X_fa)
    warn_single_class(pred_fa, "full -> FA")
    scores = run_scores(fa_true=fa["label_str"], fa_pred=pred_fa)
    rec = {**base, "run_id": make_run_id(a.exp_id, a.member, model_name, a.context, langs, "full", 0),
           "fold": "full", "n_train": len(full_tr), "n_eval": 0, **scores}
    save_run(rec, pd.DataFrame({"StereoQueerEval_id": fa["StereoQueerEval_id"], "pred": pred_fa}))
    save_probs(rec["run_id"], fa["StereoQueerEval_id"], pipe.predict_proba(X_fa), pipe.classes_)
    print(f"  full -> FA dev: macro-F1 {scores['macro_f1_FA']:.4f}")
    print("Xem bảng tổng: python src/summarize.py --exp", a.exp_id)


if __name__ == "__main__":
    main()
