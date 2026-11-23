"""E0: TF-IDF (word 1–2 + char 2–5) + LogisticRegression(class_weight="balanced").

- 5-fold CV theo data/folds.csv: mỗi fold ghi 1 json (chấm fold giữ lại + FA dev).
- Sau đó train trên toàn bộ train -> dự đoán FA dev, ghi 1 json với fold = "full".
- Có ngữ cảnh: comment và ngữ cảnh có bộ TF-IDF riêng (từ trong tiêu đề không trộn với từ trong comment).

Ví dụ: python src/baseline_tfidf.py --context none --member khiem
"""
from __future__ import annotations

import argparse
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
from summarize import make_run_id, save_run  # noqa: E402

MODEL_NAME = "tfidf_lr"


def build_pipeline(context: str, C: float) -> Pipeline:
    def word():
        return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)

    def char():
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)

    blocks = [("comment_word", word(), "comment"), ("comment_char", char(), "comment")]
    if context != "none":
        blocks += [("ctx_word", word(), "ctx"), ("ctx_char", char(), "ctx")]
    clf = LogisticRegression(class_weight="balanced", C=C, max_iter=3000)
    return Pipeline([("tfidf", ColumnTransformer(blocks)), ("clf", clf)])


def to_frame(df: pd.DataFrame, context: str) -> pd.DataFrame:
    comments, ctx = get_inputs(df, context)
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
    a = ap.parse_args()

    langs = parse_list(a.train_langs)
    folds = parse_list(a.folds, int)
    all_train = load_train(langs=None, path=a.data_dir)       # fold giữ lại luôn chấm đủ EN/IT/NL
    train_pool = all_train[all_train["lang"].isin(langs)]
    fa = load_fa_dev(a.data_dir)
    X_fa = to_frame(fa, a.context)
    base = {"exp_id": a.exp_id, "member": a.member, "model": MODEL_NAME, "context": a.context,
            "train_langs": ",".join(langs), "hparams": f"word1-2+char2-5_C{a.C}", "seed": 0}
    print(f"E0 | context={a.context} | train_langs={langs} | train={len(train_pool)} | FA={len(fa)}")

    for fold in folds:
        t0 = time.time()
        tr = train_pool[train_pool["fold"] != fold]
        te = all_train[all_train["fold"] == fold]
        pipe = build_pipeline(a.context, a.C).fit(to_frame(tr, a.context), tr["label_str"])
        pred = pipe.predict(to_frame(te, a.context))
        pred_fa = pipe.predict(X_fa)
        warn_single_class(pred, f"fold {fold}")
        scores = run_scores(te["label_str"], pred, te["lang"], fa["label_str"], pred_fa)
        rec = {**base, "run_id": make_run_id(a.exp_id, a.member, MODEL_NAME, a.context, langs, fold, 0),
               "fold": fold, "n_train": len(tr), "n_eval": len(te), **scores, "time_sec": round(time.time() - t0, 1)}
        preds = pd.DataFrame({"StereoQueerEval_id": list(te["StereoQueerEval_id"]) + list(fa["StereoQueerEval_id"]),
                              "pred": list(pred) + list(pred_fa)})
        path = save_run(rec, preds)
        print(f"  fold {fold}: macro-F1 {scores['macro_f1']:.4f} | EN {scores.get('macro_f1_EN', float('nan')):.4f} "
              f"IT {scores.get('macro_f1_IT', float('nan')):.4f} NL {scores.get('macro_f1_NL', float('nan')):.4f} "
              f"| FA {scores['macro_f1_FA']:.4f} | {rec['time_sec']}s -> {path.name}")

    # Train toàn bộ -> FA dev
    pipe = build_pipeline(a.context, a.C).fit(to_frame(train_pool, a.context), train_pool["label_str"])
    pred_fa = pipe.predict(X_fa)
    warn_single_class(pred_fa, "full -> FA")
    scores = run_scores(fa_true=fa["label_str"], fa_pred=pred_fa)
    rec = {**base, "run_id": make_run_id(a.exp_id, a.member, MODEL_NAME, a.context, langs, "full", 0),
           "fold": "full", "n_train": len(train_pool), "n_eval": 0, **scores}
    save_run(rec, pd.DataFrame({"StereoQueerEval_id": fa["StereoQueerEval_id"], "pred": pred_fa}))
    print(f"  full -> FA dev: macro-F1 {scores['macro_f1_FA']:.4f}")
    print("Xem bảng tổng: python src/summarize.py --exp", a.exp_id)


if __name__ == "__main__":
    main()
