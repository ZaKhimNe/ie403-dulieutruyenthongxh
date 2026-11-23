"""Đọc dữ liệu đã xử lý cho Subtask B.

- data/processed/train.csv, fa_dev.csv, label_maps.json: tạo bằng notebooks/02_chuan_bi_du_lieu.ipynb (KHÔNG có trên GitHub).
- data/folds.csv: fold chuẩn của nhóm (có trên GitHub). Fold luôn lấy từ file này, có assert khớp với train.csv.
- Đổi chỗ để dữ liệu: biến môi trường SQE_DATA_DIR hoặc tham số data_dir.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDS_FILE = ROOT / "data" / "folds.csv"
ID_COL = "StereoQueerEval_id"
CONTEXTS = ("none", "ctx_title", "ctx_title_desc")
TRAIN_LANGS = ("EN", "IT", "NL")
_STR_COLS = [ID_COL, "lang", "split", "video_id", "yt_comment", "ctx_title", "ctx_title_desc",
             "stereotype", "hate_speech", "target"]


def data_dir(path: str | Path | None = None) -> Path:
    return Path(path or os.environ.get("SQE_DATA_DIR") or ROOT / "data" / "processed")


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Không thấy {path}. Làm theo data/README.md: giải nén dữ liệu vào data/raw/ "
                                f"rồi chạy notebooks/02_chuan_bi_du_lieu.ipynb.")
    # keep_default_na=False: comment như "NA", "null" phải giữ nguyên là chữ
    return pd.read_csv(path, dtype={c: str for c in _STR_COLS}, keep_default_na=False)


def label_maps(path=None) -> dict:
    return json.loads((data_dir(path) / "label_maps.json").read_text(encoding="utf-8"))


def id2label(path=None) -> dict[int, str]:
    """label_B số -> chuỗi BTC. Hiện tại: 0=no, 1=yes_implicit, 2=yes_explicit."""
    return {int(v): k for k, v in label_maps(path)["label_B"].items()}


def load_folds() -> pd.DataFrame:
    return pd.read_csv(FOLDS_FILE, dtype={ID_COL: str, "video_id": str})


def load_train(langs=TRAIN_LANGS, path=None) -> pd.DataFrame:
    """train.csv với fold lấy từ data/folds.csv; lọc theo langs (None = lấy hết)."""
    df = _read_csv(data_dir(path) / "train.csv")
    folds = load_folds()
    assert set(folds.columns) == {ID_COL, "video_id", "fold"}, "data/folds.csv chỉ được có 3 cột"
    assert len(df) == len(folds) and set(df[ID_COL]) == set(folds[ID_COL]), \
        "train.csv và data/folds.csv khác tập ID: chạy lại notebook 02 hoặc git pull folds.csv mới nhất"
    f = folds.set_index(ID_COL).loc[df[ID_COL]]
    assert (f["video_id"].to_numpy() == df["video_id"].to_numpy()).all(), "video_id không khớp data/folds.csv"
    assert (f["fold"].to_numpy() == df["fold"].to_numpy()).all(), "fold trong train.csv không khớp data/folds.csv"
    df["fold"] = f["fold"].to_numpy()          # nguồn chuẩn là folds.csv
    df["label_str"] = df["label_B"].map(id2label(path))
    assert (df["label_str"] == df["hate_speech"]).all(), "label_B và hate_speech lệch nhau"
    if langs is not None:
        bad = set(langs) - set(TRAIN_LANGS)
        assert not bad, f"ngôn ngữ train không hợp lệ: {bad} (chỉ có {TRAIN_LANGS})"
        df = df[df["lang"].isin(langs)].reset_index(drop=True)
    return df


def load_fa_dev(path=None) -> pd.DataFrame:
    df = _read_csv(data_dir(path) / "fa_dev.csv")
    df["label_str"] = df["label_B"].map(id2label(path))
    return df


def get_inputs(df: pd.DataFrame, context: str = "none") -> tuple[list[str], list[str] | None]:
    """Trả (comment, ngữ cảnh). context = none -> ngữ cảnh là None."""
    if context not in CONTEXTS:
        raise ValueError(f"context phải là một trong {CONTEXTS}, nhận '{context}'")
    comments = df["yt_comment"].tolist()
    return comments, (None if context == "none" else df[context].tolist())


def parse_list(s: str, cast=str) -> list:
    """'0,1,2' -> [0, 1, 2]"""
    return [cast(x.strip()) for x in str(s).split(",") if x.strip()]


def token_length_table(df: pd.DataFrame, tokenizer, contexts=CONTEXTS, limits=(128, 256, 512)) -> pd.DataFrame:
    """Độ dài token (có token đặc biệt) của 3 kiểu input, theo ngôn ngữ."""
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()        # tắt cảnh báo "sequence longer than max length"
    rows = []
    for ctx in contexts:
        a, b = get_inputs(df, ctx)
        lens = pd.Series([len(x) for x in tokenizer(a, b)["input_ids"]], index=df.index)
        for lang, g in lens.groupby(df["lang"]):
            r = {"input": ctx, "lang": lang, "p50": g.median(), "p95": g.quantile(.95), "p99": g.quantile(.99),
                 "max": g.max()}
            r.update({f">{m} (%)": round((g > m).mean() * 100, 1) for m in limits})
            rows.append(r)
    return pd.DataFrame(rows).set_index(["input", "lang"])
