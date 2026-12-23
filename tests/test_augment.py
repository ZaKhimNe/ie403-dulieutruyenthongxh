"""Test phần tăng cường dữ liệu: chọn bản tăng cường theo fold (không rò) và đổi từ danh tính.
Chỉ dùng dữ liệu giả, không cần data/processed."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("torch")
from augment import back_translate, cached, identity_swap  # noqa: E402
from train_transformer import pick_augment  # noqa: E402


def _toy():
    """2 fold; fold 0: 6 no, 2 imp, 3 exp; fold 1 giống vậy. Mỗi câu thiểu số có bt1, bt2, eda; mọi câu có cf."""
    rows = []
    for fold in (0, 1):
        for lab, n in (("no", 6), ("yes_implicit", 2), ("yes_explicit", 3)):
            for i in range(n):
                rows.append({"StereoQueerEval_id": f"f{fold}_{lab}_{i}", "fold": fold, "label_str": lab})
    tr = pd.DataFrame(rows)
    aug = []
    for r in tr.itertuples():
        if r.label_str != "no":
            aug += [(r.StereoQueerEval_id, t) for t in ("bt1", "bt2", "eda")]
        aug.append((r.StereoQueerEval_id, "cf"))
    aug = pd.DataFrame(aug, columns=["StereoQueerEval_id", "aug_type"])
    aug = aug.merge(tr, on="StereoQueerEval_id").reset_index(drop=True)
    return tr, aug


@pytest.mark.parametrize("types", [["bt1"], ["bt1", "bt2", "eda"]])
def test_balance_no_leak(types):
    tr, aug = _toy()
    a = aug[aug["aug_type"].isin(types)].reset_index(drop=True)
    part = tr[tr["fold"] != 0]
    sel = a.iloc[pick_augment(a, part, types, seed=42)]
    assert (sel["fold"] != 0).all(), "bản tăng cường lấy từ fold đang chấm"
    assert sel["StereoQueerEval_id"].is_unique, "một câu nguồn bị thêm hơn 1 bản"
    after = pd.concat([part["label_str"], sel["label_str"]]).value_counts()
    # no: 6; imp: 2 nguồn -> tối đa +2 = 4; exp: 3 nguồn -> +3 = 6
    assert after.to_dict() == {"no": 6, "yes_explicit": 6, "yes_implicit": 4}
    assert set(sel["aug_type"]) <= set(types)


def test_deterministic_per_seed():
    tr, aug = _toy()
    a = aug[aug["aug_type"].isin(["bt1", "bt2", "eda"])].reset_index(drop=True)
    part = tr[tr["fold"] != 1]
    t = ["bt1", "bt2", "eda"]
    assert pick_augment(a, part, t, 42) == pick_augment(a, part, t, 42)


def test_cf_adds_all_train_rows_only():
    tr, aug = _toy()
    a = aug[aug["aug_type"] == "cf"].reset_index(drop=True)
    part = tr[tr["fold"] != 0]
    sel = a.iloc[pick_augment(a, part, ["cf"], seed=0)]
    assert len(sel) == len(part) and (sel["fold"] == 1).all()


@pytest.mark.parametrize("text,lang,expected", [
    ("Gay people and homophobic trolls", "EN", "Trans people and transphobic trolls"),
    ("TRANS rights", "EN", "GAY rights"),
    ("Le persone gay e omofobe", "IT", "Le persone trans e transfobe"),
    ("Homo's zijn lesbisch", "NL", "Lesbiennes zijn biseksueel"),
    ("gayness is not a listed word", "EN", ""),   # chỉ đổi nguyên từ
    ("nothing to swap", "EN", ""),
])
def test_identity_swap(text, lang, expected):
    assert identity_swap(text, lang) == expected


def test_back_translate_keeps_every_sentence_and_emoji():
    """Model giả: 'dịch' = viết hoa. Kiểm tra tách câu, ghép lại, giữ đoạn chỉ có emoji, gắn lại emoji bị mất."""
    import augment

    calls = []

    def fake_translate(texts, src, tgt, *a, **k):
        calls.append(list(texts))
        return [t.upper().replace("😂", "") for t in texts]  # mô phỏng model làm rơi emoji

    orig = augment.translate
    augment.translate = fake_translate
    try:
        out = back_translate(["one. two! three 😂", "😂😂", "a\nb"], "EN", "DE", None, None, "cpu", 8, 64)
    finally:
        augment.translate = orig
    assert out[0].startswith("ONE. TWO! THREE") and out[0].endswith("😂")
    assert out[1] == "😂😂"                       # đoạn không có chữ: giữ nguyên, không gửi đi dịch
    assert out[2] == "A B"
    assert calls[0] == ["one.", "two!", "three 😂", "a", "b"]


def test_cached_reuses_only_matching_pass(tmp_path):
    """Lượt dịch đã lưu được dùng lại khi đúng ID + câu nguồn (kể cả xuống dòng, emoji, chuỗi rỗng); khác thì dịch lại."""
    p = tmp_path / "EN_DE.csv"
    ids, src = ["a", "b", "c"], ["x 😂\ny", "z, \"q\"", ""]
    n = []

    def run(tag, k=3):
        n.append(tag)
        return [f"{tag}{i}" for i in range(k)]

    assert cached(p, ids, src, lambda: run("v1")) == ["v10", "v11", "v12"]
    assert cached(p, ids, src, lambda: run("v2")) == ["v10", "v11", "v12"]          # lấy từ cache
    assert cached(p, ids, ["x", "z", ""], lambda: run("v3")) == ["v30", "v31", "v32"]  # câu nguồn đổi
    assert cached(p, ids[:2], ["x", "z"], lambda: run("v4", 2)) == ["v40", "v41"]       # danh sách ID đổi
    assert n == ["v1", "v3", "v4"]
