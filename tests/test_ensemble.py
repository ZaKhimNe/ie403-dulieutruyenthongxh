"""Test src/ensemble.py: trung bình seed, geo/mean, stacking lồng không rò fold, FA bỏ TF-IDF, predict ra file nộp.
Chỉ dùng dữ liệu giả trong tmp_path, không cần data/processed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ensemble as E  # noqa: E402
from metrics import HATE_CLASSES  # noqa: E402

ID = E.ID_COL
PAT = "{exp}__*__f{k}__s*.csv"


def _write(d: Path, exp, member, model, k, seed, ids, P, lang=None):
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(np.asarray(P, float), columns=E.PROB_COLS)
    df.insert(0, ID, list(ids))
    if lang is not None:
        df["lang"] = list(lang)
    df.to_csv(d / f"{exp}__{member}__{model}__none__EN-IT-NL__f{k}__s{seed}.csv", index=False)


def _gold(n=36, n_fa=12):
    """5 fold x n dòng (đủ 3 ngôn ngữ x 3 nhãn mỗi fold) + n_fa dòng FA."""
    rows = []
    for k in range(5):
        for i in range(n):
            lang = E.TRAIN_LANGS[i % 3]
            rows.append((f"training_{lang}_{k}{i:03d}", lang, k, E.LABELS[(i // 3) % 3]))
    rows += [(f"development_FA_{i:04d}", "FA", -1, E.LABELS[i % 3]) for i in range(n_fa)]
    return pd.DataFrame(rows, columns=[ID, "lang", "fold", "label"])


def _noisy(labels, rng, strength=1.5):
    """Xác suất giả có tín hiệu: softmax(one-hot nhãn thật * strength + nhiễu)."""
    z = rng.normal(size=(len(labels), 3))
    z[np.arange(len(labels)), [E.LABELS.index(l) for l in labels]] += strength
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def _oof_files(d: Path, gold, exp, model, seeds=(42, 43), seed0=0):
    """File OOF giống results/probs: mỗi fold = dòng giữ lại của fold đó + mọi dòng FA."""
    rng = np.random.default_rng(seed0)
    fa = gold[gold["lang"] == "FA"]
    for k in range(5):
        rows = pd.concat([gold[(gold["fold"] == k) & (gold["lang"] != "FA")], fa])
        for s in seeds:
            _write(d, exp, "x", model, k, s, rows[ID], _noisy(rows["label"], rng))


def _members(d, names, folds=range(5)):
    return [E.load_member(n, str(d / PAT), folds) for n in names]


# ------------------------------------------------------------ trung bình seed, tìm file

def test_seed_mean_aligns_by_id(tmp_path):
    ids = ["training_EN_1", "training_EN_2", "development_FA_0001"]
    rng = np.random.default_rng(1)
    Ps = [rng.dirichlet(np.ones(3), size=3) for _ in range(3)]
    for s, P in zip((42, 43, 44), Ps):
        order = [2, 0, 1] if s == 43 else [0, 1, 2]          # seed 43 ghi lệch thứ tự dòng
        _write(tmp_path, "E7", "khiem", "m", 0, s, [ids[i] for i in order], P[order])
    m = E.load_member("E7", str(tmp_path / PAT), [0])
    assert m.n_files == {0: 3} and not m.tfidf
    np.testing.assert_allclose(m.probs[0].loc[ids, E.PROB_COLS].to_numpy(), np.mean(Ps, axis=0))


def test_seed_mean_rejects_different_ids(tmp_path):
    P = np.full((2, 3), 1 / 3)
    _write(tmp_path, "E7", "khiem", "m", 0, 42, ["a", "b"], P)
    _write(tmp_path, "E7", "khiem", "m", 0, 43, ["a", "c"], P)
    with pytest.raises(ValueError, match="tập ID"):
        E.load_member("E7", str(tmp_path / PAT), [0])


def test_member_joins_people_skips_full_and_rejects_ambiguous(tmp_path):
    P = np.full((2, 3), 1 / 3)
    _write(tmp_path, "E1x8", "tho", "xlmr", 0, 42, ["a", "b"], P)
    _write(tmp_path, "E1x8", "khiem", "xlmr", 1, 42, ["c", "d"], P)
    _write(tmp_path, "E1x8", "khiem", "xlmr", "full", 0, ["e", "f"], P)
    _write(tmp_path, "E10", "khiem", "xlmr", 0, 42, ["a", "b"], P)   # E1 không được khớp E10
    m = E.load_member("E1x8", str(tmp_path / PAT), range(5))
    assert m.n_files == {0: 1, 1: 1}
    _write(tmp_path, "E0", "vy", "tfidf_lr", 0, 0, ["a", "b"], P)
    _write(tmp_path, "E0", "vy", "tfidf_lr+demoji", 0, 0, ["a", "b"], P)
    with pytest.raises(ValueError, match="nhiều cấu hình"):
        E.load_member("E0", str(tmp_path / PAT), range(5))
    assert E.load_member("E0__vy__tfidf_lr__none", str(tmp_path / PAT), range(5)).tfidf


# ------------------------------------------------------------ geo vs mean

def test_geo_vs_mean():
    A = np.array([[0.98, 0.01, 0.01]])
    B = np.array([[0.001, 0.60, 0.399]])
    mean, geo = E.combine([A, B], "mean"), E.combine([A, B], "geo")
    np.testing.assert_allclose(mean, (A + B) / 2)
    g = np.sqrt(A * B)
    np.testing.assert_allclose(geo, g / g.sum())
    assert mean.argmax() == 0 and geo.argmax() == 1                  # 1 thành phần gần 0 -> geo phủ quyết
    np.testing.assert_allclose(E.combine([A], "geo"), A)


# ------------------------------------------------------------ stacking lồng

def test_nested_stack_never_sees_held_out_fold_or_fa(tmp_path):
    gold = _gold()
    _oof_files(tmp_path, gold, "E7", "e5", seed0=1)
    _oof_files(tmp_path, gold, "E1x8", "xlmr", seed0=2)
    ms = _members(tmp_path, ["E7", "E1x8"])
    base = E.oof_combined(ms, "stack", gold)

    g2 = gold.copy()                                                 # đổi nhãn fold 0
    sel = (g2["fold"] == 0) & (g2["lang"] != "FA")
    g2.loc[sel, "label"] = g2.loc[sel, "label"].map({"no": "yes_implicit", "yes_implicit": "yes_explicit",
                                                      "yes_explicit": "no"})
    alt = E.oof_combined(ms, "stack", g2)
    f0, f1 = base["fold"] == 0, base["fold"] == 1
    np.testing.assert_allclose(alt.loc[f0, E.PROB_COLS], base.loc[f0, E.PROB_COLS])   # fold 0 không đổi
    assert not np.allclose(alt.loc[f1, E.PROB_COLS], base.loc[f1, E.PROB_COLS])       # fold 1 học từ fold 0

    g3 = gold.copy()                                                 # đổi nhãn FA: không gì thay đổi
    g3.loc[g3["lang"] == "FA", "label"] = "no"
    np.testing.assert_allclose(E.oof_combined(ms, "stack", g3)[E.PROB_COLS], base[E.PROB_COLS])


def test_eval_table_paired_delta(tmp_path):
    gold = _gold()
    _oof_files(tmp_path, gold, "E7", "e5", seed0=1)
    _oof_files(tmp_path, gold, "E1x8", "xlmr", seed0=2)
    ms = _members(tmp_path, ["E7", "E1x8"])
    t = E.eval_table(E.oof_combined(ms, "geo", gold), E.oof_combined(ms[:1], "mean", gold))
    assert list(t.index) == [0, 1, 2, 3, 4, "mean", "std"]
    np.testing.assert_allclose(t.loc[[0, 1, 2, 3, 4], "delta"], t.loc[[0, 1, 2, 3, 4], "macro"] - t.loc[[0, 1, 2, 3, 4], "ref"])
    assert t[["macro", "EN", "IT", "NL", "FA"]].notna().all().all()


# ------------------------------------------------------------ FA bỏ TF-IDF

@pytest.mark.parametrize("method", E.METHODS)
def test_fa_excludes_tfidf_in_eval(tmp_path, method):
    gold = _gold()
    _oof_files(tmp_path, gold, "E7", "e5", seed0=1)
    _oof_files(tmp_path, gold, "E0", "tfidf_lr", seeds=(0,), seed0=3)
    for f in tmp_path.glob("E0__*.csv"):                             # TF-IDF đoán FA cực đoan sang 1 lớp
        d = pd.read_csv(f, dtype={ID: str})
        d.loc[d[ID].str.contains("_FA_"), E.PROB_COLS] = [1e-6, 1e-6, 1 - 2e-6]
        d.to_csv(f, index=False)
    t, x = _members(tmp_path, ["E7", "E0"])
    assert x.tfidf and not t.tfidf
    both, alone = E.oof_combined([t, x], method, gold), E.oof_combined([t], method, gold)
    fa = both["lang"] == "FA"
    np.testing.assert_allclose(both.loc[fa, E.PROB_COLS], alone.loc[fa, E.PROB_COLS])
    assert not np.allclose(both.loc[~fa, E.PROB_COLS], alone.loc[~fa, E.PROB_COLS])   # dòng EN/IT/NL có dùng TF-IDF


def _test_files(d: Path, ids, members, seeds=(42, 43), lang=None):
    rng = np.random.default_rng(7)
    for exp, model in members:
        for k in range(5):
            for s in seeds:
                _write(d, exp, "x", model, k, s, ids, rng.dirichlet(np.ones(3), size=len(ids)), lang)


@pytest.mark.parametrize("method", E.METHODS)
def test_predict_fa_excludes_tfidf(tmp_path, method):
    gold = _gold()
    _oof_files(tmp_path / "oof", gold, "E7", "e5", seed0=1)
    _oof_files(tmp_path / "oof", gold, "E0", "tfidf_lr", seeds=(0,), seed0=3)
    ids = [f"test_EN_{i}" for i in range(20)] + [f"test_FA_{i}" for i in range(20)]
    _test_files(tmp_path / "test", ids, [("E7", "e5"), ("E0", "tfidf_lr")])
    for f in (tmp_path / "test").glob("E0__*.csv"):                  # TF-IDF đẩy mọi dòng về yes_explicit
        d = pd.read_csv(f, dtype={ID: str})
        d[E.PROB_COLS] = [1e-6, 1e-6, 1 - 2e-6]
        d.to_csv(f, index=False)
    oof = _members(tmp_path / "oof", ["E7", "E0"])
    both = E.predict(_members(tmp_path / "test", ["E7", "E0"]), method, oof, gold)
    alone = E.predict(_members(tmp_path / "test", ["E7"]), method, oof[:1], gold)
    fa = both["lang"] == "FA"
    assert fa.sum() == 20
    assert (both.loc[fa, E.LABEL_COL] == alone.loc[fa, E.LABEL_COL]).all()
    if method != "stack":                                            # stacker có thể học bỏ qua TF-IDF
        assert (both.loc[~fa, E.LABEL_COL] == "yes_explicit").all()


def test_predict_needs_lang_when_tfidf(tmp_path):
    ids = ["x1", "x2"]
    _test_files(tmp_path, ids, [("E7", "e5"), ("E0", "tfidf_lr")])
    with pytest.raises(ValueError, match="không rõ ngôn ngữ"):
        E.predict(_members(tmp_path, ["E7", "E0"]), "geo")
    _test_files(tmp_path / "lang", ids, [("E7", "e5"), ("E0", "tfidf_lr")], lang=["EN", "fa"])
    sub = E.predict(_members(tmp_path / "lang", ["E7", "E0"]), "geo")
    assert sub["lang"].tolist() == ["EN", "FA"]                      # có cột lang thì dùng cột lang


@pytest.mark.parametrize("sid,lang", [("development_FA_0001", "FA"), ("training_EN_0001", "EN"),
                                      ("test_it_12", "IT"), ("NL_7", "NL"), ("something_ENX_1", "?")])
def test_infer_lang(sid, lang):
    assert E.infer_lang(sid) == lang


# ------------------------------------------------------------ predict -> file nộp

def test_predict_cli_one_row_per_test_id(tmp_path):
    ids = [f"test_{l}_{i:04d}" for l in ("EN", "IT", "NL", "FA") for i in range(15)]
    _test_files(tmp_path / "test", ids, [("E7", "e5"), ("E1x8", "xlmr")], seeds=(42, 43, 44))
    out = tmp_path / "sub" / "submission.csv"
    E.main(["predict", "--members", "E7,E1x8", "--method", "geo",
            "--test_glob", str(tmp_path / "test" / PAT), "--out", str(out)])
    sub = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(sub.columns) == [ID, "hate_speech"]
    assert sub[ID].tolist() == ids                                   # 1 dòng / ID, giữ thứ tự file test
    assert set(sub["hate_speech"]) <= set(HATE_CLASSES)


def test_predict_stack_bags_folds(tmp_path):
    gold = _gold()
    _oof_files(tmp_path / "oof", gold, "E7", "e5", seed0=1)
    _oof_files(tmp_path / "oof", gold, "E1x8", "xlmr", seed0=2)
    ids = [f"test_EN_{i}" for i in range(30)]
    _test_files(tmp_path / "test", ids, [("E7", "e5"), ("E1x8", "xlmr")])
    test = _members(tmp_path / "test", ["E7", "E1x8"])
    sub = E.predict(test, "stack", _members(tmp_path / "oof", ["E7", "E1x8"]), gold)
    assert len(sub) == len(ids) and sub[ID].is_unique and set(sub[E.LABEL_COL]) <= set(HATE_CLASSES)
    with pytest.raises(ValueError, match="OOF"):
        E.predict(test, "stack")
    E.write_submission(sub, tmp_path / "s.tsv")
    assert (tmp_path / "s.tsv").read_text(encoding="utf-8").splitlines()[0] == f"{ID}\thate_speech"


def test_predict_rejects_mismatched_test_ids(tmp_path):
    _test_files(tmp_path, ["test_EN_1", "test_EN_2"], [("E7", "e5")])
    _test_files(tmp_path, ["test_EN_1", "test_EN_3"], [("E1x8", "xlmr")])
    with pytest.raises(ValueError, match="tập ID test"):
        E.predict(_members(tmp_path, ["E7", "E1x8"]), "geo")
