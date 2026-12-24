"""Test các tuỳ chọn mới của train_transformer.py: --loss focal/la, --rdrop_alpha, --test_file, chuỗi hparams.
Chỉ dùng tensor/dữ liệu giả, không cần data/processed, không tải model."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
import train_transformer as tt  # noqa: E402
from data import parse_list  # noqa: E402


def _logits(seed=0, n=16, k=3, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, k, generator=g) * scale, torch.randint(0, k, (n,), generator=g)


# ---------------------------------------------------------------- focal
def test_focal_gamma0_equals_ce_value_and_grad():
    z, y = _logits()
    z1, z2 = z.clone().requires_grad_(), z.clone().requires_grad_()
    f, ce = tt.focal_loss(z1, y, 0.0), F.cross_entropy(z2, y)
    assert torch.allclose(f, ce, atol=1e-6)
    f.backward()
    ce.backward()
    assert torch.allclose(z1.grad, z2.grad, atol=1e-6)


def test_focal_matches_formula_and_is_below_ce():
    z, y = _logits(1)
    p_t = torch.softmax(z, -1)[torch.arange(len(y)), y]
    expected = (-(1 - p_t) ** 2.0 * torch.log(p_t)).mean()
    assert torch.allclose(tt.focal_loss(z, y, 2.0), expected, atol=1e-6)
    assert tt.focal_loss(z, y, 2.0) < tt.focal_loss(z, y, 1.0) < F.cross_entropy(z, y)


def test_focal_finite_grad_when_very_confident():
    """gamma < 1 và p_t = 1 (logit chênh rất lớn): gradient không được ra inf/NaN."""
    z = torch.tensor([[60.0, 0.0, 0.0], [0.0, 1.0, 0.0]], requires_grad=True)
    loss = tt.focal_loss(z, torch.tensor([0, 1]), 0.5)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()


def test_focal_accepts_fp16_logits():
    z, y = _logits(2)
    assert torch.allclose(tt.focal_loss(z.half(), y, 1.0), tt.focal_loss(z.half().float(), y, 1.0))


# ---------------------------------------------------------------- logit-adjusted
def test_class_log_prior():
    lp = tt.class_log_prior([0, 0, 0, 0, 0, 0, 0, 1, 1, 2], 3)
    assert torch.allclose(lp, torch.log(torch.tensor([0.7, 0.2, 0.1])))
    assert torch.isfinite(tt.class_log_prior([0, 0, 1], 3)).all()   # lớp 2 vắng: không ra -inf


def test_la_tau0_equals_ce():
    z, y = _logits(3)
    lp = torch.log(torch.tensor([0.7, 0.2, 0.1]))
    assert torch.allclose(tt.la_loss(z, y, lp, 0.0), F.cross_entropy(z, y), atol=1e-6)


def test_la_shifts_logits_by_tau_log_prior():
    prior = torch.tensor([0.7, 0.2, 0.1])
    lp = torch.log(prior)
    z, y = _logits(4)
    assert torch.allclose(tt.la_loss(z, y, lp, 0.5), F.cross_entropy(z + 0.5 * lp, y), atol=1e-6)
    # logit gốc bằng 0: logit chỉnh = log prior -> loss của nhãn k = -log prior_k
    zeros = torch.zeros(3, 3)
    for k in range(3):
        assert math.isclose(tt.la_loss(zeros[:1], torch.tensor([k]), lp, 1.0).item(), -math.log(prior[k].item()),
                            rel_tol=1e-5)
    # cùng logit: nhãn hiếm bị phạt nặng hơn ce, nhãn phổ biến nhẹ hơn ce (đòi lề lớn hơn cho lớp hiếm)
    rare, freq = torch.full((len(z),), 2), torch.zeros(len(z), dtype=torch.long)
    assert tt.la_loss(z, rare, lp, 1.0) > F.cross_entropy(z, rare)
    assert tt.la_loss(z, freq, lp, 1.0) < F.cross_entropy(z, freq)


# ---------------------------------------------------------------- R-Drop
def test_rdrop_kl_zero_for_identical_and_symmetric():
    z, _ = _logits(5)
    assert tt.rdrop_kl(z, z.clone()).abs().item() < 1e-7
    z2, _ = _logits(6)
    assert tt.rdrop_kl(z, z2) > 0
    assert torch.allclose(tt.rdrop_kl(z, z2), tt.rdrop_kl(z2, z))


class _TinyModel(torch.nn.Module):
    """Giả model HF: nhận input_ids, attention_mask; trả object có .logits."""

    def __init__(self, p_drop):
        super().__init__()
        torch.manual_seed(0)
        self.emb, self.drop, self.out = torch.nn.Embedding(20, 8), torch.nn.Dropout(p_drop), torch.nn.Linear(8, 3)

    def forward(self, input_ids, attention_mask):
        h = (self.emb(input_ids) * attention_mask[..., None]).sum(1)
        return SimpleNamespace(logits=self.out(self.drop(h)))


def _args(**kw):
    return tt.parse_args([x for k, v in kw.items() for x in (f"--{k}", str(v))])


def _batch():
    g = torch.Generator().manual_seed(7)
    return {"input_ids": torch.randint(0, 20, (6, 5), generator=g), "attention_mask": torch.ones(6, 5, dtype=torch.long),
            "labels": torch.tensor([0, 1, 2, 0, 0, 1])}


def test_batch_loss_rdrop_without_dropout_equals_ce():
    """Không dropout: 2 lượt forward giống hệt -> KL = 0, loss R-Drop = ce. batch gốc không bị sửa."""
    m, b = _TinyModel(0.0), _batch()
    ce = F.cross_entropy(m(b["input_ids"], b["attention_mask"]).logits, b["labels"])
    assert torch.allclose(tt.batch_loss(m, b, _args(rdrop_alpha=1.0)), ce, atol=1e-6)
    assert "labels" in b


def test_batch_loss_rdrop_with_dropout_trains():
    """Có dropout: loss R-Drop hữu hạn, backward được, gradient accumulation cộng dồn bình thường."""
    m, a = _TinyModel(0.3).train(), _args(rdrop_alpha=1.0, loss="focal")
    for _ in range(2):                                   # 2 micro-batch như --grad_accum 2
        loss = tt.batch_loss(m, _batch(), a)
        assert torch.isfinite(loss)
        (loss / 2).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_batch_loss_la_uses_prior():
    m, b = _TinyModel(0.0), _batch()
    lp = torch.log(torch.tensor([0.7, 0.2, 0.1]))
    z = m(b["input_ids"], b["attention_mask"]).logits
    assert torch.allclose(tt.batch_loss(m, b, _args(loss="la", la_tau=0.5), lp),
                          F.cross_entropy(z + 0.5 * lp, b["labels"]), atol=1e-6)


# ---------------------------------------------------------------- hparams + tham số
def _legacy_hparams(a):
    """Công thức hparams trước khi có tuỳ chọn mới (copy từ bản cũ của main())."""
    h = f"len{a.max_len}_lr{a.lr:g}_ep{a.epochs}_bs{a.batch}x{a.grad_accum}_wu{a.warmup:g}" + ("_fp16" if a.fp16 else "")
    aug_types = parse_list(a.augment) if a.augment else []
    return h + ("_aug-" + "+".join(aug_types) if aug_types else "")


def test_hparams_default_unchanged():
    a = tt.parse_args([])
    assert tt.make_hparams(a) == "len256_lr1e-05_ep4_bs8x2_wu0.1"
    assert (a.loss, a.focal_gamma, a.la_tau, a.rdrop_alpha, a.test_file) == ("ce", 1.0, 1.0, 0.0, None)


@pytest.mark.parametrize("argv", [
    ["--fp16"], ["--fp16", "--epochs", "8"], ["--fp16", "--epochs", "8", "--augment", "cf"],
    ["--augment", "bt1,bt2,eda", "--max_len", "128", "--lr", "2e-5", "--warmup", "0.06"],
    ["--batch", "4", "--grad_accum", "4", "--test_file", "x.csv"],     # --test_file không đổi hparams
])
def test_hparams_legacy_configs_unchanged(argv):
    a = tt.parse_args(argv)
    assert tt.make_hparams(a) == _legacy_hparams(a)


@pytest.mark.parametrize("argv,suffix", [
    (["--loss", "focal"], "_loss-focal-g1.0"),
    (["--loss", "focal", "--focal_gamma", "2"], "_loss-focal-g2.0"),
    (["--loss", "la"], "_loss-la-t1.0"),
    (["--loss", "la", "--la_tau", "0.5"], "_loss-la-t0.5"),
    (["--rdrop_alpha", "1"], "_rdrop-1.0"),
    (["--rdrop_alpha", "0"], ""),
    (["--fp16", "--augment", "bt1", "--loss", "focal", "--rdrop_alpha", "0.5"], "_fp16_aug-bt1_loss-focal-g1.0_rdrop-0.5"),
])
def test_hparams_suffix_only_when_non_default(argv, suffix):
    h = tt.make_hparams(tt.parse_args(argv))
    assert h.startswith("len256_lr1e-05_ep4_bs8x2_wu0.1") and h == "len256_lr1e-05_ep4_bs8x2_wu0.1" + suffix


@pytest.mark.parametrize("argv", [
    ["--focal_gamma", "2"], ["--la_tau", "0.5"], ["--loss", "la", "--focal_gamma", "2"],
    ["--rdrop_alpha", "-1"], ["--loss", "focal", "--focal_gamma", "-1"], ["--loss", "dice"],
])
def test_ignored_or_invalid_options_rejected(argv):
    with pytest.raises(SystemExit):
        tt.parse_args(argv)


# ---------------------------------------------------------------- --test_file
def test_load_test_file_without_labels(tmp_path):
    p = tmp_path / "test.csv"
    pd.DataFrame({"StereoQueerEval_id": ["t1", "t2", "t3"], "yt_comment": ["a", "NA", ""],
                  "ctx_title": ["x", "y", "z"]}).to_csv(p, index=False)
    df = tt.load_test_file(p, "none")
    assert df["yt_comment"].tolist() == ["a", "NA", ""]          # "NA" và chuỗi rỗng giữ nguyên là chữ
    assert tt.load_test_file(p, "ctx_title")["ctx_title"].tolist() == ["x", "y", "z"]
    with pytest.raises(ValueError, match="ctx_title_desc"):
        tt.load_test_file(p, "ctx_title_desc")


def test_load_test_file_rejects_duplicate_ids(tmp_path):
    p = tmp_path / "dup.csv"
    pd.DataFrame({"StereoQueerEval_id": ["t1", "t1"], "yt_comment": ["a", "b"]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        tt.load_test_file(p, "none")


def test_save_test_probs_location(tmp_path, monkeypatch):
    monkeypatch.setattr(tt, "RESULTS_DIR", tmp_path)
    df = pd.DataFrame({"StereoQueerEval_id": ["t1"], "p_no": [0.5], "p_implicit": [0.3], "p_explicit": [0.2]})
    assert tt.save_test_probs("R1", df, smoke=False) == tmp_path / "test_probs" / "R1.csv"
    assert tt.save_test_probs("R1", df, smoke=True) == tmp_path / "smoke" / "test_probs" / "R1.csv"
    assert pd.read_csv(tmp_path / "test_probs" / "R1.csv").columns.tolist() == df.columns.tolist()
