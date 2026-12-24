"""E1–E4: fine-tune encoder (HF Transformers) phân loại 3 lớp Subtask B.

- Mỗi (fold, seed): train trên các fold còn lại (chỉ ngôn ngữ trong --train_langs),
  chấm fold giữ lại (đủ EN/IT/NL, để mọi thí nghiệm chấm trên cùng một tập) + chấm FA dev.
- Số epoch CỐ ĐỊNH, chấm 1 lần ở cuối. KHÔNG chọn epoch/checkpoint theo fold đang chấm.
- Input: cặp (comment, ngữ cảnh), truncation="only_second" -> chỉ cắt ngữ cảnh, giữ nguyên comment.
- Ghi results/runs/<run_id>.json + results/preds/<run_id>.csv + results/probs/<run_id>.csv (xác suất, cho ensemble). --limit N: chạy thử, ghi vào results/smoke/.
- Không lưu checkpoint (tiết kiệm Drive). mdeberta-v3: nếu --fp16 ra loss NaN thì chạy lại KHÔNG có --fp16.
- --augment bt1 | bt1,bt2,eda | cf: thêm bản tăng cường từ data/processed/aug.csv (sinh bằng src/augment.py),
  CHỈ lấy câu nguồn thuộc fold train (bản sao cùng video với câu gốc -> không rò sang fold chấm).
  bt*/eda: thêm vào lớp thiểu số cho tới khi bằng lớp lớn nhất, mỗi câu nguồn tối đa 1 bản, loại chọn ngẫu nhiên.
  cf: thêm mọi bản đổi từ danh tính (mọi lớp, giữ nhãn).
- --test_file PATH: CSV cùng cột với fa_dev.csv (cần StereoQueerEval_id, yt_comment, + cột ngữ cảnh nếu --context cần;
  KHÔNG cần nhãn). Sau mỗi (fold, seed), model của run đó đoán file này -> results/test_probs/<run_id>.csv
  (StereoQueerEval_id, p_no, p_implicit, p_explicit; như results/probs) -> lấy trung bình qua fold × seed khi nộp.
- --loss ce | focal | la (mặc định ce):
  focal: -(1 - p_t)^gamma · log p_t (Lin et al. 2017), --focal_gamma (mặc định 1.0; gamma = 0 chính là ce).
  la: logit-adjusted loss (Menon et al. 2021): ce trên logit + tau·log(tần suất lớp của tập train fold), --la_tau
      (mặc định 1.0). Chỉ cộng khi TRAIN; lúc đoán dùng logit gốc.
- --rdrop_alpha A (mặc định 0 = tắt): R-Drop (Liang et al. 2021): 2 lượt forward (mask dropout khác nhau),
  loss = (L1 + L2)/2 + A·½[KL(p1‖p2) + KL(p2‖p1)], L theo --loss. Chia đôi L1 + L2 để thang loss như khi train thường
  (cùng lr, clip grad); A ở đây = α/2 của bài báo. Tốn gấp đôi bộ nhớ activation: OOM thì giảm --batch, tăng --grad_accum.
- Tuỳ chọn mới chỉ thêm hậu tố vào hparams khi khác mặc định (_loss-focal-g1.0, _loss-la-t1.0, _rdrop-1.0):
  không dùng các tuỳ chọn này thì run ID, hparams, cách train y hệt trước.

Smoke test (CPU):
  python src/train_transformer.py --model distilbert-base-multilingual-cased --folds 0 --seeds 42 --epochs 1 --max_len 64 --limit 64
Colab T4:
  python src/train_transformer.py --exp_id E1 --member vy --folds 0,1 --fp16
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup, set_seed)
from transformers.utils import logging as hf_logging

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CONTEXTS, TRAIN_LANGS, data_dir, get_inputs, id2label, load_fa_dev, load_train, parse_list  # noqa: E402
from metrics import run_scores, warn_single_class  # noqa: E402
from summarize import RESULTS_DIR, ROOT, make_run_id, save_run  # noqa: E402

hf_logging.set_verbosity_error()


# ---------------------------------------------------------------- tokenize
def encode(tok, comments, ctxs, max_len: int, name: str) -> tuple[list[dict], float]:
    """Tokenize; với ngữ cảnh: chỉ cắt ngữ cảnh. Comment quá dài (không còn chỗ cho ngữ cảnh) thì cắt cả hai."""
    full = tok(comments, ctxs)["input_ids"]                     # không cắt, để đo tỉ lệ bị cắt
    cut = np.array([len(x) > max_len for x in full])
    if ctxs is None:
        enc = tok(comments, truncation=True, max_length=max_len)
        rows = [{k: enc[k][i] for k in enc} for i in range(len(comments))]
        print(f"  [{name}] bị cắt (> {max_len} token): {cut.mean():.1%}")
        return rows, float(cut.mean())
    n_special = tok.num_special_tokens_to_add(pair=True)
    c_len = np.array([len(x) for x in tok(comments, add_special_tokens=False)["input_ids"]])
    room = c_len + n_special + 1 <= max_len                    # còn chỗ cho >= 1 token ngữ cảnh
    rows: list[dict | None] = [None] * len(comments)
    for mask, strategy in [(room, "only_second"), (~room, "longest_first")]:
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        enc = tok([comments[i] for i in idx], [ctxs[i] for i in idx], truncation=strategy, max_length=max_len)
        for j, i in enumerate(idx):
            rows[i] = {k: enc[k][j] for k in enc}
    print(f"  [{name}] bị cắt (> {max_len} token): {cut.mean():.1%} | trong đó comment cũng bị cắt: {(~room).mean():.1%}")
    return rows, float(cut.mean())


def make_loader(rows, labels, tok, batch_size, shuffle, seed=0):
    items = [{**r, "labels": int(y)} for r, y in zip(rows, labels)] if labels is not None else list(rows)
    g = torch.Generator().manual_seed(seed)
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, generator=g,
                      collate_fn=DataCollatorWithPadding(tok))


def pick_augment(aug: pd.DataFrame, tr: pd.DataFrame, types: list[str], seed: int) -> list[int]:
    """Chỉ số dòng (vị trí) trong aug được thêm vào train của fold này. Chỉ lấy câu nguồn thuộc tr."""
    cand = aug[aug["StereoQueerEval_id"].isin(tr["StereoQueerEval_id"])]
    if types == ["cf"]:
        return cand.index.tolist()
    rng = np.random.default_rng(seed)
    counts = tr["label_str"].value_counts()
    picked = []
    for lab, n in counts.items():
        need = int(counts.max() - n)
        by_src = cand[cand["label_str"] == lab].groupby("StereoQueerEval_id").groups  # nguồn -> các bản
        srcs = sorted(by_src)
        rng.shuffle(srcs)
        picked += [int(rng.choice(by_src[s])) for s in srcs[:need]]  # mỗi nguồn tối đa 1 bản, loại ngẫu nhiên
    return sorted(picked)


# ---------------------------------------------------------------- loss (--loss, --rdrop_alpha)
def focal_loss(logits, labels, gamma: float) -> torch.Tensor:
    """Focal loss (Lin et al. 2017), trung bình theo batch: -(1 - p_t)^gamma · log p_t. gamma = 0 -> cross-entropy."""
    logp = F.log_softmax(logits.float(), dim=-1).gather(1, labels[:, None]).squeeze(1)    # log p_t
    # 1 - p_t tính bằng expm1 cho chính xác; chặn dưới để gamma < 1 không ra gradient inf khi p_t = 1
    w = (-torch.expm1(logp)).clamp_min(1e-12) ** gamma
    return -(w * logp).mean()


def class_log_prior(labels, n_classes: int) -> torch.Tensor:
    """log tần suất lớp của tập train (cho --loss la). Lớp vắng mặt (chỉ gặp với --limit nhỏ) tính như có 1 câu."""
    counts = np.maximum(np.bincount(np.asarray(labels, dtype=int), minlength=n_classes), 1).astype(float)
    return torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32)


def la_loss(logits, labels, log_prior, tau: float) -> torch.Tensor:
    """Logit-adjusted loss (Menon et al. 2021): cross-entropy trên logit + tau·log prior. Chỉ dùng khi train."""
    return F.cross_entropy(logits.float() + tau * log_prior.to(logits.device), labels)


def rdrop_kl(logits1, logits2) -> torch.Tensor:
    """KL đối xứng ½[KL(p1‖p2) + KL(p2‖p1)]: cộng theo lớp, trung bình theo batch. Hai logit giống nhau -> 0."""
    lp, lq = F.log_softmax(logits1.float(), dim=-1), F.log_softmax(logits2.float(), dim=-1)
    return 0.5 * (F.kl_div(lq, lp, reduction="batchmean", log_target=True)
                  + F.kl_div(lp, lq, reduction="batchmean", log_target=True))


def batch_loss(model, batch: dict, a, log_prior=None) -> torch.Tensor:
    """Loss 1 batch khi --loss khác ce hoặc --rdrop_alpha > 0 (mặc định train_one vẫn dùng model(**batch).loss của HF).
    Tính bằng float32 nên chạy được trong autocast fp16."""
    labels = batch["labels"]
    inputs = {k: v for k, v in batch.items() if k != "labels"}

    def base(logits):
        if a.loss == "focal":
            return focal_loss(logits, labels, a.focal_gamma)
        if a.loss == "la":
            return la_loss(logits, labels, log_prior, a.la_tau)
        return F.cross_entropy(logits.float(), labels)

    if a.rdrop_alpha <= 0:
        return base(model(**inputs).logits)
    # R-Drop: nhân đôi batch -> 1 lượt forward = 2 lượt với mask dropout khác nhau
    l1, l2 = model(**{k: torch.cat([v, v]) for k, v in inputs.items()}).logits.chunk(2)
    return 0.5 * (base(l1) + base(l2)) + a.rdrop_alpha * rdrop_kl(l1, l2)


# ---------------------------------------------------------------- train / predict
def train_one(model, loader, a, device, log_prior=None) -> list[float]:
    """log_prior: log tần suất lớp của tập train, chỉ dùng với --loss la."""
    use_amp = a.fp16 and device.type == "cuda"
    custom = a.loss != "ce" or a.rdrop_alpha > 0      # False: giữ nguyên loss mặc định của HF như trước
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "LayerNorm.bias")
    params = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": 0.01},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=a.lr)
    steps_per_epoch = math.ceil(len(loader) / a.grad_accum)
    total = steps_per_epoch * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    epoch_losses, nan_batches = [], 0
    model.train()
    for ep in range(a.epochs):
        run_loss, n = 0.0, 0
        for step, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = batch_loss(model, batch, a, log_prior) if custom else model(**batch).loss
            if not torch.isfinite(loss):
                nan_batches += 1
                if nan_batches >= 10:
                    raise RuntimeError("Loss NaN/inf ở 10 batch. Nếu đang dùng --fp16 (đặc biệt mdeberta-v3): "
                                       "chạy lại KHÔNG có --fp16; nếu vẫn lỗi thì giảm --lr.")
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss / a.grad_accum).backward()
            run_loss, n = run_loss + loss.item(), n + 1
            if (step + 1) % a.grad_accum == 0 or step + 1 == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if (step + 1) % a.log_every == 0:
                print(f"    epoch {ep + 1} step {step + 1}/{len(loader)} loss {run_loss / max(n, 1):.4f}", flush=True)
        epoch_losses.append(round(run_loss / max(n, 1), 4))
        print(f"    epoch {ep + 1}/{a.epochs} xong | loss trung bình {epoch_losses[-1]}", flush=True)
    if nan_batches:
        print(f"    !!! {nan_batches} batch có loss NaN/inf đã bị bỏ qua")
    return epoch_losses


@torch.no_grad()
def predict(model, rows, tok, device, batch_size, fp16) -> np.ndarray:
    """Trả về xác suất softmax, shape (n, số lớp), cột theo id nhãn (0=no, 1=implicit, 2=explicit)."""
    model.eval()
    order = np.argsort([len(r["input_ids"]) for r in rows])     # gom câu cùng độ dài -> nhanh hơn
    loader = make_loader([rows[i] for i in order], None, tok, batch_size, shuffle=False)
    probs = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
                probs.append(torch.softmax(model(**batch).logits.float(), -1).cpu().numpy())
    out = np.empty((len(rows), probs[0].shape[1]), dtype=float)
    out[order] = np.concatenate(probs)
    model.train()
    return out


# ---------------------------------------------------------------- test file (--test_file)
def load_test_file(path, context: str) -> pd.DataFrame:
    """Cần StereoQueerEval_id, yt_comment (+ cột ngữ cảnh nếu context khác none). Nhãn không bắt buộc, có cũng bỏ qua."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)    # comment như "NA", "null" giữ nguyên là chữ
    need = ["StereoQueerEval_id", "yt_comment"] + ([] if context == "none" else [context])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"{path} thiếu cột {missing}")
    if df.empty or not df["StereoQueerEval_id"].is_unique:
        raise ValueError(f"{path} rỗng hoặc có StereoQueerEval_id trùng")
    return df


def save_test_probs(run_id: str, probs: pd.DataFrame, smoke: bool) -> Path:
    """results/test_probs/<run_id>.csv (chạy thử --limit: results/smoke/test_probs/). Cùng định dạng results/probs."""
    out = (RESULTS_DIR / "smoke" if smoke else RESULTS_DIR) / "test_probs"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{run_id}.csv"
    probs.to_csv(path, index=False, encoding="utf-8")
    return path


# ---------------------------------------------------------------- tham số
def make_hparams(a) -> str:
    """Chuỗi hparams trong run JSON. Tuỳ chọn mới chỉ thêm hậu tố khi khác mặc định -> run cũ giữ nguyên hparams."""
    h = f"len{a.max_len}_lr{a.lr:g}_ep{a.epochs}_bs{a.batch}x{a.grad_accum}_wu{a.warmup:g}" + ("_fp16" if a.fp16 else "")
    aug_types = parse_list(a.augment) if a.augment else []
    if aug_types:
        h += "_aug-" + "+".join(aug_types)
    if a.loss == "focal":
        h += f"_loss-focal-g{a.focal_gamma}"
    elif a.loss == "la":
        h += f"_loss-la-t{a.la_tau}"
    if a.rdrop_alpha > 0:
        h += f"_rdrop-{a.rdrop_alpha}"
    return h


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    ap.add_argument("--context", default="none", choices=CONTEXTS)
    ap.add_argument("--train_langs", default=",".join(TRAIN_LANGS))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.1, help="tỉ lệ bước warmup")
    ap.add_argument("--fp16", action="store_true", help="chỉ có tác dụng trên GPU")
    ap.add_argument("--limit", type=int, default=None, help="chạy thử với N mẫu train (và N mẫu chấm)")
    ap.add_argument("--exp_id", default="tmp")
    ap.add_argument("--member", default="unknown")
    ap.add_argument("--eval_batch", type=int, default=32)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--data_dir", default=None, help="mặc định data/processed hoặc biến SQE_DATA_DIR")
    ap.add_argument("--augment", default=None, help="loại tăng cường: bt1 | bt1,bt2,eda | cf (xem docstring)")
    ap.add_argument("--aug_file", default=None, help="mặc định <data_dir>/aug.csv")
    ap.add_argument("--test_file", default=None,
                    help="CSV test (cột như fa_dev.csv, không cần nhãn) -> results/test_probs/<run_id>.csv mỗi (fold, seed)")
    ap.add_argument("--loss", default="ce", choices=["ce", "focal", "la"], help="ce | focal | la (logit-adjusted)")
    ap.add_argument("--focal_gamma", type=float, default=1.0, help="gamma của focal loss (chỉ với --loss focal)")
    ap.add_argument("--la_tau", type=float, default=1.0, help="tau của logit-adjusted loss (chỉ với --loss la)")
    ap.add_argument("--rdrop_alpha", type=float, default=0.0, help="R-Drop: trọng số KL đối xứng; 0 = tắt")
    return ap


def parse_args(argv=None) -> argparse.Namespace:
    ap = build_parser()
    a = ap.parse_args(argv)
    # chặn tham số bị bỏ qua âm thầm (chạy xong mới biết là chạy cấu hình mặc định)
    if a.focal_gamma != 1.0 and a.loss != "focal":
        ap.error("--focal_gamma chỉ dùng với --loss focal")
    if a.la_tau != 1.0 and a.loss != "la":
        ap.error("--la_tau chỉ dùng với --loss la")
    if a.focal_gamma < 0 or a.rdrop_alpha < 0:
        ap.error("--focal_gamma và --rdrop_alpha phải >= 0")
    return a


# ---------------------------------------------------------------- main
def main():
    a = parse_args()

    langs, folds, seeds = parse_list(a.train_langs), parse_list(a.folds, int), parse_list(a.seeds, int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    i2l = id2label(a.data_dir)
    l2i = {v: k for k, v in i2l.items()}
    smoke = a.limit is not None
    print(f"device={device} | model={a.model} | context={a.context} | train_langs={langs} | folds={folds} | seeds={seeds}")
    if a.fp16 and device.type != "cuda":
        print("  (--fp16 bỏ qua vì không có GPU)")
    if a.loss != "ce" or a.rdrop_alpha > 0 or a.test_file:
        print(f"  loss={a.loss}" + (f" gamma={a.focal_gamma}" if a.loss == "focal" else "")
              + (f" tau={a.la_tau}" if a.loss == "la" else "") + f" | rdrop_alpha={a.rdrop_alpha} | test_file={a.test_file}")

    all_train = load_train(langs=None, path=a.data_dir)
    fa = load_fa_dev(a.data_dir)
    test = load_test_file(a.test_file, a.context) if a.test_file else None
    if smoke:
        fa = fa.head(a.limit)
        if test is not None:
            test = test.head(a.limit)

    tok = AutoTokenizer.from_pretrained(a.model)
    print("Tokenize:")
    rows_all, trunc_rate = encode(tok, *get_inputs(all_train, a.context), a.max_len, "train EN/IT/NL")
    rows_fa, trunc_fa = encode(tok, *get_inputs(fa, a.context), a.max_len, "FA dev")
    rows_test = encode(tok, *get_inputs(test, a.context), a.max_len, "test")[0] if test is not None else None
    hparams = make_hparams(a)
    prob_cols = [f"p_{i2l[k].replace('yes_', '')}" for k in range(len(i2l))]    # p_no, p_implicit, p_explicit
    aug_types = parse_list(a.augment) if a.augment else []
    aug, rows_aug = None, []
    if aug_types:
        assert aug_types == ["cf"] or "cf" not in aug_types, "cf chạy riêng, không gộp với bt/eda"
        aug = pd.read_csv(a.aug_file or data_dir(a.data_dir) / "aug.csv", dtype=str, keep_default_na=False)
        aug = aug[aug["aug_type"].isin(aug_types)]
        missing = set(aug_types) - set(aug["aug_type"])
        assert not missing, f"aug.csv thiếu loại {missing}: chạy src/augment.py"
        # mỗi bản tăng cường mang theo fold, ngôn ngữ, nhãn, ngữ cảnh của câu gốc; chỉ thay nội dung comment
        aug = aug.merge(all_train.drop(columns=["yt_comment"]), on="StereoQueerEval_id",
                        validate="many_to_one").reset_index(drop=True)
        aug["yt_comment"] = aug["aug_text"]
        rows_aug, _ = encode(tok, *get_inputs(aug, a.context), a.max_len, f"augment {a.augment}")

    for fold in folds:
        tr_idx = np.flatnonzero((all_train["fold"] != fold).to_numpy() & all_train["lang"].isin(langs).to_numpy())
        te_idx = np.flatnonzero((all_train["fold"] == fold).to_numpy())
        if smoke:   # lấy ngẫu nhiên để có đủ 3 ngôn ngữ (dữ liệu đang xếp theo ngôn ngữ)
            rng = np.random.default_rng(0)
            tr_idx = np.sort(rng.choice(tr_idx, min(a.limit, len(tr_idx)), replace=False))
            te_idx = np.sort(rng.choice(te_idx, min(a.limit, len(te_idx)), replace=False))
        te = all_train.iloc[te_idx]
        for seed in seeds:
            t0 = time.time()
            set_seed(seed)
            ag_idx = pick_augment(aug, all_train.iloc[tr_idx], aug_types, seed) if aug_types else []
            print(f"\n=== fold {fold} | seed {seed} | train {len(tr_idx)} + tăng cường {len(ag_idx)} | "
                  f"chấm {len(te_idx)} + FA {len(fa)} ===", flush=True)
            # dtype=float32: transformers 5 mặc định nạp theo kiểu lưu trong checkpoint; checkpoint lưu fp16
            # (vd. multilingual-e5-large-instruct) làm GradScaler báo "Attempting to unscale FP16 gradients".
            # Checkpoint fp32 (E1-E10) không đổi gì. --fp16 vẫn là autocast trên trọng số fp32.
            model = AutoModelForSequenceClassification.from_pretrained(
                a.model, num_labels=len(i2l), id2label=i2l, label2id=l2i, dtype=torch.float32).to(device)
            labels = list(all_train["label_B"].iloc[tr_idx]) + (list(aug["label_B"].iloc[ag_idx]) if aug_types else [])
            loader = make_loader([rows_all[i] for i in tr_idx] + [rows_aug[i] for i in ag_idx], pd.Series(labels), tok,
                                 a.batch, shuffle=True, seed=seed)
            # --loss la: prior lấy từ đúng các nhãn đưa vào train (fold train, kể cả bản tăng cường nếu có)
            log_prior = class_log_prior(labels, len(i2l)) if a.loss == "la" else None
            losses = train_one(model, loader, a, device, log_prior)
            prob_te = predict(model, [rows_all[i] for i in te_idx], tok, device, a.eval_batch, a.fp16)
            prob_fa = predict(model, rows_fa, tok, device, a.eval_batch, a.fp16)
            prob_test = predict(model, rows_test, tok, device, a.eval_batch, a.fp16) if test is not None else None
            pred = [i2l[int(p)] for p in prob_te.argmax(1)]
            pred_fa = [i2l[int(p)] for p in prob_fa.argmax(1)]
            single = warn_single_class(pred, f"fold {fold} seed {seed}") | warn_single_class(pred_fa, f"FA fold {fold} seed {seed}")
            scores = run_scores(te["label_str"], pred, te["lang"], fa["label_str"], pred_fa)
            run_id = make_run_id(a.exp_id, a.member, a.model, a.context, langs, fold, seed)
            rec = {"run_id": run_id, "exp_id": a.exp_id, "member": a.member, "model": a.model, "context": a.context,
                   "train_langs": ",".join(langs), "fold": fold, "seed": seed, "hparams": hparams, **scores,
                   "max_len": a.max_len, "lr": a.lr, "epochs": a.epochs, "batch": a.batch, "grad_accum": a.grad_accum,
                   "warmup": a.warmup, "fp16": bool(a.fp16 and device.type == "cuda"), "limit": a.limit,
                   "augment": a.augment, "n_aug": int(len(ag_idx)),
                   "loss": a.loss, "focal_gamma": a.focal_gamma if a.loss == "focal" else None,
                   "la_tau": a.la_tau if a.loss == "la" else None,
                   "la_prior": np.exp(log_prior.numpy().astype(float)).round(4).tolist() if log_prior is not None else None,
                   "rdrop_alpha": a.rdrop_alpha,
                   "test_file": Path(a.test_file).name if test is not None else None,
                   "n_test": int(len(test)) if test is not None else None,
                   "n_train": int(len(tr_idx)), "n_eval": int(len(te_idx)), "truncation_rate": round(trunc_rate, 4), "truncation_rate_FA": round(trunc_fa, 4),
                   "train_loss_per_epoch": losses, "single_class_warning": bool(single), "device": str(device),
                   "time_sec": round(time.time() - t0, 1)}
            preds = pd.DataFrame({"StereoQueerEval_id": list(te["StereoQueerEval_id"]) + list(fa["StereoQueerEval_id"]),
                                  "pred": pred + pred_fa})
            ids = list(te["StereoQueerEval_id"]) + list(fa["StereoQueerEval_id"])
            probs = pd.DataFrame(np.vstack([prob_te, prob_fa]).round(6), columns=prob_cols)
            probs.insert(0, "StereoQueerEval_id", ids)
            path = save_run(rec, preds, smoke=smoke, probs=probs)
            if test is not None:
                test_probs = pd.DataFrame(prob_test.round(6), columns=prob_cols)
                test_probs.insert(0, "StereoQueerEval_id", list(test["StereoQueerEval_id"]))
                tpath = save_test_probs(run_id, test_probs, smoke)
                print(f"  -> test: {len(test_probs)} dòng -> {tpath.parent.name}/{tpath.name}", flush=True)
            by_lang = " ".join(f"{l} {scores[f'macro_f1_{l}']:.4f}" for l in TRAIN_LANGS if f"macro_f1_{l}" in scores)
            print(f"  -> macro-F1 {scores['macro_f1']:.4f} | {by_lang} | FA {scores['macro_f1_FA']:.4f} "
                  f"| {rec['time_sec']}s | {path.relative_to(ROOT).as_posix()}", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print("\nXem bảng tổng: python src/summarize.py" + (" --runs_dir results/smoke/runs" if smoke else f" --exp {a.exp_id}"))


if __name__ == "__main__":
    main()
