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
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup, set_seed)
from transformers.utils import logging as hf_logging

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CONTEXTS, TRAIN_LANGS, data_dir, get_inputs, id2label, load_fa_dev, load_train, parse_list  # noqa: E402
from metrics import run_scores, warn_single_class  # noqa: E402
from summarize import ROOT, make_run_id, save_run  # noqa: E402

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


# ---------------------------------------------------------------- train / predict
def train_one(model, loader, a, device) -> list[float]:
    use_amp = a.fp16 and device.type == "cuda"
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
                loss = model(**batch).loss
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


# ---------------------------------------------------------------- main
def main():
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
    a = ap.parse_args()

    langs, folds, seeds = parse_list(a.train_langs), parse_list(a.folds, int), parse_list(a.seeds, int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    i2l = id2label(a.data_dir)
    l2i = {v: k for k, v in i2l.items()}
    smoke = a.limit is not None
    print(f"device={device} | model={a.model} | context={a.context} | train_langs={langs} | folds={folds} | seeds={seeds}")
    if a.fp16 and device.type != "cuda":
        print("  (--fp16 bỏ qua vì không có GPU)")

    all_train = load_train(langs=None, path=a.data_dir)
    fa = load_fa_dev(a.data_dir)
    if smoke:
        fa = fa.head(a.limit)

    tok = AutoTokenizer.from_pretrained(a.model)
    print("Tokenize:")
    rows_all, trunc_rate = encode(tok, *get_inputs(all_train, a.context), a.max_len, "train EN/IT/NL")
    rows_fa, trunc_fa = encode(tok, *get_inputs(fa, a.context), a.max_len, "FA dev")
    hparams = f"len{a.max_len}_lr{a.lr:g}_ep{a.epochs}_bs{a.batch}x{a.grad_accum}_wu{a.warmup:g}" + ("_fp16" if a.fp16 else "")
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
        hparams += "_aug-" + "+".join(aug_types)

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
            model = AutoModelForSequenceClassification.from_pretrained(
                a.model, num_labels=len(i2l), id2label=i2l, label2id=l2i).to(device)
            labels = list(all_train["label_B"].iloc[tr_idx]) + (list(aug["label_B"].iloc[ag_idx]) if aug_types else [])
            loader = make_loader([rows_all[i] for i in tr_idx] + [rows_aug[i] for i in ag_idx], pd.Series(labels), tok,
                                 a.batch, shuffle=True, seed=seed)
            losses = train_one(model, loader, a, device)
            prob_te = predict(model, [rows_all[i] for i in te_idx], tok, device, a.eval_batch, a.fp16)
            prob_fa = predict(model, rows_fa, tok, device, a.eval_batch, a.fp16)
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
                   "n_train": int(len(tr_idx)), "n_eval": int(len(te_idx)), "truncation_rate": round(trunc_rate, 4), "truncation_rate_FA": round(trunc_fa, 4),
                   "train_loss_per_epoch": losses, "single_class_warning": bool(single), "device": str(device),
                   "time_sec": round(time.time() - t0, 1)}
            preds = pd.DataFrame({"StereoQueerEval_id": list(te["StereoQueerEval_id"]) + list(fa["StereoQueerEval_id"]),
                                  "pred": pred + pred_fa})
            ids = list(te["StereoQueerEval_id"]) + list(fa["StereoQueerEval_id"])
            probs = pd.DataFrame(np.vstack([prob_te, prob_fa]).round(6),
                                 columns=[f"p_{i2l[k].replace('yes_', '')}" for k in range(len(i2l))])
            probs.insert(0, "StereoQueerEval_id", ids)
            path = save_run(rec, preds, smoke=smoke, probs=probs)
            by_lang = " ".join(f"{l} {scores[f'macro_f1_{l}']:.4f}" for l in TRAIN_LANGS if f"macro_f1_{l}" in scores)
            print(f"  -> macro-F1 {scores['macro_f1']:.4f} | {by_lang} | FA {scores['macro_f1_FA']:.4f} "
                  f"| {rec['time_sec']}s | {path.relative_to(ROOT).as_posix()}", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print("\nXem bảng tổng: python src/summarize.py" + (" --runs_dir results/smoke/runs" if smoke else f" --exp {a.exp_id}"))


if __name__ == "__main__":
    main()
