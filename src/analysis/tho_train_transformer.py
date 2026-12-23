"""E1–E4: fine-tune encoder (HF Transformers) phân loại 3 lớp Subtask B.

- Mỗi (fold, seed): train trên các fold còn lại (chỉ ngôn ngữ trong --train_langs),
  chấm fold giữ lại (đủ EN/IT/NL, để mọi thí nghiệm chấm trên cùng một tập) + chấm FA dev.
- Số epoch CỐ ĐỊNH, chấm 1 lần ở cuối. KHÔNG chọn epoch/checkpoint theo fold đang chấm.
- Input: cặp (comment, ngữ cảnh), truncation="only_second" -> chỉ cắt ngữ cảnh, giữ nguyên comment.
- Ghi results/runs/<run_id>.json + results/preds/<run_id>.csv. --limit N: chạy thử, ghi vào results/smoke/.
- Không lưu checkpoint (tiết kiệm Drive). mdeberta-v3: nếu --fp16 ra loss NaN thì chạy lại KHÔNG có --fp16.

BẢN SỬA (Thơ, giai đoạn A1) so với bản gốc, ghi thêm:
- results/probs/<run_id>.csv: StereoQueerEval_id, p_no, p_implicit, p_explicit
  (cùng danh sách ID và cùng thứ tự với results/preds/<run_id>.csv: fold giữ lại rồi FA dev).
- results/dynamics/<run_id>.csv: StereoQueerEval_id, epoch, p_true, correct
  (mỗi câu TRAIN, sau mỗi epoch: xác suất của nhãn đúng, và argmax có đúng không). Tắt bằng --no_dynamics.
- --class_weight {none,balanced}: trọng số lớp trong loss, mặc định none (giống hệt bản gốc).

Smoke test (CPU):
  python src/analysis/tho_train_transformer.py --model distilbert-base-multilingual-cased --folds 0 --seeds 42 --epochs 1 --max_len 64 --limit 64
Colab T4:
  python src/analysis/tho_train_transformer.py --exp_id E1 --member vy --folds 0,1 --fp16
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from data import CONTEXTS, TRAIN_LANGS, get_inputs, id2label, load_fa_dev, load_train, parse_list  # noqa: E402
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


# ---------------------------------------------------------------- train / predict
def train_one(model, loader, a, device, class_w=None, epoch_end=None) -> list[float]:
    """class_w: tensor trọng số lớp (None = loss mặc định của HF, giống bản gốc).
    epoch_end: hàm gọi sau mỗi epoch, nhận số epoch (1..N). Dùng để ghi dynamics."""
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
                if class_w is None:
                    loss = model(**batch).loss
                else:                                           # loss có trọng số lớp
                    labels = batch.pop("labels")
                    logits = model(**batch).logits
                    loss = F.cross_entropy(logits.float(), labels, weight=class_w)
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
        if epoch_end is not None:
            epoch_end(ep + 1)                                   # predict_proba tự đưa model về train() khi xong
    if nan_batches:
        print(f"    !!! {nan_batches} batch có loss NaN/inf đã bị bỏ qua")
    return epoch_losses


@torch.no_grad()
def predict_proba(model, rows, tok, device, batch_size, fp16) -> np.ndarray:
    """Xác suất softmax (n, số lớp), cột theo id nhãn 0..K-1, đúng thứ tự đầu vào."""
    model.eval()
    order = np.argsort([len(r["input_ids"]) for r in rows])     # gom câu cùng độ dài -> nhanh hơn
    loader = make_loader([rows[i] for i in order], None, tok, batch_size, shuffle=False)
    chunks = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
            logits = model(**batch).logits
        chunks.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    out = np.empty((len(rows), chunks[0].shape[1]), dtype=np.float64)
    out[order] = np.concatenate(chunks)
    model.train()
    return out


def _short_path(path: Path) -> str:
    """In đường dẫn ngắn; nếu file nằm ngoài repo (ví dụ Drive) thì in nguyên, không báo lỗi."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def save_extra(kind: str, run_id: str, df: pd.DataFrame, smoke: bool) -> Path:
    """Ghi results/<kind>/<run_id>.csv (kind = probs | dynamics). Chạy thử thì vào results/smoke/."""
    base = (RESULTS_DIR / "smoke" if smoke else RESULTS_DIR) / kind
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{run_id}.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    return path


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
    ap.add_argument("--class_weight", default="none", choices=["none", "balanced"],
                    help="balanced: trọng số lớp = n / (K * n_lớp) tính trên tập train của fold đó")
    ap.add_argument("--no_dynamics", action="store_true",
                    help="không ghi results/dynamics (mặc định có ghi: thêm 1 lượt dự đoán tập train sau mỗi epoch)")
    ap.add_argument("--limit", type=int, default=None, help="chạy thử với N mẫu train (và N mẫu chấm)")
    ap.add_argument("--exp_id", default="tmp")
    ap.add_argument("--member", default="unknown")
    ap.add_argument("--eval_batch", type=int, default=32)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--data_dir", default=None, help="mặc định data/processed hoặc biến SQE_DATA_DIR")
    a = ap.parse_args()

    langs, folds, seeds = parse_list(a.train_langs), parse_list(a.folds, int), parse_list(a.seeds, int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    i2l = id2label(a.data_dir)
    l2i = {v: k for k, v in i2l.items()}
    # tên cột xác suất theo id nhãn: 0 -> p_no, 1 -> p_implicit, 2 -> p_explicit
    prob_cols = [("p_" + i2l[k].replace("yes_", "")) for k in sorted(i2l)]
    smoke = a.limit is not None
    print(f"device={device} | model={a.model} | context={a.context} | train_langs={langs} | folds={folds} | seeds={seeds}")
    print(f"epochs={a.epochs} | class_weight={a.class_weight} | dynamics={'tắt' if a.no_dynamics else 'bật'}")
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
    hparams = (f"len{a.max_len}_lr{a.lr:g}_ep{a.epochs}_bs{a.batch}x{a.grad_accum}_wu{a.warmup:g}"
               + ("_fp16" if a.fp16 else "") + ("_cw" if a.class_weight == "balanced" else ""))

    for fold in folds:
        tr_idx = np.flatnonzero((all_train["fold"] != fold).to_numpy() & all_train["lang"].isin(langs).to_numpy())
        te_idx = np.flatnonzero((all_train["fold"] == fold).to_numpy())
        if smoke:   # lấy ngẫu nhiên để có đủ 3 ngôn ngữ (dữ liệu đang xếp theo ngôn ngữ)
            rng = np.random.default_rng(0)
            tr_idx = np.sort(rng.choice(tr_idx, min(a.limit, len(tr_idx)), replace=False))
            te_idx = np.sort(rng.choice(te_idx, min(a.limit, len(te_idx)), replace=False))
        te = all_train.iloc[te_idx]
        tr_ids = all_train["StereoQueerEval_id"].iloc[tr_idx].tolist()
        tr_y = all_train["label_B"].iloc[tr_idx].to_numpy().astype(int)
        tr_rows = [rows_all[i] for i in tr_idx]

        class_w, class_w_list = None, None
        if a.class_weight == "balanced":
            cnt = np.bincount(tr_y, minlength=len(i2l)).astype(float)
            w = cnt.sum() / (len(cnt) * np.maximum(cnt, 1.0))
            class_w = torch.tensor(w, dtype=torch.float32, device=device)
            class_w_list = [round(float(x), 4) for x in w]
            print(f"  fold {fold}: trọng số lớp (theo id nhãn {sorted(i2l)}): {class_w_list}")

        for seed in seeds:
            t0 = time.time()
            set_seed(seed)
            print(f"\n=== fold {fold} | seed {seed} | train {len(tr_idx)} | chấm {len(te_idx)} + FA {len(fa)} ===", flush=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                a.model, num_labels=len(i2l), id2label=i2l, label2id=l2i).to(device)
            loader = make_loader(tr_rows, tr_y, tok, a.batch, shuffle=True, seed=seed)

            # --- dynamics: sau mỗi epoch, đo xác suất nhãn đúng của từng câu train
            dyn_parts: list[pd.DataFrame] = []

            def on_epoch_end(ep, model=model):
                P = predict_proba(model, tr_rows, tok, device, a.eval_batch, a.fp16)
                dyn_parts.append(pd.DataFrame({
                    "StereoQueerEval_id": tr_ids,
                    "epoch": ep,
                    "p_true": np.round(P[np.arange(len(tr_y)), tr_y], 5),
                    "correct": (P.argmax(1) == tr_y).astype(int),
                }))

            losses = train_one(model, loader, a, device, class_w=class_w,
                               epoch_end=None if a.no_dynamics else on_epoch_end)

            P_te = predict_proba(model, [rows_all[i] for i in te_idx], tok, device, a.eval_batch, a.fp16)
            P_fa = predict_proba(model, rows_fa, tok, device, a.eval_batch, a.fp16)
            pred = [i2l[int(p)] for p in P_te.argmax(1)]
            pred_fa = [i2l[int(p)] for p in P_fa.argmax(1)]
            single = warn_single_class(pred, f"fold {fold} seed {seed}") | warn_single_class(pred_fa, f"FA fold {fold} seed {seed}")
            scores = run_scores(te["label_str"], pred, te["lang"], fa["label_str"], pred_fa)
            run_id = make_run_id(a.exp_id, a.member, a.model, a.context, langs, fold, seed)
            rec = {"run_id": run_id, "exp_id": a.exp_id, "member": a.member, "model": a.model, "context": a.context,
                   "train_langs": ",".join(langs), "fold": fold, "seed": seed, "hparams": hparams, **scores,
                   "max_len": a.max_len, "lr": a.lr, "epochs": a.epochs, "batch": a.batch, "grad_accum": a.grad_accum,
                   "warmup": a.warmup, "fp16": bool(a.fp16 and device.type == "cuda"), "limit": a.limit,
                   "class_weight": a.class_weight, "class_weights": class_w_list,
                   "n_train": int(len(tr_idx)), "n_eval": int(len(te_idx)), "truncation_rate": round(trunc_rate, 4), "truncation_rate_FA": round(trunc_fa, 4),
                   "train_loss_per_epoch": losses, "single_class_warning": bool(single), "device": str(device),
                   "time_sec": round(time.time() - t0, 1)}
            ids_out = list(te["StereoQueerEval_id"]) + list(fa["StereoQueerEval_id"])
            preds = pd.DataFrame({"StereoQueerEval_id": ids_out, "pred": pred + pred_fa})
            path = save_run(rec, preds, smoke=smoke)

            # --- probs: cùng ID, cùng thứ tự với preds
            probs = pd.DataFrame(np.vstack([P_te, P_fa]), columns=prob_cols).round(6)
            probs.insert(0, "StereoQueerEval_id", ids_out)
            save_extra("probs", run_id, probs, smoke)
            if dyn_parts:
                save_extra("dynamics", run_id, pd.concat(dyn_parts, ignore_index=True), smoke)

            by_lang = " ".join(f"{l} {scores[f'macro_f1_{l}']:.4f}" for l in TRAIN_LANGS if f"macro_f1_{l}" in scores)
            print(f"  -> macro-F1 {scores['macro_f1']:.4f} | {by_lang} | FA {scores['macro_f1_FA']:.4f} "
                  f"| {rec['time_sec']}s | {_short_path(path)}", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print("\nXem bảng tổng: python src/summarize.py" + (" --runs_dir results/smoke/runs" if smoke else f" --exp {a.exp_id}"))


if __name__ == "__main__":
    main()
