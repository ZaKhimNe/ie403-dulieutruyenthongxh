"""Sinh dữ liệu tăng cường -> data/processed/aug.csv (dùng với train_transformer.py --augment).

Ghi bản tăng cường cho mọi câu đủ điều kiện; việc chọn câu nào được thêm vào train do
train_transformer.py --augment làm theo từng fold (chỉ lấy câu nguồn thuộc fold train), nên
bản sao luôn nằm cùng fold/video với câu gốc, không rò sang fold đang chấm.

Loại tăng cường (cột aug_type):
  bt1  dịch ngược qua ngôn ngữ trung gian 1 (EN->DE->EN, IT->EN->IT, NL->EN->NL)       chỉ lớp thiểu số
  bt2  dịch ngược qua ngôn ngữ trung gian 2 (EN->FR->EN, IT->DE->IT, NL->FR->NL)       chỉ lớp thiểu số
  eda  đổi chỗ ngẫu nhiên + xoá ngẫu nhiên khoảng 10% từ (Wei & Zou 2019, phần không cần từ điển)  chỉ lớp thiểu số
  cf   counterfactual đổi từ danh tính, giữ nhãn (gay <-> trans, homophobic <-> transphobic...),
       cho MỌI lớp: nếu chỉ đổi ở câu hate, model sẽ học "từ danh tính = hate" (Sen et al. 2022)
Lớp thiểu số = yes_implicit, yes_explicit.
Mô hình dịch: facebook/nllb-200-distilled-600M (CC-BY-NC 4.0), beam 4, chạy trên máy -> dữ liệu không ra ngoài.
Dịch TỪNG CÂU rồi ghép (NLLB hay bỏ mất câu ở đoạn dài); emoji bị mất được gắn lại cuối câu.
Bỏ bản dịch rỗng, trùng câu gốc, hoặc dài/ngắn bất thường (tỉ lệ số từ ngoài [0.7, 1.5]).
Nếu tải model bị treo ở bước chuyển safetensors: đặt HF_HUB_OFFLINE=1 sau khi đã tải xong lần đầu.
Mỗi lượt dịch ngược (ngôn ngữ, trung gian) được lưu vào <data_dir>/aug_cache/ (gitignored): bị ngắt giữa chừng
thì chạy lại sẽ bỏ qua các lượt đã xong. Đổi cách dịch (beam, tách câu...) thì xoá thư mục này.

Ví dụ:
    python src/augment.py                 # GPU nếu có; khoảng 20–30 phút trên GPU 6 GB
    python src/augment.py --limit 20      # chạy thử
Đầu ra data/processed/aug.csv: StereoQueerEval_id, aug_type, aug_text (gitignored, KHÔNG commit, KHÔNG phát tán).
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.utils import logging as hf_logging

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ID_COL, data_dir, load_train  # noqa: E402

MINORITY = ("yes_implicit", "yes_explicit")
CODE = {"EN": "eng_Latn", "IT": "ita_Latn", "NL": "nld_Latn", "DE": "deu_Latn", "FR": "fra_Latn"}
PIVOTS = {"EN": ("DE", "FR"), "IT": ("EN", "DE"), "NL": ("EN", "FR")}  # (bt1, bt2)

# Cặp đổi hai chiều, cùng từ loại / cùng hình thái để câu vẫn đúng ngữ pháp. Chỉ từ trung tính, không dùng từ lóng xúc phạm.
SWAP_PAIRS = {
    "EN": [("gay", "trans"), ("gays", "lesbians"), ("lesbian", "bisexual"), ("homosexual", "transgender"),
           ("homosexuals", "bisexuals"), ("homosexuality", "bisexuality"), ("homophobia", "transphobia"),
           ("homophobic", "transphobic"), ("homophobe", "transphobe"), ("homophobes", "transphobes")],
    "IT": [("gay", "trans"), ("omosessuale", "transessuale"), ("omosessuali", "transessuali"),
           ("omosessualità", "transessualità"), ("lesbica", "bisessuale"), ("omofobia", "transfobia"),
           ("omofobo", "transfobo"), ("omofobi", "transfobi"), ("omofoba", "transfoba"), ("omofobe", "transfobe")],
    "NL": [("homo", "lesbienne"), ("homo's", "lesbiennes"), ("homoseksueel", "transgender"),
           ("homoseksuelen", "transgenders"), ("homoseksualiteit", "transgenderisme"), ("lesbisch", "biseksueel"),
           ("homofobie", "transfobie"), ("homofoob", "transfoob"), ("homofobe", "transfobe")],
}


def _swap_map(lang: str) -> dict[str, str]:
    m = {}
    for x, y in SWAP_PAIRS[lang]:
        m[x], m[y] = y, x
    return m


def identity_swap(text: str, lang: str) -> str:
    """Đổi đồng thời mọi từ danh tính theo SWAP_PAIRS (giữ hoa/thường chữ đầu). Trả "" nếu không có từ nào."""
    m = _swap_map(lang)
    pat = re.compile(r"(?<![\w'])(" + "|".join(re.escape(k) for k in sorted(m, key=len, reverse=True)) + r")(?![\w'])",
                     re.IGNORECASE)

    def rep(mt):
        w = mt.group(0)
        t = m[w.lower()]
        return t.upper() if w.isupper() and len(w) > 1 else (t[0].upper() + t[1:] if w[0].isupper() else t)

    out, n = pat.subn(rep, text)
    return out if n else ""


def translate(texts, src, tgt, tok, model, device, batch, max_len):
    tok.src_lang = CODE[src]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # gom câu dài gần nhau cho nhanh
    out = [""] * len(texts)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(CODE[tgt]),
                                 num_beams=4, max_new_tokens=max_len)
        for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = t.strip()
    return out


_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")


def emojis(text: str) -> str:
    return "".join(ch for ch in text if unicodedata.category(ch) == "So")


def back_translate(texts, lang, piv, tok, model, device, batch, max_len):
    """Dịch ngược TỪNG CÂU rồi ghép lại: NLLB hay bỏ mất câu khi gặp đoạn nhiều câu.
    Đoạn không có chữ cái (chỉ emoji/dấu) giữ nguyên; emoji bị mất thì gắn lại cuối câu."""
    segs, owner = [], []
    for k, t in enumerate(texts):
        for sgm in (x.strip() for x in _SPLIT.split(t)):
            if sgm:
                segs.append(sgm)
                owner.append(k)
    todo = [i for i, sgm in enumerate(segs) if any(ch.isalpha() for ch in sgm)]
    mid = translate([segs[i] for i in todo], lang, piv, tok, model, device, batch, max_len)
    back = translate(mid, piv, lang, tok, model, device, batch, max_len)
    out_seg = list(segs)
    for i, b in zip(todo, back):
        out_seg[i] = b
    out = [[] for _ in texts]
    for k, b in zip(owner, out_seg):
        out[k].append(b)
    res = []
    for t, parts in zip(texts, out):
        s = " ".join(parts).strip()
        e = emojis(t)
        if e and not emojis(s):
            s = f"{s} {e}"
        res.append(s)
    return res


def cached(path: Path, ids: list[str], src: list[str], run) -> list[str]:
    """Trả kết quả đã lưu ở path nếu đúng danh sách ID và câu nguồn (so bằng md5), không thì gọi run() rồi lưu."""
    h = [hashlib.md5(s.encode("utf-8")).hexdigest() for s in src]
    if path.exists():
        c = pd.read_csv(path, dtype=str, keep_default_na=False)
        if c[ID_COL].tolist() == ids and c["src_md5"].tolist() == h:
            print(f"  (dùng cache {path.name})", flush=True)
            return c["back"].tolist()
    back = run()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({ID_COL: ids, "src_md5": h, "back": back}).to_csv(path, index=False)
    return back


def eda(text: str, rng: random.Random, alpha: float = 0.1) -> str:
    w = text.split()
    if len(w) < 3:
        return ""
    n = max(1, round(alpha * len(w)))
    for _ in range(n):  # đổi chỗ
        i, j = rng.randrange(len(w)), rng.randrange(len(w))
        w[i], w[j] = w[j], w[i]
    kept = [x for x in w if rng.random() > alpha]  # xoá
    return " ".join(kept if kept else [rng.choice(w)])


def ok(src: str, aug: str) -> bool:
    if not aug or aug.strip().lower() == src.strip().lower():
        return False
    r = len(aug.split()) / max(len(src.split()), 1)
    return 0.7 <= r <= 1.5  # chặt hơn để loại bản dịch mất ý (mất câu -> có thể đổi nhãn)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="chạy thử N câu mỗi ngôn ngữ")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--out", default=None, help="mặc định <data_dir>/aug.csv")
    ap.add_argument("--types", default="bt,eda,cf", help="bt (bt1+bt2), eda, cf; ví dụ --types cf để bỏ qua phần dịch")
    a = ap.parse_args()
    types = set(a.types.split(","))

    full = load_train(langs=None, path=a.data_dir)
    if a.limit:
        full = full.groupby(["lang", "label_str"]).head(a.limit)
    rows, rng = [], random.Random(a.seed)
    if "cf" in types:  # mọi lớp
        for i, s, lang in zip(full[ID_COL], full["yt_comment"], full["lang"]):
            if c := identity_swap(s, lang):
                rows.append({ID_COL: i, "aug_type": "cf", "aug_text": c})
        print(f"cf: {len(rows)}/{len(full)} câu có từ danh tính để đổi")
    df = full[full["label_str"].isin(MINORITY)]
    if "bt" in types:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"{len(df)} câu thiểu số | device={device} | model={a.model}")
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            a.model, dtype=torch.float16 if device.type == "cuda" else torch.float32,
            use_safetensors=False).to(device).eval()  # repo chỉ có .bin; tránh tải thêm bản safetensors
        hf_logging.set_verbosity_error()  # bỏ cảnh báo max_length/max_new_tokens lặp lại ở mỗi batch

    cache_dir = data_dir(a.data_dir) / "aug_cache"
    for lang, g in df.groupby("lang"):
        if "bt" not in types:
            break
        src = g["yt_comment"].tolist()
        for k, piv in enumerate(PIVOTS[lang], start=1):
            t0 = time.time()
            run = lambda: back_translate(src, lang, piv, tok, model, device, a.batch, a.max_len)  # noqa: E731
            if a.limit:  # chạy thử: không đụng cache của lần chạy đầy đủ
                back = run()
            else:
                back = cached(cache_dir / f"{lang}_{piv}__{a.model.split('/')[-1]}.csv", g[ID_COL].tolist(), src, run)
            rows += [{ID_COL: i, "aug_type": f"bt{k}", "aug_text": b} for i, s, b in zip(g[ID_COL], src, back) if ok(s, b)]
            print(f"  {lang} -> {piv} -> {lang}: {len(src)} câu, {time.time() - t0:.0f}s", flush=True)
    if "eda" in types:
        rows += [{ID_COL: i, "aug_type": "eda", "aug_text": e}
                 for i, s in zip(df[ID_COL], df["yt_comment"]) if ok(s, e := eda(s, rng))]

    out = pd.DataFrame(rows, columns=[ID_COL, "aug_type", "aug_text"]).drop_duplicates([ID_COL, "aug_text"])
    path = Path(a.out) if a.out else data_dir(a.data_dir) / "aug.csv"
    if path.exists() and a.types != "bt,eda,cf":  # chạy một phần: giữ các loại khác đã có trong file
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        out = pd.concat([old[~old["aug_type"].isin(out["aug_type"].unique())], out], ignore_index=True)
    out.to_csv(path, index=False)
    print(f"Ghi {path}: {len(out)} dòng |", out["aug_type"].value_counts().to_dict(),
          f"| phủ {out[ID_COL].nunique()} câu nguồn")


if __name__ == "__main__":
    main()
