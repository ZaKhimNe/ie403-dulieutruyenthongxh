# Thí nghiệm Subtask B

**Điểm:** macro-F1 3 lớp (`no`, `yes_explicit`, `yes_implicit`), từng ngôn ngữ EN / IT / NL / FA. Hàm chấm: `src/metrics.py` (giống script BTC).

## Luật
- Mỗi thí nghiệm đổi **1 thứ**. Còn lại giữ cấu hình mặc định.
- Fold: `data/folds.csv`. Không đổi.
- Transformer: 3 seed (42, 43, 44).
- Số epoch cố định. Không chọn epoch/checkpoint theo fold đang chấm.
- Giữ thay đổi khi: điểm tăng > độ lệch chuẩn.
- Sàng lọc: fold 0–1 (`--folds 0,1`). Cấu hình thắng mới chạy đủ 5 fold.
- So sánh: cùng tập fold. `python src/summarize.py --exp E1 --folds 0,1`.
- FA: chỉ để xem, không dùng để chọn cấu hình (100 dòng, rất dao động).

## Mặc định
`xlm-roberta-large`, context `none`, train EN+IT+NL, max_len 256, lr 1e-5, 4 epoch, batch 8 × grad_accum 2, warmup 0.1, fp16.

## Thẻ thí nghiệm
| ID | Đổi gì | Lệnh (thêm `--member <tên>`) |
|---|---|---|
| E0 | TF-IDF word 1–2 + char 2–5 + LogReg balanced; chỉ comment | `python src/baseline_tfidf.py --context none` |
| E1 | backbone: `FacebookAI/xlm-roberta-large` vs `microsoft/mdeberta-v3-base`; chỉ comment | `--exp_id E1 --model <tên> --folds 0,1 --fp16` (mdeberta: bỏ `--fp16` nếu NaN) |
| E2 | ngữ cảnh: `none` / `ctx_title` / `ctx_title_desc`; backbone thắng E1 | `--exp_id E2 --context <ctx> --folds 0,1` |
| E3 | để sau: nhãn A, C làm task phụ | – |
| E4 | ngôn ngữ train: `EN` / `IT` / `NL` / `EN,IT,NL`; xem riêng FA | `--exp_id E4 --train_langs <langs>` |

E4: fold giữ lại luôn chấm đủ EN/IT/NL, nên thấy được cả chuyển giao chéo ngôn ngữ.

## Mốc BTC
Qwen2.5-7B zero-shot, macro-F1 B:

| EN | IT | NL | FA |
|---|---|---|---|
| 0.4418 | 0.5033 | 0.4515 | 0.4219 |

## Kết quả
`python src/summarize.py --md results/summary.md`
