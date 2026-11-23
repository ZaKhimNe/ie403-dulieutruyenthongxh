# Dữ liệu

BTC StereoQueerEval **cấm đăng lại dữ liệu**. Trong repo chỉ có `data/folds.csv`. Mọi thứ khác trong `data/` bị `.gitignore`.

## Lấy dữ liệu
1. Xin Khiêm file `StereoQueerEval_data_nhom.zip` (gửi riêng, không qua GitHub).
2. Giải nén **ở thư mục gốc repo**. Sau khi giải nén:
   ```
   data/raw/StereoQueerEval_training/StereoQueerEval_{EN,IT,NL}_training.tsv
   data/raw/StereoQueerEval_FA_development/StereoQueerEval_FA_development.tsv
   data/processed/train.csv, fa_dev.csv, label_maps.json
   ```
3. Kiểm tra (Git Bash, ở gốc repo): `sha256sum -c CHECKSUMS.sha256`, rồi xoá `CHECKSUMS.sha256` và `DOC_TRUOC.txt`.
4. Muốn tự tạo lại `data/processed/`: chạy `notebooks/02_chuan_bi_du_lieu.ipynb`.

## Các file
| File | Có trên GitHub | Nội dung |
|---|---|---|
| `raw/*.tsv` | KHÔNG | dữ liệu gốc của BTC |
| `processed/train.csv` | KHÔNG | EN/IT/NL đã làm sạch: `yt_comment`, `ctx_title`, `ctx_title_desc`, `label_B` (no=0, yes_implicit=1, yes_explicit=2), `fold` |
| `processed/fa_dev.csv` | KHÔNG | FA dev, xử lý cùng cách, `fold = -1` |
| `processed/label_maps.json` | KHÔNG | bảng mã nhãn, tham số |
| `folds.csv` | CÓ | `StereoQueerEval_id, video_id, fold`. **Nguồn chuẩn** của fold, `src/data.py` assert khớp với `train.csv` |

## Fold
- 5 fold, chia theo video (mọi comment của 1 video nằm chung 1 fold), cân bằng ngôn ngữ và nhãn B.
- Tạo ngày 2026-11-23: seed 83, scikit-learn 1.8.0. Cùng seed nhưng khác phiên bản sklearn có thể chia khác, nên notebook 02 **đọc lại `folds.csv`** chứ không tính lại (trừ khi đặt `RECOMPUTE_FOLDS = True`).
- Không ai sửa `folds.csv`. Đổi fold thì mọi kết quả cũ mất giá trị so sánh.

## Dùng dữ liệu ở chỗ khác (Colab/Drive)
Đặt biến môi trường `SQE_DATA_DIR=/đường/dẫn/tới/processed`, hoặc truyền `--data_dir`.
