# IE403 – SemEval 2027 Task 8 (StereoQueerEval), Subtask B

## Mục tiêu
Phân loại hate speech trong comment YouTube về LGBTQIA+, 3 lớp: `no` / `yes_explicit` / `yes_implicit`.
Điểm: macro-F1 theo từng ngôn ngữ EN, IT, NL, FA (FA chỉ có tập dev, không có train).
Nhóm chỉ làm Subtask B. Kế hoạch thí nghiệm E0–E4: [experiments/README.md](experiments/README.md).

## Luật dữ liệu (BTC cấm đăng lại dữ liệu)
- KHÔNG commit: `*.tsv`, `*.zip`, `*.rar`, `*.xlsx`, `data/raw/`, `data/processed/`, bất kỳ file nào có comment hoặc nhãn gốc.
- Được commit: code, notebook **đã xoá output**, `data/folds.csv`, file trong `results/` (ID + nhãn dự đoán + điểm).
- Notebook in comment thật ra output → luôn xoá output. `nbstripout --install` sẽ tự xoá khi commit.

## Cài đặt (1 lần)
```bash
git clone https://github.com/ZaKhimNe/ie403-dulieutruyenthongxh.git
cd ie403-dulieutruyenthongxh
pip install -r requirements.txt
nbstripout --install
```

## Lấy dữ liệu
1. Xin Khiêm file `StereoQueerEval_data_nhom.zip` (gửi riêng, không qua GitHub/nhóm chat công khai).
2. Giải nén **ở thư mục gốc repo** → có `data/raw/` và `data/processed/`.
3. (Tuỳ chọn) Tự tạo lại `data/processed/`: chạy `notebooks/02_chuan_bi_du_lieu.ipynb`.

Chi tiết: [data/README.md](data/README.md).

## Chạy E0 trên máy (TF-IDF, ~2 phút, không cần GPU)
```bash
python src/baseline_tfidf.py --context none --member <tên>
python src/summarize.py
```

## Chạy E1–E4 trên Colab
1. Giải nén zip vào Drive cá nhân: `MyDrive/IE403_data/` (không chia sẻ thư mục).
2. Mở `notebooks/03_train_colab.ipynb` trên Colab (File → Open notebook → GitHub), chọn GPU T4.
3. Làm theo hướng dẫn đầu notebook (tạo secret `GH_TOKEN`), sửa cell **Cấu hình**, chạy từ trên xuống.

Chạy thử trên máy (CPU, 1–2 phút):
```bash
python src/train_transformer.py --model distilbert-base-multilingual-cased --folds 0 --seeds 42 --epochs 1 --max_len 64 --limit 64
```

## Nộp kết quả
1. Tạo nhánh `exp/<tên>` (không push thẳng vào `main`).
2. Chỉ commit file mới trong `results/runs/` và `results/preds/`.
3. Push, mở Pull request vào `main`, ghi: EXP_ID, cấu hình, bảng `python src/summarize.py`.

Notebook Colab (mục 8) làm sẵn bước 1–2. Trên máy:
```bash
git checkout -b exp/<tên>
git add results/runs results/preds
git commit -m "E1: xlm-roberta-large, folds 0,1"
git push -u origin exp/<tên>
```

## Cấu trúc
```
data/folds.csv              fold chuẩn (ID, video_id, fold)
notebooks/01_eda.ipynb      EDA
notebooks/02_...ipynb       tạo data/processed/
notebooks/03_train_colab    chạy E1–E4 trên Colab
src/data.py                 đọc dữ liệu, fold, input (comment, ngữ cảnh)
src/metrics.py              macro-F1 giống script BTC (python src/metrics.py để tự kiểm tra)
src/baseline_tfidf.py       E0
src/train_transformer.py    E1–E4
src/summarize.py            gom results/runs/*.json → bảng trung bình ± độ lệch chuẩn
evaluation/                 script chấm chính thức của BTC (nguyên bản)
results/runs, results/preds mỗi (fold, seed) 1 json + 1 csv
```
