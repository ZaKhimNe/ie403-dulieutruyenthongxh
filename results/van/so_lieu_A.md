# Số liệu giai đoạn A (chỉ có số, không có bình luận)

## A1. Recall theo kiểu implicit (XLM-R chỉ comment, đa số 3 seed)

Chung cả 100 câu: 43/100 = 43,0% (KTC 95%: 33,7%–52,8%). Câu hoà 3 seed trong toàn bộ fold 0, 1: 51 (lấy seed 42).

| Kiểu | Số câu | Bắt đúng | Bỏ sót | Recall | KTC 95% | Đoán thành `no` | Đoán thành `yes_explicit` |
|---|---|---|---|---|---|---|---|
| Bất bình của nhóm đa số (`white_grievance`) | 8 | 5 | 3 | 62,5% | 30,6%–86,3% | 2 | 1 |
| Kích động bạo lực (`incitement`) | 16 | 9 | 7 | 56,2% | 33,2%–76,9% | 7 | 0 |
| Hạ thấp (`inferiority`) | 15 | 4 | 11 | 26,7% | 10,9%–52,0% | 4 | 7 |
| Mỉa mai (`irony`) | 19 | 12 | 7 | 63,2% | 41,0%–80,9% | 6 | 1 |
| Khuôn mẫu, tin sai (`stereotype`) | 22 | 7 | 15 | 31,8% | 16,4%–52,7% | 9 | 6 |
| Đe doạ (`threat`) | 7 | 0 | 7 | 0,0% | 0,0%–35,4% | 4 | 3 |
| Khác (`khac`) | 13 | 6 | 7 | 46,2% | 23,2%–70,9% | 6 | 1 |

- **Bỏ sót nhiều câu nhất (số câu):** Khuôn mẫu, tin sai, 15/22 câu.
- **Recall thấp nhất (chỉ xét kiểu có từ 10 câu):** Hạ thấp, 26,7% trên 15 câu.
- Dưới 10 câu, không nên kết luận: Bất bình của nhóm đa số, Đe doạ.

| Nhóm FAID | Số câu | Bắt đúng | Bỏ sót | Recall | KTC 95% | Đoán thành `no` | Đoán thành `yes_explicit` |
|---|---|---|---|---|---|---|---|
| Nông (`shallow`) | 43 | 13 | 30 | 30,2% | 18,6%–45,1% | 16 | 14 |
| Mục tiêu ẩn (`targeted`) | 20 | 10 | 10 | 50,0% | 29,9%–70,1% | 7 | 3 |
| Phụ thuộc ngữ cảnh (`context`) | 37 | 20 | 17 | 54,1% | 38,4%–69,0% | 15 | 2 |

## A2. Câu cần ngữ cảnh

Cả 80 câu: 21/80 = 26,2% (KTC 95%: 17,9%–36,8%).

| Nhóm | Cần ngữ cảnh |
|---|---|
| <= 6 từ | 14/40 = 35,0% (KTC 95%: 22,1%–50,5%) |
| > 6 từ | 7/40 = 17,5% (KTC 95%: 8,7%–32,0%) |

- Chênh lệch (ngắn trừ dài): +17.5 điểm %. Fisher hai phía p = 0,1263.

Nhãn đổi theo hướng nào (chỉ câu cần ngữ cảnh):

| Lượt 1 → Lượt 2 | Số câu |
|---|---|
| no → yes_implicit | 20 |
| yes_implicit → no | 1 |

- Người gán khớp nhãn gốc: lượt 1 40/80 = 50,0% (KTC 95%: 39,3%–60,7%); lượt 2 54/80 = 67,5% (KTC 95%: 56,6%–76,8%).

## A3. XLM-R chỉ comment so với XLM-R + title (đa số 3 seed)

Bản chỉ comment: `E1__unknown__xlm-roberta-large__none__EN-IT-NL`, 4 epoch. Bản title: `E2__unknown__xlm-roberta-large__ctx_title__EN-IT-NL`, 4 epoch.

Câu hoà 3 seed của bản + title: 46.

| Nhóm câu | n | Chỉ comment | + title | Chênh (điểm %) | Title sửa đúng | Title làm sai | McNemar p |
|---|---|---|---|---|---|---|---|
| Cần ngữ cảnh | 21 | 47,6% (10) | 66,7% (14) | +19.0 | 5 | 1 | 0,2188 |
| Không cần | 59 | 69,5% (41) | 72,9% (43) | +3.4 | 6 | 4 | 0,7539 |
| Cả 80 câu | 80 | 63,7% (51) | 71,2% (57) | +7.5 | 11 | 5 | 0,2101 |

Độ chính xác tính trên mẫu chia đều nhãn, không so trực tiếp với điểm cả fold.

