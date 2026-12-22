# Trọng số lớp so với baseline

`E5` (có trọng số) so với `E1x8` (không), 6 cặp (fold, seed).

Run chỉ đoán 1 lớp: E5 f1 s44.

| Chỉ số | Baseline | Có trọng số | Chênh trung bình | Số cặp tăng | Theo luật nhóm |
|---|---|---|---|---|---|
| Macro-F1 | 0,5970 ± 0,0104 | 0,5204 ± 0,1530 | -0,0765 | 2/6 | chưa rõ (chênh ≤ độ lệch chuẩn) |
| F1 implicit | 0,4391 ± 0,0205 | 0,3517 ± 0,1813 | -0,0874 | 2/6 | chưa rõ (chênh ≤ độ lệch chuẩn) |
| F1 explicit | 0,5936 ± 0,0126 | 0,4827 ± 0,2393 | -0,1109 | 1/6 | chưa rõ (chênh ≤ độ lệch chuẩn) |
| F1 no | 0,7582 ± 0,0092 | 0,7269 ± 0,0412 | -0,0312 | 1/6 | chưa rõ (chênh ≤ độ lệch chuẩn) |
| Macro-F1 EN | 0,6200 ± 0,0198 | 0,5323 ± 0,1639 | -0,0878 | 4/6 | chưa rõ (chênh ≤ độ lệch chuẩn) |
| Macro-F1 IT | 0,5832 ± 0,0209 | 0,5111 ± 0,1473 | -0,0721 | 2/6 | chưa rõ (chênh ≤ độ lệch chuẩn) |
| Macro-F1 NL | 0,5784 ± 0,0199 | 0,5117 ± 0,1446 | -0,0668 | 1/6 | chưa rõ (chênh ≤ độ lệch chuẩn) |

Từng cặp:

| Fold | Seed | Macro-F1 baseline | Macro-F1 trọng số | Implicit baseline | Implicit trọng số |
|---|---|---|---|---|---|
| 0 | 42 | 0,6069 | 0,5923 | 0,4407 | 0,4364 |
| 0 | 43 | 0,5971 | 0,5938 | 0,4547 | 0,4462 |
| 0 | 44 | 0,5799 | 0,5857 | 0,4023 | 0,4264 |
| 1 | 42 | 0,5993 | 0,6227 | 0,4527 | 0,4849 |
| 1 | 43 | 0,5911 | 0,5106 | 0,4302 | 0,3165 |
| 1 | 44 | 0,6074 | 0,2176 | 0,4543 | 0,0000 |
