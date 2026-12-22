# IE403 – SemEval 2027 Task 8 (StereoQueerEval) Subtask B — Context đầy đủ

*Tổng hợp đến 20/12/2026 (đã gồm kết quả đợt 2). Dùng để nạp lại bối cảnh cho chat mới hoặc cho thành viên nhóm.*

---

## 1. Tổng quan đồ án

- **Môn:** IE403.R11 Khai thác dữ liệu truyền thông xã hội (UIT). Đồ án nhóm chiếm phần lớn điểm quá trình (50%). Báo cáo cần đủ các phần: ngữ cảnh, mục tiêu, phương pháp, thực nghiệm, đánh giá, phân tích kết quả, kết luận, nhận xét cá nhân. Trình bày theo CRISP-DM.
- **Đề tài:** tham gia SemEval 2027 Task 8 StereoQueerEval, **chỉ làm Subtask B**. Bài toán là phân loại bình luận YouTube dưới video tin tức LGBTQIA+ thành `no` / `yes_explicit` / `yes_implicit`.
- **Điểm chấm:** macro-F1 3 lớp, tính theo từng ngôn ngữ EN, IT, NL, FA.
- **Lịch BTC:** phát hành tập test 10/1/2027, kết thúc đánh giá 31/1/2027, nộp paper tháng 2/2027.
- **Quy định:** đã ký Data Usage Agreement (khai cho cả SemEval và IE403), thầy đã cho phép dùng dataset. **Cấm đăng lại dữ liệu.** BTC cho dùng dữ liệu công khai ngoài và LLM, nhưng phải khai báo trong paper.
- **Nhóm:**
  - Khiêm (trưởng nhóm): review, tích hợp, gom kết quả, chốt cấu hình.
  - Thơ, Vy, Vân. Mức kiến thức Thơ > Vy > Vân. Vân mạnh làm slide.
  - Giao việc online, mọi người làm ở nhà.
- **Cách Khiêm muốn giao việc:** chỉ cần keyword việc cần làm, không viết quá chi tiết, tránh bảng dày. Mỗi thẻ việc tách rõ **"Việc chính"** (chạy, nộp) và **"Khi báo cáo, ghi thêm"** (nhận xét). Không dùng nhãn "Trả lời" vì dễ hiểu nhầm là chạy để trả lời câu hỏi. Trình bày trong chat thường, không dùng khối code.

## 2. Dữ liệu và EDA

| Ngôn ngữ | Vai trò | Bình luận | Video |
|---|---|---|---|
| EN | train | 2.989 | ~245 |
| IT | train | 2.400 | ~188 |
| NL | train | 2.238 | ~127 |
| FA | chỉ có 100 dòng dev, có trong test | 100 | 30 |

- Sau xử lý còn 7.626 dòng train (bỏ 1 dòng trùng).
- Nhãn B: khoảng 47–50% `no`, phần còn lại chia gần đều explicit / implicit.
- Bình luận ngắn, trung vị 15–17 từ. Mỗi video có trung vị 11–12 bình luận.
- Các cột: `yt_title`, `yt_description`, `yt_comment`, nhãn A `stereotype`, nhãn B `hate_speech`, nhãn C `target`.

**4 đặc điểm rút ra từ EDA (kèm hệ quả):**

1. **Ngữ cảnh video quyết định nhiều.** Chỉ biết video đã đoán được macro-F1 0,48–0,52. Video giải thích 23–34% phương sai nhãn (η²).
   → Chia fold theo video. Thử đưa title vào input.
2. **Implicit không lộ qua từ ngữ.**
   → Cần model hiểu nghĩa câu; TF-IDF chỉ làm baseline.
3. **FA không có dữ liệu train.**
   → Cần encoder đa ngôn ngữ có tiếng Ba Tư trong dữ liệu pretrain.
4. **Ba nhãn A, B, C gắn với nhau.** B = no thì C = none ở 100% dòng. Cramér's V giữa A và B là 0,49–0,53.

**Tự gán nhãn 30 câu, so với nhãn gốc** (lượt 1 chỉ đọc bình luận, lượt 2 đọc thêm title + mô tả):
- Nhãn A: κ tăng từ 0,49 lên 0,86.
- Nhãn B: κ tăng từ 0,40 lên 0,75.

## 3. Repo

- GitHub (public): https://github.com/ZaKhimNe/ie403-dulieutruyenthongxh
- Thư mục trên máy: `C:\Users\GIGA\VisualStudio2022Projects\job\hien_tai\ie203-khaithacdulieutruyenthong`

Cấu trúc:

```
data/folds.csv                 5 fold theo video (seed 83, sklearn 1.8.0) — KHÔNG sửa
data/processed/                train.csv, fa_dev.csv, label_maps.json (gitignore)
notebooks/01_eda, 02_chuan_bi_du_lieu, 03_train_colab (Colab T4, chỉ sửa mục 4 Cấu hình)
src/data.py, metrics.py (giống script BTC), baseline_tfidf.py (E0),
    train_transformer.py (E1–E4), summarize.py (gom bảng ± std),
    analyze_results.py (phân tích chương 6, thêm 29/11)
results/runs/*.json, results/preds/*.csv (ID + nhãn dự đoán, được commit)
```

**Nhãn:** no = 0, yes_implicit = 1, yes_explicit = 2.

**Cấu hình mặc định:** xlm-roberta-large, context none, train EN+IT+NL, max_len 256, lr 1e-5, 4 epoch, batch 8 × grad_accum 2, warmup 0,1, fp16, seed 42/43/44.

**Luật thí nghiệm:**
- Mỗi thí nghiệm chỉ đổi 1 thứ.
- Sàng lọc trên fold 0,1; cấu hình thắng mới chạy đủ 5 fold.
- Giữ thay đổi khi tăng hơn 1 độ lệch chuẩn.
- FA chỉ để xem, không dùng để chọn cấu hình.

**Cách nộp kết quả:** thành viên share thư mục Drive `IE403_results` cho Khiêm, bỏ qua mục 8 của notebook (chưa có quyền push). Khiêm gom về `results/`, rồi chạy `python src/summarize.py --md results/summary.md`.

**Còn thiếu:** `train_transformer.py` chưa có chế độ train toàn bộ dữ liệu + dự đoán tập test (cần cho lần nộp tháng 1). Preds hiện chỉ lưu nhãn, chưa lưu xác suất (cần nếu muốn ensemble).

## 4. Phân công đã giao (bản song song, 26/11)

- **Thơ:**
  - XLM-R large × 3 kiểu input (none / ctx_title / ctx_title_desc), fold 0,1 → 18 run.
  - Nếu XLM-R thắng: chạy thêm fold 2,3,4.
- **Vy:**
  - mDeBERTa-v3-base × 3 kiểu input → 18 run. Gặp NaN thì tắt FP16.
  - Nếu mDeBERTa thắng: chạy thêm fold 2,3,4.
- **Vân:**
  - E4 trên Colab: XLM-R, train chỉ EN / chỉ IT / chỉ NL → 18 run.
  - TF-IDF có ngữ cảnh.
  - Phân tích lỗi E0 và cấu hình thắng.
  - Bảng, biểu đồ cho slide.
- **Chung cho cả nhóm:**
  - Trước khi chạy: nhắn nhóm 1 câu dự đoán kết quả.
  - Khi báo cáo: gửi ảnh bảng mục 7 + nhận xét viết bằng lời của mình.
  - File phân tích lỗi có bình luận thật: không đưa lên GitHub.

**Trạng thái:** đã chạy xong 54 run (fold 0,1 × 3 seed). Nhóm quyết định dùng làm **số liệu sơ bộ**, không chạy đủ 5 fold.

## 5. Kết quả (fold 0,1; trung bình ± độ lệch chuẩn qua 6 run)

| Cấu hình | Macro-F1 | FA | F1 no | F1 explicit | F1 implicit |
|---|---|---|---|---|---|
| XLM-R + title + desc | 0,583 ± 0,013 | 0,542 | 0,758 | 0,612 | 0,380 |
| XLM-R + title | 0,583 ± 0,019 | 0,580 | 0,769 | 0,601 | 0,378 |
| XLM-R, chỉ comment | 0,576 ± 0,053 (bỏ run sập: **0,596 ± 0,019**) | 0,553 | 0,753 | 0,589 | 0,386 |
| mDeBERTa, chỉ comment | 0,546 ± 0,021 | 0,492 | 0,726 | 0,567 | 0,344 |
| mDeBERTa + desc | 0,536 ± 0,027 | 0,455 | 0,738 | 0,547 | 0,323 |
| mDeBERTa + title | 0,534 ± 0,021 | 0,481 | 0,730 | 0,539 | 0,333 |
| TF-IDF E0 (fold 0,1) | 0,524 ± 0,017 | 0,248 | 0,699 | 0,497 | 0,377 |
| TF-IDF E0 (5 fold) | 0,533 ± 0,013 | 0,255 | | | |
| BTC Qwen2.5-7B zero-shot | EN 0,442 · IT 0,503 · NL 0,452 | 0,422 | | | |

**E4 (XLM-R, chỉ comment)** — macro-F1 theo ngôn ngữ chấm:

| Train | EN | IT | NL | FA |
|---|---|---|---|---|
| EN, IT, NL | 0,588 | 0,572 | 0,559 | 0,553 |
| chỉ EN | 0,480 | 0,455 | 0,471 | 0,458 |
| chỉ NL | 0,375 | 0,396 | 0,413 | 0,364 |
| chỉ IT | 0,300 | 0,393 | 0,339 | 0,344 |

E4 chưa học đủ: loss cuối khoảng 0,82–0,89, nhiều run quanh 1,05 (gần ln 3 = 1,10, tức mức đoán ngẫu nhiên). 3/18 run chỉ đoán 1 lớp. Vì vậy chưa kết luận được.

**Độ ổn định và thời gian:**
- 1 run XLM-R bị sập: fold 0, seed 44, chỉ comment — macro-F1 0,47, loss cuối 0,89.
- Loss cuối: XLM-R 0,55–0,67, mDeBERTa khoảng 0,67. Có dấu hiệu model chưa học hết.
- Thời gian mỗi run trên T4: XLM-R 14–19 phút, mDeBERTa 9–12 phút, E4 4–6 phút.
- Run của Thơ bị ghi MEMBER = unknown.

## 6. Phân tích sâu (script `src/analysis/analyze_results.py`, bảng trong `results/analysis/`)

**Phát hiện chính:** model đoán theo chủ đề video nhiều hơn là hiểu từng bình luận.

1. **Ngữ cảnh không tăng điểm** (so ghép cặp theo fold, seed).
   - XLM-R thêm title: +0,007 ± 0,051, thắng 2/6 run. Bỏ run sập: −0,012 ± 0,021, thắng 1/5.
   - mDeBERTa thêm title: −0,012; thêm title + desc: −0,010.
   - Thêm desc so với chỉ title: +0,0005.
   - Bình luận 1–5 từ: +0,031 ± 0,080; bỏ run sập chỉ còn +0,003. **Giả thuyết "bình luận ngắn cần ngữ cảnh" chưa được xác nhận.**
   - Lợi ích duy nhất: ổn định hơn. 12 run có ngữ cảnh không run nào sập, độ lệch chuẩn giảm từ 0,053 xuống 0,013–0,019.
2. **Model dựa vào chủ đề video.** 53,3% bình luận có nhãn trùng nhãn đa số của các bình luận khác cùng video (leave-one-out).

   | Cấu hình | Đúng khi theo đa số video | Đúng khi ngược đa số video |
   |---|---|---|
   | TF-IDF | 65,1% | 46,8% |
   | XLM-R, chỉ comment | 75,2% | 50,6% |
   | XLM-R + title | 77,1% | 50,1% |
   | XLM-R + title + desc | 75,8% | 50,1% |

   Ở cấp video (168 video có ≥ 5 bình luận), độ chính xác tương quan Spearman −0,62 với tỉ lệ hate, −0,56 với tỉ lệ implicit, +0,55 với độ đồng nhất nhãn trong video.
3. **Implicit bị nhầm thành `no` nhiều nhất.** Với XLM-R + title:
   - Implicit: đúng 31,7%, bị đoán `no` 42,1%, bị đoán explicit 26,2%.
   - Explicit bị đoán `no` 24,7%.
   - Lớp `no` đúng 84,2% (TF-IDF chỉ 69,4%).
   - Đọc tay các câu implicit bị sai, có 5 kiểu: mỉa mai; ủng hộ đàn áp mà phải biết sự kiện trong video mới hiểu; đóng khung "ưu tiên sai"; câu hỏi tu từ; ranh giới nhãn mơ hồ (có câu chửi rõ nhưng gán implicit).
4. **Định kiến làm model báo nhầm.** Tỉ lệ XLM-R + title đoán là hate:

   | Nhóm | Tỉ lệ đoán hate | TF-IDF |
   |---|---|---|
   | `no` + có định kiến (193 câu) | 26,8% | 39,4% |
   | `no`, không định kiến (1.286 câu) | 14,2% | 29,3% |
   | Hate + có định kiến | 69,8% | |
   | Hate, không định kiến | 63,0% | |

   → Căn cứ để làm E3 (train chung nhãn A và B).
5. **TF-IDF và XLM-R sai ở những chỗ khác nhau.** So từng câu trên 3.051 bình luận, XLM-R lấy đa số 3 seed:
   - Cả hai đúng 1.398, chỉ XLM-R đúng 589, chỉ TF-IDF đúng 326, cả hai sai 738.
   - Với lớp implicit (736 câu): chỉ TF-IDF đúng 149, chỉ XLM-R đúng 101. **48% implicit bị cả hai đoán sai.**
   - XLM-R thắng chủ yếu ở lớp `no`: 298 so với 64.
6. **FA:** TF-IDF đoán implicit cho 69–85% câu, gần như dự đoán hằng số. XLM-R giữ được cấu trúc nhầm lẫn giống EN/IT/NL. Thêm title làm độ phủ implicit trên FA tăng từ 42% lên 52% (chỉ 100 dòng nên dao động mạnh).

**Cấu hình chọn (đợt 1):** XLM-R large, chỉ comment, 4 epoch. **Đợt 2 thay bằng 8 epoch** (xem mục 10).

**Báo cáo đã viết (Claude Docs):**
- Báo cáo thực nghiệm và phân tích kết quả: https://claude.ai/artifact/NM5JDBFmEJ2ayqCfD3YTs6
- Research SOTA và kế hoạch mở rộng (mới viết xong mục 1): https://claude.ai/artifact/VcFsuV38jSs3aBPQpqyaia

## 7. Research SOTA và đối chiếu

| Phát hiện của nhóm | Bài liên quan | Ý dùng được |
|---|---|---|
| Thêm title không tăng điểm | Pavlopoulos và cộng sự, ACL 2020, "Toxicity Detection: Does Context Really Matter?"; Bourgeade và cộng sự, LREC-COLING 2024 | Ngữ cảnh làm người gán nhãn đổi ý nhưng không có bằng chứng giúp model. Ghép nối thẳng có giới hạn. Kết quả của nhóm khớp với bài này. |
| Implicit cần kiến thức sự kiện | Brook và Markov, arXiv 2510.15685 (2025) | Dùng LLM sinh đoạn bối cảnh rồi đưa vào input; tăng tối đa 3 điểm F1 (Latent Hatred); ghép embedding cho kết quả tốt nhất. |
| Implicit yếu nhất | Latent Hatred (ElSherief và cộng sự, EMNLP 2021); FAID (arXiv 2608.27462) | Bảng phân loại 6 kiểu implicit: grievance, incitement, inferiority, irony, stereotypes, threatening. FAID chia implicit theo lượng thông tin cần: Shallow / Targeted / Context-Dependent. |
| Implicit bị nhầm thành `no` | LAHN (Kim và cộng sự, ACL Findings 2024) | Học tương phản với mẫu âm khó (cặp câu giống nhau nhưng khác nhãn). |
| Định kiến gây báo nhầm | Ramponi và Tonelli, NAACL 2022; Kennedy và cộng sự, ACL 2020; Dixon và cộng sự, 2018 | Thiên lệch theo từ chỉ danh tính. Đo bằng tỉ lệ báo nhầm (FPR) trên câu có các từ này. |
| Nhãn mơ hồ, κ 0,75 | Dataset Cartography (Swayamdipta và cộng sự, EMNLP 2020) | Dùng xác suất qua các epoch để chia mẫu thành dễ / mơ hồ / khó; vùng khó thường là nhãn sai. |
| XLM-R hơn mDeBERTa | MasonTigers (LT-EDI 2024); hệ thống SemEval 2026 Task 9 (arXiv 2605.06231) | Các đội mạnh đều ensemble XLM-R + mDeBERTa. |
| Hướng chưa thử | Cheremetiev và cộng sự, arXiv 2508.20750 (2025) | Chỉ cần fine-tune embedding gốc LLM (Stella, NV-Embed, E5) đã đạt SOTA cho implicit hate. |

Các bài tham khảo cũ: HODI (EVALITA 2023: TF-IDF 0,669 → top 0,811), EDOS (SemEval 2023 Task 10), StereoHoax, HODIAT, AmpleHate.

## 8. Kế hoạch mở rộng (đề xuất, chưa giao)

**Phần dữ liệu** — áp từ bài báo, đúng trọng tâm "khai thác" của môn:
- D1. Gán nhãn tay 150 câu implicit theo 6 kiểu Latent Hatred và 3 mức FAID. Sau đó đo độ chính xác của model theo từng kiểu (dùng preds đã có).
- D2. Gán nhãn "câu này có cần ngữ cảnh video không" cho khoảng 150 câu, rồi đo mức tăng do title trên tập "cần ngữ cảnh". Mục tiêu: giải thích vì sao E2 không tăng điểm.
- D3. Thiên lệch từ chỉ danh tính: FPR trên câu `no` có chứa gay / trans / lesbian / LGBT (và từ tương ứng ở IT, NL), so với câu không chứa.
- D4. Dataset cartography: sửa script để lưu xác suất nhãn đúng sau mỗi epoch → vẽ bản đồ dễ / mơ hồ / khó, đối chiếu với vùng nhãn mơ hồ trong bài tự gán nhãn.
- D5. Khai phá chủ đề video (gom cụm title bằng BERTopic hoặc embedding) → tỉ lệ hate, implicit và F1 của model theo chủ đề. Đây là phần mang tính social media mining.

**Phần model** — chạy được trên T4:
- M1. Tăng lên 8 epoch. Làm trước, vì loss hiện còn cao.
- M2. Ngữ cảnh do LLM sinh: viết 2–3 câu bối cảnh cho mỗi video (khoảng 560 lần gọi), đưa vào input. Nhắm thẳng phát hiện 6.3.
- M3. E3: train chung nhãn A với B (từ phát hiện 6.4).
- M4. Ensemble seed / backbone. Cần sửa script để lưu xác suất.
- M5. Học tương phản kiểu LAHN, chọn mẫu âm khó là câu cùng video nhưng khác nhãn.
- M6. Fine-tune embedding gốc LLM (ví dụ multilingual-e5-large-instruct).

**Thứ tự đề xuất:** M1 → M2, M3, M4 → (M5, M6 nếu còn thời gian). D1–D3 và D5 dùng preds sẵn có, làm song song được ngay.

## 9. Việc còn mở

- Hạn nộp đồ án IE403: chưa rõ.
- Thêm chế độ train toàn bộ dữ liệu + dự đoán tập test vào `train_transformer.py` trước 10/1/2027.
- Lưu xác suất dự đoán (để ensemble, D4).
- Chuyển kế hoạch mục 8 thành thẻ giao việc cho Thơ, Vy, Vân.

## 10. Kết quả đợt 2 (19/12/2026)

Nguồn: 3 file zip của Thơ, Vy, Vân. Các con số đã được kiểm tra lại bằng `runs/*.json`.

**Cấu hình chính mới: XLM-R large, 8 epoch, chỉ comment (E1x8).**

| Cấu hình (fold 0,1 × 3 seed) | Macro-F1 | F1 implicit | FA | Loss cuối | Run sập | So với E1x8 |
|---|---|---|---|---|---|---|
| XLM-R 4 epoch (E1) | 0,576 ± 0,053 | 0,386 | 0,553 | 0,67 | 1/6 | – |
| **XLM-R 8 epoch (E1x8)** | **0,597 ± 0,010** | **0,439** | **0,595** | 0,27 | 0/6 | mốc |
| + train chung nhãn A (M3x8) | 0,605 ± 0,014 | 0,439 | – | – | 0/6 | +0,008 ± 0,011, thắng 4/6 cặp → chưa giữ |
| + trọng số lớp (E5) | 0,520 ± 0,153 | 0,352 | – | – | 1/6 | −0,077 → bỏ |
| Ensemble TF-IDF + XLM-R, w = 0,5 | khoảng 0,615 | 0,457 | – | – | – | +0,013 (2 fold) → hứa hẹn |
| Chỉnh ngưỡng implicit | 0,601 | 0,459 | – | – | – | macro-F1 không tăng → không dùng |

Các biến thể TF-IDF (5 fold), không biến thể nào vượt 1 độ lệch chuẩn so với E0 (0,533):

| Biến thể | Macro-F1 |
|---|---|
| emoji → chữ | 0,534 |
| + title | 0,523 |
| + title + mô tả | 0,529 |
| nhân đôi câu implicit | 0,529 |

M3 không làm giảm báo nhầm ở câu `no` có định kiến (0,357, so với 0,342 của E1x8).

**Phân tích dữ liệu đợt 2:**
- **Nhãn tụ theo video (Vy, hoán vị 1.000 lần):** p = 0,001 ở cả 3 ngôn ngữ. Mức chênh so với khi xáo: IT +12,6 điểm %, NL +7,8, EN +5,9.
  - Mọi model giảm 6–12 điểm macro-F1 ở câu ngược đa số video. Ví dụ XLM-R 8 epoch: 0,599 → 0,529.
- **Từ đặc trưng (Vy, log-odds Monroe 2008):**
  - Explicit có từ vựng riêng (tôn giáo, bệnh lý hoá).
  - Từ đặc trưng của implicit chủ yếu là từ chủ đề video.
  - Câu implicit bị cả hai model bỏ sót không khác câu đoán đúng về từ vựng: 0/20 từ có ý nghĩa thống kê.
- **Kiểu implicit (Vân, 100 câu EN), recall của XLM-R:**
  - irony 63%, white grievance 63%, incitement 56%, stereotypes 32%, inferiority 27%, threat 0/7.
  - Theo FAID: shallow 30%, context 54%.
- **Câu cần ngữ cảnh (Vân, 80 câu):**
  - 21/80 câu (26%) cần ngữ cảnh. Câu ngắn cần nhiều hơn: 35% so với 17,5% (p = 0,13).
  - Ở nhóm cần ngữ cảnh, title giúp XLM-R đúng từ 10 lên 14 câu (p = 0,22).
- **Chủ đề (Thơ, BERTopic, 19 chủ đề + nhóm ngoại lai), chủ đề kém nhất:**
  - cảnh sát NL 0,443; VĐV chuyển giới / Trump 0,461; Hungary / EU 0,489; Giáo hội 0,524.
  - Leave-topic-out mới làm 1/20 chủ đề (0,478).
- **Data map (Thơ):** 5.378 câu dễ, 1.931 trung bình, 317 khó. Đọc tay 30 câu khó nhất: 13 nghi nhãn sai, 10 mơ hồ hoặc cần ngữ cảnh, 4 ở ranh giới explicit/implicit.
- **Thiên lệch danh tính (Thơ, subgroup AUC / BPSN / BNSP):** thấp nhất là BNSP của nhóm "lgbt" (0,74); IT có subgroup AUC 0,67. M3 không cải thiện.

**Lưu ý dữ liệu:**
- Các file có bình luận thật không được commit: `datamap/hard_to_learn_30_noted.csv`, `D1_kieu_implicit.xlsx`, `D2_can_ngu_canh.xlsx`, và có thể cả `topics/comment_topics.csv`.
- Thiếu file run gốc của E5 và M3x8 (hiện chỉ có bảng tổng hợp).
- E1/E2 vẫn ghi MEMBER = unknown.

## 11. Research đợt 2 (20/12) — gợi ý thí nghiệm

- **Cho báo cáo môn:** chuỗi "chứng minh đường tắt theo video → can thiệp → đo lại trên nhóm khó nhất".
  - Trừ video prior: logit_full − α·logit_topic.
  - JTT hoặc Group DRO, với nhóm = (nhãn đa số video × nhãn comment).
  - Thêm ICC theo video và Integrated Gradients.
- **Cho SemEval:**
  - Chỉnh bias logit theo từng ngôn ngữ cộng ensemble (đội hạng 2 SemEval-2026 Task 9 tăng +2–4% F1 nhờ chỉnh ngưỡng).
  - Fine-tune multilingual-e5-large (Cheremetiev và cộng sự, 2025).
  - Dữ liệu tiếng Ba Tư PHATE / ParsHate cho FA (cần kiểm tra license).
  - Train trên toàn bộ dữ liệu.
- **Không ưu tiên:**
  - QLoRA 7–8B: trên HODIAT, LLaMA3 fine-tune 0,79 < XLM-T 0,82.
  - Ghép ngữ cảnh dài vào input: chỉ late fusion (Embed & Concat) mới tăng 2–3 điểm.
  - Lọc bỏ câu khó theo data map: nên dùng soft label thay vì xoá.

## 12. Trạng thái và tài liệu

- **Đủ cho báo cáo môn học.** Còn thiếu (thuộc phần SemEval): chạy đủ 5 fold, train toàn bộ dữ liệu, dự đoán test (10/1/2027), system paper (2/2027), slide.
- **Báo cáo phân tích (Claude Docs, đã cập nhật đợt 2 kèm sơ đồ luồng 34 hạng mục):** https://claude.ai/artifact/NM5JDBFmEJ2ayqCfD3YTs6
- **Research SOTA:** https://claude.ai/artifact/VcFsuV38jSs3aBPQpqyaia
