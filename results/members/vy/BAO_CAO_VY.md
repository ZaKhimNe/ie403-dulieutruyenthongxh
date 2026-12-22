# IE403 – Subtask B · Phần việc của Vy

**Nội dung:** nhãn theo video, 30 câu chung, từ đặc trưng, các hàng TF-IDF, chỉnh ngưỡng, ensemble, chấm theo tập con.

**Dữ liệu dùng:**
- `data/processed/train.csv` (EN 2.989, IT 2.399, NL 2.238 bình luận) và `data/folds.csv` (5 fold chia theo video, không sửa).
- Dự đoán XLM-R: lần chạy **E1x8 của Thơ** (`xlm-roberta-large`, chỉ comment, 8 epoch, fold 0 và 1, seed 42/43/44). "Đa số 3 seed" = nhãn được ít nhất 2 seed chọn.
- Chủ đề video (D5): `results/topics/video_topics.csv` của Thơ (BERTopic). Chủ đề −1 là nhóm ngoại lai.
- Chỉ dùng trong Đ2, vì Đ2 chấm mọi cấu hình đã có preds (đều fold 0, 1 và seed 42/43/44): E5 của Vân (XLM-R chỉ comment, 8 epoch, bật trọng số lớp), E1 (XLM-R chỉ comment, 4 epoch), E2 (XLM-R + title; XLM-R + title + desc, 4 epoch) và E4 của Vân (XLM-R train riêng EN, IT, NL).

**Nguyên tắc:** các bảng và hình chỉ chứa ID, nhãn, số liệu hoặc từ đơn lẻ, không chứa câu bình luận.

---

## Giai đoạn A

### A1. Nhãn B có tụ theo video không?

**Cách làm** (`src/analysis/vy_video_labels.py`):
- Với từng ngôn ngữ, đo tỉ lệ cặp bình luận cùng video có cùng nhãn B: Σ_video Σ_nhãn C(n_vk, 2) / Σ_video C(n_v, 2).
- Xáo nhãn B 1.000 lần trong cùng ngôn ngữ, giữ nguyên video của từng bình luận.
- p = (1 + số lần xáo ≥ thật) / 1.001.

| Ngôn ngữ | Tỉ lệ thật | Trung bình khi xáo | p |
|---|---|---|---|
| EN | 0,421 | 0,362 | 0,001 |
| IT | **0,493** | 0,367 | 0,001 |
| NL | 0,456 | 0,378 | 0,001 |

![A1](figures/A1_nhan_theo_video.png)

**Nhận xét.**
- Cả 3 ngôn ngữ đều có nhãn tụ theo video: không lần xáo nào đạt tới tỉ lệ thật (p = 0,001, mức nhỏ nhất có thể với 1.000 lần xáo).
- **IT tụ mạnh nhất**, cao hơn khi xáo 12,6 điểm phần trăm (NL 7,8; EN 5,9).
- Hệ quả: chia fold theo video là bắt buộc. Một model có thể đạt điểm khá chỉ nhờ học "giọng chung" của video. Giả thuyết này được kiểm tra ở Đ2 (câu ngược đa số video).

### A2. 30 câu chung

**Chọn câu:** 30 câu EN có nhãn `yes_implicit` đầu tiên theo thứ tự dòng trong `train.csv`, thuộc phần val của fold 0. Danh sách ID ở `tables/A2_30cau_chung_ids.csv`.

**Gán nhãn:** mỗi câu 1 kiểu Latent Hatred (6 kiểu và "khác") và 1 nhóm FAID (shallow, targeted, context). Nhãn đã gán ở `tables/A2_nhan_Vy.csv`, chỉ có ID và nhãn.

| Kiểu Latent Hatred | Số câu | | Nhóm FAID | Số câu |
|---|---|---|---|---|
| stereotypes | 7 | | context | 17 |
| incitement | 5 | | shallow | 8 |
| irony | 4 | | targeted | 5 |
| white_grievance | 4 | | | |
| inferiority | 4 | | | |
| threatening | 3 | | | |
| khác | 3 | | | |

**Nhận xét.**
- 17/30 câu (57%) thuộc nhóm *context*: phải đọc tiêu đề hoặc mô tả video mới thấy ý thù ghét.
- 3/30 câu (10%) không khớp kiểu nào trong 6 kiểu. Bài gốc của ElSherief chỉ có 1,2% câu "other".

### A3. Từ đặc trưng (log-odds có prior Dirichlet)

**Cách làm** (`src/analysis/vy_logodds.py`, theo Monroe et al. 2008, phương trình 16, 22, 23):
- Làm riêng EN, IT, NL. Tách từ là chuỗi chữ cái ≥ 2 ký tự, viết thường. Chỉ giữ từ có tổng số đếm ≥ 3.
- Prior thông tin: α_w = số lần từ w xuất hiện trong toàn bộ bình luận cùng ngôn ngữ.
- Thước đo z = δ̂/σ̂. Mỗi phía lấy top 20 theo z. |z| > 1,96 được đánh dấu là có ý nghĩa (cột `co_y_nghia`).

**3 cặp:**
1. explicit với no;
2. implicit với no;
3. implicit mà **cả** TF-IDF (out-of-fold) **và** XLM-R (đa số 3 seed) đều đoán sai, với implicit mà **cả hai** đều đoán đúng.
   - XLM-R chỉ có fold 0 và 1, nên cặp này xét EN 308, IT 233, NL 195 câu implicit.
   - Trong đó số câu bị cả hai đoán sai / đoán đúng: EN 118/69, IT 96/61, NL 96/35.

Bảng đầy đủ: `tables/A3_logodds_{EN,IT,NL}.md`; hình: `figures/A3_logodds_*.png`.

Top 10 từ mỗi phía; con số trong ngoặc là số từ có |z| > 1,96 trong top 20.

| Cặp | EN | IT | NL |
|---|---|---|---|
| explicit | woman, god, man, your, abomination, will, sin, disgusting, repent, women (20) | fate, vi, uomo, pagliacci, ma, siete, natura, andate, pride, maschio (16) | man, vrouw, een, met, kinderen, onzin, zieke, woke, uw, mannen (10) |
| no (so với explicit) | love, me, people, comments, was, bisexual, much, beautiful, lot, hate (7) | auguro, tanta, purtroppo, vita, genitori, persona, felice, omofobi, amore, ignoranza (6) | heel, ik, veel, respect, knap, super, hem, hij, durft, kast (18) |
| implicit | hungary, mustang, ford, club, sports, you, allah, chevy, woke, will (11) | ma, carnevale, sinistra, andate, tv, vi, propaganda, fare, un, al (11) | de, door, sjors, onzin, strot, media, hun, man, kinderfilm, wil (3) |
| no (so với implicit) | love, comments, people, gay, lgbt, me, beautiful, she, brave, hate (4) | persone, genitori, omofobi, auguro, tanta, persona, forza, purtroppo, ignoranza, commenti (2) | heel, super, veel, knap, respect, vind, durft, hij, ik, jongen (5) |
| implicit bị cả hai đoán sai | gayness, since, priest, couples, homophobia, wake, line, mother, church, lies (0) | coglioni, sgarbi, lesbo, vergogno, capelli, mica, pensiero, sbagliato, pd, agli (0) | verklaard, ikke, hand, war, gelijk, vrij, noemen, zieke, duidelijk, gek (0) |
| implicit cả hai đoán đúng | president, eve, the, poland, ideology, and, russia, you, to, based (0) | andava, di, la, ok, milano, tv, musulmani, uomini, si, bisogno (0) | aandacht, het, is, veel, een, ik, er, je, geven, te (0) |

**Từ chỉ gặp ở explicit** (≥ 5 lần ở explicit, 0 lần ở no và implicit; `tables/A3_chi_o_explicit.md`):
- **EN:** perverted, burn, seed, transwoman, destroyed, yall, doctors, delusion, perversion, practices
- **IT:** perversione, depravati, culo, pisello, buffoni, abominio, carri
- **NL:** indoctrinatie, gestoorde, pakken, eruit, foto, pedofielen, lelijk, duivels, psychische, hersenen

**Nhận xét.**
- **Explicit có từ vựng riêng rất rõ:**
  - ở EN cả 20/20 từ đều có ý nghĩa thống kê;
  - nhóm từ chính là tôn giáo (god, sin, abomination, repent) và bệnh lý hoá (perversion, delusion, zieke, psychische);
  - có thêm từ lăng mạ (pagliacci, buffoni, gestoorde).
- **Implicit gần như không có từ thù ghét riêng.** Từ đặc trưng của implicit chủ yếu là **từ chủ đề của video**: chính trị (hungary, sinistra, propaganda, media), xe hơi (mustang, ford, chevy), lễ hội (carnevale). Nhãn implicit gắn với chủ đề video, khớp với A1. Model dễ học chủ đề thay vì học ý thù ghét.
- **Phía `no`** là từ ủng hộ và chống kỳ thị (love, brave, respect, omofobi). Một model dựa vào từ sẽ dễ coi câu có "gay, lgbt" là vô hại.
- **Cặp 3 không có từ nào có ý nghĩa thống kê** (0/20 ở cả 3 ngôn ngữ). Câu implicit bị cả hai model bỏ sót **không khác câu được đoán đúng về từ vựng**. Các từ ở hàng "bị đoán sai" (priest, church, mother, couples, lesbo, zieke) chỉ là gợi ý, không đủ để kết luận. Cái khó nằm ở hàm ý và ngữ cảnh.

### A4. Các hàng TF-IDF (mỗi hàng đổi 1 thứ so với baseline, 5 fold)

**Sửa `src/baseline_tfidf.py`:**
- Ghi thêm `results/probs/<run_id>.csv` với cột `StereoQueerEval_id, p_no, p_implicit, p_explicit`, cùng định dạng file của Thơ.
- Thêm tuỳ chọn `--demojize` (`emoji.demojize`), `--normalize` (bỏ ký tự che giữa các chữ cái, rút ký tự lặp ≥ 3 về 2), `--class_weight` và `--dup_implicit`. Tên biến thể được ghép vào tên model.
- Baseline chạy lại cho ra **đúng bằng** E0 của Khiêm (fold 0: 0,5125), nên phần sửa không làm đổi baseline.

**EDA chữ bị che** (`tables/A4_eda_chu_bi_che.md`): 0,88% bình luận có chữ bị che (EN 1,30%, IT 0,88%, NL 0,31%). Mức này **dưới 2%, nên bỏ hàng chuẩn hoá** theo đúng giao việc.

| Hàng | macro-F1 (TB ± SD, 5 fold) | F1 implicit (TB ± SD) | Chênh macro-F1 | Chênh F1 implicit | Tăng > 1 SD? |
|---|---|---|---|---|---|
| baseline (E0) | 0,5333 ± 0,0134 | 0,3892 ± 0,0210 | – | – | – |
| title | 0,5234 ± 0,0251 | 0,3658 ± 0,0221 | −0,0099 | −0,0234 | không |
| title + desc | 0,5294 ± 0,0223 | 0,3654 ± 0,0401 | −0,0039 | −0,0238 | không |
| emoji → chữ | 0,5335 ± 0,0121 | 0,3926 ± 0,0146 | +0,0002 | +0,0034 | không |
| chuẩn hoá chữ bị che, ký tự kéo dài | *bỏ (0,88% < 2%)* | | | | |
| class_weight="balanced" | = baseline | = baseline | 0 | 0 | không |
| nhân đôi câu implicit | 0,5285 ± 0,0168 | 0,3507 ± 0,0263 | −0,0048 | −0,0385 | không |

> Hàng class_weight="balanced" trùng hệt baseline, vì E0 (`baseline_tfidf.py`) đã dùng sẵn `LogisticRegression(class_weight="balanced")`.

![A4](figures/A4_tfidf_hang.png)

**Nhận xét.**
- **Không hàng nào tăng quá 1 SD so với baseline**, ở cả macro-F1 lẫn F1 implicit.
- Emoji → chữ gần như không đổi, vì n-gram ký tự 2–5 vốn đã thấy được emoji.
- Thêm title hoặc title + desc làm **giảm** F1 implicit khoảng 0,023. TF-IDF học từ trong tiêu đề, tức học nhận diện video. Fold lại chia theo video nên cách này không tổng quát được (khớp A1; xem thêm Đ2).
- Nhân đôi implicit trên nền đã `balanced` là cân bằng hai lần: model đoán implicit nhiều hơn nhưng kém chính xác hơn, nên F1 implicit giảm 0,039.

---

## Giai đoạn B

### M0. Chỉnh ngưỡng

**Cách làm** (`src/analysis/vy_phase_b.py`):
- Cộng hằng số c vào p_implicit rồi lấy argmax. Lưới c từ −0,50 đến 0,50, bước 0,01.
- Chọn c theo macro-F1 (thước đo chính thức) ở fold 0 rồi áp sang fold 1, và ngược lại.
- Bảng ghi trung bình của 2 chiều; chi tiết ở `tables/B_M0_chinh_nguong.md`.

| Model | c chọn (TB) | macro-F1 trước → sau | F1 implicit trước → sau |
|---|---|---|---|
| TF-IDF baseline | 0,06 | 0,5243 → 0,5213 (−0,003) | 0,3772 → 0,3981 (**+0,021**) |
| XLM-R 8 epoch (TB xác suất 3 seed) | 0,155 | 0,6022 → 0,6014 (−0,001) | 0,4444 → 0,4591 (**+0,015**) |

### M4. Ensemble TF-IDF + XLM-R

**Cách làm:**
- p = w·p_TFIDF + (1−w)·p_XLMR. Lưới w từ 0 đến 1, bước 0,05.
- Chọn w theo macro-F1 ở một fold rồi chấm ở fold còn lại, như M0. Chi tiết ở `tables/B_M4_ensemble.md`.

| Chọn w ở → chấm ở | w | macro-F1: XLM-R → ensemble | F1 implicit: XLM-R → ensemble | F1 implicit của TF-IDF |
|---|---|---|---|---|
| fold 0 → fold 1 | 0,50 | 0,6010 → 0,6158 | 0,4432 → 0,4584 (+0,015) | 0,4016 |
| fold 1 → fold 0 | 0,50 | 0,6033 → 0,6143 | 0,4457 → 0,4561 (+0,010) | 0,3528 |

**Nhận xét M0 và M4.**
- Chỉnh ngưỡng tăng F1 implicit 1,5–2,1 điểm nhưng không tăng macro-F1, vì phần lợi ở implicit bị bù bằng phần mất ở hai lớp còn lại.
- Ensemble tăng F1 implicit trung bình **+0,013** và macro-F1 **+0,013** so với XLM-R một mình. Cả hai chiều đều chọn w = 0,5, nên trọng số này ổn định. TF-IDF yếu hơn XLM-R nhưng vẫn bổ sung được thông tin.
- Cả hai mức tăng đều **nhỏ (khoảng 1–2 điểm) và chỉ dựa trên 2 fold**. Chúng cùng cỡ với độ lệch chuẩn giữa các fold của baseline (0,013 với macro-F1), nên cần chạy thêm fold trước khi giữ lại.

### Đ2. Chấm theo tập con

**Cách làm:** chấm **mọi cấu hình có preds** (bảng đầy đủ `tables/B_D2_tap_con.md`, hình `figures/B_D2_tap_con.png`). Với các run nhiều seed, lấy nhãn đa số. Lần chạy E0 của Khiêm cho preds trùng hệt E0 của Vy nên chỉ tính 1 lần. Tổng cộng 13 cấu hình: 5 TF-IDF (5 fold) và 8 XLM-R (fold 0, 1). E5 (có trọng số lớp) so với E1x8, vì chỉ khác trọng số lớp. E2 chạy 4 epoch nên phải so với E1 (4 epoch), không so với E1x8.

Định nghĩa các tập con:
- **Câu ngược đa số video:** nhãn của câu khác nhãn đa số (duy nhất) của các bình luận *khác* trong cùng video. Chỉ xét video có ≥ 3 bình luận.
- **Từng chủ đề (D5):** theo `video_topics.csv` của Thơ.
- **Từng kiểu implicit (D1):** 100 câu EN `yes_implicit` (val fold 0, 1) do Vân gán kiểu. Mọi câu đều có nhãn thật implicit nên macro-F1 không có nghĩa; bảng dùng số câu bắt đúng.
- **Nhóm cần ngữ cảnh (D2):** Vân gán nhãn B cho 80 câu EN (val fold 0, 1) hai lượt: chỉ đọc comment, rồi đọc thêm title + mô tả. Câu "cần ngữ cảnh" là câu đổi nhãn giữa hai lượt: **21/80 câu** (20 câu đổi từ no sang implicit, 1 câu đổi từ implicit sang no).

**Câu ngược đa số video:**

| Cấu hình | macro-F1: tất cả → ngược đa số | Độ chính xác: tất cả → ngược đa số |
|---|---|---|
| TF-IDF baseline (5 fold) | 0,533 → 0,469 | 0,573 → 0,470 |
| TF-IDF emoji → chữ | 0,534 → 0,466 | 0,572 → 0,467 |
| TF-IDF nhân đôi implicit | 0,529 → 0,455 | 0,580 → 0,459 |
| TF-IDF title | 0,524 → **0,418** | 0,573 → 0,418 |
| TF-IDF title + desc | 0,530 → **0,410** | 0,580 → 0,411 |
| XLM-R E1x8, 8 epoch | 0,599 → 0,529 | 0,644 → 0,530 |
| XLM-R E5, 8 epoch, trọng số lớp | 0,573 → 0,505 | 0,628 → 0,508 |
| XLM-R E1, 4 epoch | 0,599 → 0,512 | 0,657 → 0,520 |
| XLM-R E2 + title, 4 epoch | 0,587 → 0,499 | 0,651 → 0,506 |
| XLM-R E2 + title + desc, 4 epoch | 0,592 → 0,494 | 0,648 → 0,500 |
| XLM-R E4, train riêng EN | 0,502 → 0,431 | 0,589 → 0,444 |
| XLM-R E4, train riêng NL | 0,408 → 0,321 | 0,558 → 0,369 |
| XLM-R E4, train riêng IT | 0,326 → 0,229 | 0,511 → 0,285 |

**Chủ đề có macro-F1 thấp nhất** (chỉ xét chủ đề có ≥ 60 câu được chấm):

| Cấu hình | Chủ đề (từ khoá) | n | macro-F1 |
|---|---|---|---|
| XLM-R E1x8 | 18 (perché, casa, cacciato, manuel) | 95 | **0,448** |
| | 2 (gay, church, pope, chiesa, francis) | 91 | 0,473 |
| | 7 (lgbt, hungary, eu, omofobe) | 65 | 0,477 |
| TF-IDF baseline | 9 (ze, en, margriet, gay) | 63 | **0,398** |
| | 5 (malika, ragazza, casa) | 391 | 0,441 |
| | 16 (radcliffe, rowling, harry potter, transgender) | 88 | 0,453 |

**Từng kiểu implicit (D1), số câu được đoán đúng là implicit:**

| Cấu hình | inferiority (n=15) | stereotypes (n=22) | threatening (n=7) | irony (n=19) | white_grievance (n=8) | incitement (n=16) | khác (n=13) | Cả 100 câu |
|---|---|---|---|---|---|---|---|---|
| TF-IDF baseline | 3 | 7 | 4 | 9 | 4 | 10 | 9 | 46 |
| TF-IDF emoji → chữ | 4 | 8 | 4 | 10 | 4 | 8 | 10 | 48 |
| TF-IDF nhân đôi implicit | 2 | 2 | 2 | 6 | 3 | 10 | 9 | 34 |
| TF-IDF title | 3 | 7 | 4 | 6 | 2 | 7 | 7 | 36 |
| TF-IDF title + desc | 4 | 5 | 3 | 5 | 2 | 11 | 5 | 35 |
| XLM-R E1x8, 8 epoch | 4 | 7 | 0 | 12 | 5 | 9 | 6 | 43 |
| XLM-R E5, 8 epoch, trọng số lớp | 3 | 8 | 2 | 9 | 3 | 5 | 5 | 35 |
| XLM-R E1, 4 epoch | 2 | 6 | 3 | 10 | 2 | 9 | 3 | 35 |
| XLM-R E2 + title, 4 epoch | 2 | 4 | 1 | 9 | 2 | 6 | 4 | 28 |
| XLM-R E2 + title + desc, 4 epoch | 4 | 5 | 2 | 9 | 2 | 6 | 3 | 31 |
| XLM-R E4, train riêng EN | 2 | 5 | 2 | 5 | 2 | 6 | 3 | 25 |
| XLM-R E4, train riêng NL | 0 | 0 | 1 | 1 | 1 | 1 | 0 | 4 |
| XLM-R E4, train riêng IT | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |

**Nhóm cần ngữ cảnh (D2), n = 21:**

| Cấu hình | Độ chính xác: tất cả → cần ngữ cảnh | macro-F1: tất cả → cần ngữ cảnh |
|---|---|---|
| TF-IDF baseline | 0,573 → 0,524 | 0,533 → 0,405 |
| TF-IDF emoji → chữ | 0,572 → 0,476 | 0,534 → 0,418 |
| TF-IDF nhân đôi implicit | 0,580 → 0,524 | 0,529 → 0,405 |
| TF-IDF title | 0,573 → 0,571 | 0,524 → 0,429 |
| TF-IDF title + desc | 0,580 → 0,381 | 0,530 → 0,317 |
| XLM-R E1x8, 8 epoch | 0,644 → 0,667 | 0,599 → 0,604 |
| XLM-R E5, 8 epoch, trọng số lớp | 0,628 → 0,524 | 0,573 → 0,473 |
| XLM-R E1, 4 epoch | 0,657 → 0,476 | 0,599 → 0,417 |
| XLM-R E2 + title, 4 epoch | 0,651 → 0,667 | 0,587 → 0,590 |
| XLM-R E2 + title + desc, 4 epoch | 0,648 → 0,381 | 0,592 → 0,318 |
| XLM-R E4, train riêng EN | 0,589 → 0,429 | 0,502 → 0,429 |
| XLM-R E4, train riêng NL | 0,558 → 0,190 | 0,408 → 0,245 |
| XLM-R E4, train riêng IT | 0,511 → 0,095 | 0,326 → 0,058 |

**Nhận xét.**
- **Mọi cấu hình đều giảm mạnh ở câu ngược đa số video.** XLM-R E1x8 giảm 7 điểm macro-F1 và 11 điểm độ chính xác; TF-IDF giảm 6 và 10 điểm. Điều này xác nhận giả thuyết ở A1: một phần điểm của model đến từ việc đoán theo "giọng chung" của video.
- **TF-IDF có thêm title giảm mạnh nhất ở tập này** (còn 0,41–0,42), vì đặc trưng tiêu đề khiến model đoán theo video nhiều hơn nữa.
- Theo chủ đề, XLM-R kém nhất ở **chủ đề 18** (video tiếng Ý về một người bị đuổi khỏi nhà) và **chủ đề 2** (Giáo hội, Giáo hoàng). Ở chủ đề 2, F1 implicit chỉ 0,31. Điều này khớp với A3: implicit dùng ngôn ngữ tôn giáo là loại khó bắt. Nhóm chủ đề kém nhất của TF-IDF là các chủ đề nhỏ (n 63–391), nên có dao động lớn.
- **Cả 5 cấu hình XLM-R train chung đều có chủ đề 2 và chủ đề 7 trong 3 chủ đề kém nhất** (xét chủ đề có ≥ 60 câu). Với XLM-R + title, chủ đề 18 thấp nhất (0,385).
- **Thêm title không giúp XLM-R nói chung:** so với E1 (cùng 4 epoch), macro-F1 từ 0,599 còn 0,587 (title) và 0,592 (title + desc); F1 implicit từ 0,410 còn 0,382 ở cả hai. Ở câu ngược đa số video, điểm cũng thấp hơn E1 (0,499 và 0,494 so với 0,512), giống xu hướng ở TF-IDF.
- **Trọng số lớp (E5) chưa cho thấy lợi ích, nhưng kết quả bị nhiễu do run hỏng:** tính chung, macro-F1 0,573 (E1x8: 0,599) và F1 implicit 0,397 (E1x8: 0,442). Tuy nhiên ở fold 1 có 2/3 run hỏng (seed 43 loss cuối 1,006; seed 44 loss 1,103 và chỉ đoán 1 lớp), nên nhãn đa số của fold này bị kéo về no. Riêng fold 0, cả 3 run đều bình thường, hai bản gần như bằng nhau: macro-F1 0,600 so với 0,598, F1 implicit 0,433 so với 0,443; ở câu ngược đa số video là 0,555 so với 0,558. Vì vậy các điểm thấp của E5 trong bảng không nên đọc là do trọng số lớp.
- **Theo kiểu implicit, khó nhất và nhất quán nhất là *inferiority* và *stereotypes*:** XLM-R E1x8 bắt đúng 4/15 và 7/22, TF-IDF baseline 3/15 và 7/22, trong khi cả 100 câu là 43 và 46. Ở cả 5 cấu hình XLM-R train chung, hai kiểu này đều không quá 4/15 và 8/22. *Threatening* không ổn định: E1x8 sai cả 7/7 câu nhưng E1 (4 epoch) đúng 3/7, TF-IDF đúng 4/7.
- **Nhóm cần ngữ cảnh làm phần lớn cấu hình kém đi, nhưng kết quả dao động mạnh:** TF-IDF baseline đúng 11/21 (macro-F1 0,533 → 0,405), XLM-R 4 epoch đúng 10/21 (0,599 → 0,417), còn XLM-R 8 epoch đúng 14/21 (0,599 → 0,604). Hai bản XLM-R cùng đọc comment mà lệch nhau 4 câu, nên chưa thể kết luận XLM-R có vượt qua được nhóm này hay không. Thêm title vào XLM-R 4 epoch: 10/21 → 14/21; thêm title + desc: 8/21. 14/21 câu nhóm này có nhãn thật implicit, nên cơ cấu nhãn khác hẳn tập chung và điểm không so trực tiếp được.
- Các tập D1, D2 chỉ có 7–22 câu, toàn tiếng Anh và do một người gán. Một câu thay đổi đã làm lệch 5–14 điểm phần trăm, nên chỉ đọc như gợi ý. E4 train riêng IT, NL gần bằng 0 ở đây vì phải đoán câu tiếng Anh khi không được học tiếng Anh.

---

## Khi báo cáo, ghi thêm

| Yêu cầu | Kết quả |
|---|---|
| Ngôn ngữ có nhãn tụ theo video mạnh nhất | **IT**: 0,493 so với 0,367 khi xáo (+12,6 điểm phần trăm, p = 0,001) |
| Từ chỉ gặp ở explicit | EN perverted, burn, delusion, perversion; IT perversione, depravati, abominio, buffoni; NL gestoorde, pedofielen, duivels, psychische |
| Từ chủ đề khiến implicit bị đoán no | Từ đặc trưng của implicit là từ chủ đề video (EN hungary, mustang, ford, chevy, sports; IT carnevale, sinistra, propaganda; NL media, kinderfilm). Câu implicit bị cả hai model bỏ sót nghiêng về từ tôn giáo, gia đình (priest, church, mother, couples) và từ lóng (lesbo, coglioni), nhưng **không từ nào có ý nghĩa thống kê**. Cái khó nằm ở hàm ý, không ở từ |
| Hàng TF-IDF nào tăng hơn 1 SD so với baseline | **Không có hàng nào** |
| Chỉnh ngưỡng và ensemble tăng F1 implicit bao nhiêu | Chỉnh ngưỡng: TF-IDF **+0,021**, XLM-R **+0,015** (macro-F1 không tăng). Ensemble: **+0,013** so với XLM-R một mình (w = 0,5; 2 fold) |
| Tập con nào model làm kém nhất | Tập con lớn và nhất quán nhất là **câu ngược đa số video**: mọi cấu hình đều giảm (XLM-R 0,599 → 0,529; TF-IDF 0,533 → 0,469). Theo chủ đề: XLM-R 8 epoch kém nhất ở chủ đề 18 (0,448) và chủ đề 2 về Giáo hội (0,473). Theo kiểu implicit: *inferiority* (XLM-R 8 epoch đúng 4/15, TF-IDF 3/15) và *stereotypes* (đều 7/22). Nhóm cần ngữ cảnh (21 câu): TF-IDF 0,533 → 0,405, XLM-R 4 epoch 0,599 → 0,417, XLM-R 8 epoch không giảm (0,604). Các tập D1, D2 nhỏ, chỉ là gợi ý |

---

## Bài đọc

### Monroe, Colaresi & Quinn (2008). *Fightin' Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political Conflict.* Political Analysis 16:372–403.
- **Vấn đề:** tìm từ phân biệt hai nhóm văn bản, ví dụ diễn văn của đảng Dân chủ và Cộng hoà. Các cách thường dùng đều lệch:
  - hiệu tần suất bị từ phổ biến (the, of) chiếm hết;
  - log-odds thô bị từ hiếm làm nhiễu;
  - tf.idf không dành cho bài toán so sánh hai nhóm.
- **Đề xuất:** mô hình đa thức với prior Dirichlet.
  - Ước lượng log-odds-ratio δ̂ (phương trình 16) và chia cho độ lệch chuẩn để ra z-score (phương trình 22). Nhờ đó từ được xếp hạng theo cả độ chênh lẫn độ chắc chắn.
  - Prior thông tin α_w = α0 · p̂_w lấy từ một kho văn bản rộng hơn (phương trình 23) co ước lượng về 0. Cách này loại được từ chức năng và từ hiếm.
  - Bài cũng nêu giới hạn: z-score không cho biết nên cắt danh sách ở đâu.
- **Áp dụng:** A3 làm đúng theo phương trình 16, 22, 23, với prior là toàn bộ bình luận cùng ngôn ngữ (giống chú thích 18 của bài), và đánh dấu |z| > 1,96. Nhờ ngưỡng này mới thấy được cặp 3 không có từ nào có ý nghĩa.

### ElSherief et al. (2021). *Latent Hatred: A Benchmark for Understanding Implicit Hate Speech.* EMNLP 2021.
- **Định nghĩa implicit:** dùng ngôn ngữ mã hoá hoặc gián tiếp (mỉa mai, ẩn dụ, nói vòng) để hạ thấp một nhóm được bảo vệ hoặc truyền định kiến về nhóm đó.
- **6 kiểu implicit:**
  - *white grievance*: than phiền về "đặc quyền" của thiểu số, coi nhóm đa số là nạn nhân;
  - *incitement to violence*: phô trương sức mạnh, đoàn kết của nhóm mình, hoặc tôn vinh nhóm, tư tưởng thù ghét;
  - *inferiority language*: coi nhóm là thấp kém, phi nhân hoá, so với bệnh tật hay con vật;
  - *irony*: mỉa mai, hài hước, châm biếm;
  - *stereotypes & misinformation*: gắn nhóm với đặc điểm xấu, kèm thông tin sai;
  - *threatening & intimidation*: cam kết gây tổn hại, mất mát hoặc xâm phạm quyền, kể cả ngầm tước quyền và cơ hội.
- **Số liệu:**
  - 6 kiểu bao phủ 98,6% mẫu implicit của họ; nhãn "other" chỉ 1,2%.
  - 3 người gán nhãn chuyên gia được huấn luyện qua 7 đợt thử, đạt Fleiss κ = 0,61 (giữa chừng 0,55).
  - Model BERT tốt nhất nhầm thành "không hate" nhiều nhất ở incitement (36,3%) và white grievance (29,6%), ít nhất ở threatening (5,5%).
  - Phân tích 100 câu bị bỏ sót: lỗi đến từ cách đóng khung thực thể và thông tin sai (25%), quan hệ diễn ngôn (19%), ngôn ngữ thông tục (17%), mỉa mai (15%), ký hiệu mã hoá (15%), kiến thức thường thức (11%), ẩn dụ (7%).
  - Báo nhầm thường do thiên lệch theo từ chỉ danh tính.
- **Liên hệ:**
  - Taxonomy này dùng cho A2. Tỉ lệ "khác" của Vy (10%) cao hơn nhiều so với 1,2% của bài. Taxonomy được xây cho tweet thù ghét chủng tộc ở Mỹ, nên không khớp hoàn toàn với bình luận YouTube về LGBTQIA+.
  - Kết quả A3 (câu implicit bị bỏ sót không khác về từ vựng) khớp với phân tích lỗi của bài: implicit khó vì hàm ý và ngữ cảnh.

### Wang, Tao, Wang & Zhu (2026). *Sledgehammer or Scalpel? A Fine-grained Adaptive Framework for Implicit Hate Speech Detection* (FAID). arXiv 2608.27462.
- **3 nhóm implicit theo lượng thông tin cần để hiểu:**
  - *Shallow*: ý thù ghét nhận ra ngay trên bề mặt;
  - *Targeted*: có manh mối về thời gian, nơi chốn, người, sự kiện; cần kiến thức nền để biết đang nhắm vào ai;
  - *Context-Dependent*: nghĩa mơ hồ, cần ngữ cảnh và suy luận mới thấy ý xấu.
- **Cách hoạt động:** FAID phân loại câu vào 1 trong 3 nhóm trước, rồi xử lý mỗi nhóm một kiểu:
  - prompt-tuning nhẹ cho *shallow*;
  - bổ sung kiến thức do LLM sinh ra cho *targeted*;
  - tác tử LLM tự sinh ngữ cảnh cho *context*.
  Mục đích là dồn tính toán vào câu khó và không suy luận thừa ở câu dễ.
- **Liên hệ:** dùng cho A2. 57% trong 30 câu chung Vy xếp vào *context*. Trên 100 câu của Vân (D1), tỉ lệ này là 37%, còn *shallow* 43%, nên không thể nói chung rằng phần lớn implicit trong dữ liệu cần ngữ cảnh.

---

## Nhận xét cá nhân

1. **Video là yếu tố chi phối dữ liệu.**
   - Nhãn tụ theo video ở cả 3 ngôn ngữ, mạnh nhất ở IT (A1).
   - Mọi cấu hình đều giảm 6–12 điểm macro-F1 ở câu ngược đa số video (Đ2).
   - Từ đặc trưng của implicit chủ yếu là từ chủ đề video (A3).

   Tôi rút ra hai điều. Một là chia fold theo video là bắt buộc. Hai là điểm macro-F1 hiện tại phần nào phản ánh khả năng nhận ra "loại video", chứ không hoàn toàn là hiểu ý thù ghét.

2. **Thay đổi tiền xử lý TF-IDF không giải quyết được implicit.**
   - Không hàng nào vượt 1 SD so với baseline.
   - Thêm tiêu đề còn làm model bám vào video nhiều hơn.

   Với mô hình dựa trên từ, giới hạn nằm ở bản chất của implicit (A3: câu bị bỏ sót không khác về từ vựng), không nằm ở cách làm sạch dữ liệu.

3. **Chỉnh ngưỡng và ensemble là cải tiến rẻ nhưng nhỏ.**
   - Mỗi cách tăng khoảng 1–2 điểm F1 implicit, trọng số ensemble ổn định (w = 0,5 ở cả hai chiều).
   - Nhưng mới có 2 fold và mức tăng cùng cỡ dao động giữa các fold. Tôi chỉ coi đây là bước tinh chỉnh cuối, cần kiểm chứng thêm.

4. **Gán nhãn implicit khó và mơ hồ.**
   - Nhiều câu nằm giữa hai kiểu (stereotypes hay inferiority; irony hay threatening).
   - 3/30 câu không khớp kiểu nào.
   - Một số câu có nhãn implicit gây tranh cãi: có câu gần mức explicit vì có từ lăng mạ, có câu có thể chỉ là ý kiến chính sách.

   Ngay cả chuyên gia được huấn luyện cũng chỉ đạt κ = 0,61 (ElSherief). Vì vậy F1 implicit thấp một phần do chính nhãn mơ hồ, không chỉ do model.

5. **Phương pháp.** Bài Monroe cho tôi thói quen kiểm tra ý nghĩa thống kê thay vì chỉ đọc danh sách top 20. Nếu không có bước này, tôi đã kết luận sai rằng một số từ "gây" bỏ sót implicit.

6. **Hướng tiếp theo:**
   - Gán thêm câu cần ngữ cảnh: 21 câu hiện tại quá ít để biết title có thật sự giúp XLM-R (10/21 → 14/21) hay không.
   - Chạy đủ 5 fold cho ensemble.
   - Gán thêm câu *inferiority*, *stereotypes*, *threatening* để kiểm tra xem đây có thật là các kiểu khó nhất.

---

## Giới hạn
- **Một số preds XLM-R đến từ run hỏng** (loss cuối > 0,8 hoặc chỉ đoán 1–2 lớp): 2/6 run của E5, 1/6 run của E1 và 13/18 run của E4. Đ2 vẫn chấm theo nhãn đa số 3 seed, nên điểm của E4 và E5 thấp hơn mức model có thể đạt.
- **Tập con D1, D2 rất nhỏ** (7–22 câu mỗi nhóm), chỉ có tiếng Anh.
- **XLM-R mới có fold 0 và 1:** M0, M4, cặp 3 của A3 và Đ2 của XLM-R chỉ dựa trên 2 fold này.
- **Các lựa chọn chưa được quy định trong giao việc:** chọn hằng số (M0) và trọng số (M4) theo macro-F1; "implicit được đoán đúng" nghĩa là cả hai model cùng đoán đúng; định nghĩa "ngược đa số video" như ở Đ2.

## Tệp và cách chạy lại (ở gốc repo, CPU)

```
python src/analysis/vy_video_labels.py     # A1
python src/analysis/vy_30cau_chung.py      # A2: chọn 30 ID, tạo file gán nhãn
python src/analysis/vy_tfidf_rows.py       # A4: EDA + các hàng TF-IDF × 5 fold + bảng
python src/analysis/vy_logodds.py          # A3
python src/analysis/vy_phase_b.py          # M0, M4, Đ2
```
