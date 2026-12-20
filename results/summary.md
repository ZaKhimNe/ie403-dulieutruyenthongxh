# Tổng hợp kết quả

| exp_id | model | context | train_langs | hparams | n | folds | seeds | macro_f1 | macro_f1_EN | macro_f1_IT | macro_f1_NL | macro_f1_FA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | tfidf_lr+demoji | none | EN,IT,NL | word1-2+char2-5_C1.0+demoji | 5 | 0,1,2,3,4 | 0 | 0.5335 ± 0.0121 | 0.5336 ± 0.0086 | 0.5332 ± 0.0259 | 0.5296 ± 0.0210 | 0.2655 ± 0.0335 |
| E0 | tfidf_lr | none | EN,IT,NL | word1-2+char2-5_C1.0 | 10 | 0,1,2,3,4 | 0 | 0.5333 ± 0.0126 | 0.5323 ± 0.0049 | 0.5338 ± 0.0318 | 0.5292 ± 0.0205 | 0.2546 ± 0.0514 |
| E0 | tfidf_lr | ctx_title_desc | EN,IT,NL | word1-2+char2-5_C1.0 | 5 | 0,1,2,3,4 | 0 | 0.5294 ± 0.0223 | 0.5268 ± 0.0189 | 0.5421 ± 0.0328 | 0.5095 ± 0.0370 | 0.2456 ± 0.0285 |
| E0 | tfidf_lr+dup_impl | none | EN,IT,NL | word1-2+char2-5_C1.0+dup_impl | 5 | 0,1,2,3,4 | 0 | 0.5285 ± 0.0168 | 0.5274 ± 0.0066 | 0.5264 ± 0.0295 | 0.5274 ± 0.0272 | 0.1938 ± 0.0263 |
| E0 | tfidf_lr | ctx_title | EN,IT,NL | word1-2+char2-5_C1.0 | 5 | 0,1,2,3,4 | 0 | 0.5234 ± 0.0251 | 0.5260 ± 0.0120 | 0.5415 ± 0.0382 | 0.4906 ± 0.0379 | 0.2800 ± 0.0300 |
| E1 | FacebookAI/xlm-roberta-large | none | EN,IT,NL | len256_lr1e-05_ep4_bs8x2_wu0.1_fp16 | 6 | 0,1 | 42,43,44 | 0.5757 ± 0.0525 | 0.5877 ± 0.0513 | 0.5723 ± 0.0585 | 0.5593 ± 0.0539 | 0.5529 ± 0.1047 |
| E1 | microsoft/mdeberta-v3-base | none | EN,IT,NL | len256_lr1e-05_ep4_bs8x2_wu0.1_fp16 | 6 | 0,1 | 42,43,44 | 0.5456 ± 0.0210 | 0.5283 ± 0.0267 | 0.5494 ± 0.0296 | 0.5649 ± 0.0244 | 0.4918 ± 0.0298 |
| E1x8 | FacebookAI/xlm-roberta-large | none | EN,IT,NL | len256_lr1e-05_ep8_bs8x2_wu0.1_fp16 | 6 | 0,1 | 42,43,44 | 0.5970 ± 0.0104 | 0.6200 ± 0.0198 | 0.5832 ± 0.0209 | 0.5784 ± 0.0199 | 0.5949 ± 0.0155 |
| E2 | FacebookAI/xlm-roberta-large | ctx_title_desc | EN,IT,NL | len256_lr1e-05_ep4_bs8x2_wu0.1_fp16 | 6 | 0,1 | 42,43,44 | 0.5833 ± 0.0132 | 0.5736 ± 0.0183 | 0.5950 ± 0.0152 | 0.5803 ± 0.0207 | 0.5416 ± 0.0236 |
| E2 | FacebookAI/xlm-roberta-large | ctx_title | EN,IT,NL | len256_lr1e-05_ep4_bs8x2_wu0.1_fp16 | 6 | 0,1 | 42,43,44 | 0.5828 ± 0.0187 | 0.5846 ± 0.0138 | 0.5909 ± 0.0294 | 0.5671 ± 0.0226 | 0.5802 ± 0.0403 |
| E2 | microsoft/mdeberta-v3-base | ctx_title_desc | EN,IT,NL | len256_lr1e-05_ep4_bs8x2_wu0.1_fp16 | 6 | 0,1 | 42,43,44 | 0.5360 ± 0.0267 | 0.5191 ± 0.0239 | 0.5570 ± 0.0341 | 0.5334 ± 0.0373 | 0.4545 ± 0.0416 |
| E2 | microsoft/mdeberta-v3-base | ctx_title | EN,IT,NL | len256_lr1e-05_ep4_bs8x2_wu0.1_fp16 | 6 | 0,1 | 42,43,44 | 0.5339 ± 0.0209 | 0.5285 ± 0.0276 | 0.5418 ± 0.0288 | 0.5279 ± 0.0302 | 0.4808 ± 0.0378 |
| E4 | FacebookAI/xlm-roberta-large | none | EN | len256_lr1e-05_ep4_bs8x2_wu0.1_fp16 | 6 | 0,1 | 42,43,44 | 0.4707 ± 0.1256 | 0.4802 ± 0.1324 | 0.4552 ± 0.1196 | 0.4715 ± 0.1227 | 0.4576 ± 0.1277 |
| E4 | FacebookAI/xlm-roberta-large | none | NL | len256_lr1e-05_ep4_bs8x2_wu0.1_fp16 | 6 | 0,1 | 42,43,44 | 0.3928 ± 0.0925 | 0.3746 ± 0.0896 | 0.3955 ± 0.0941 | 0.4125 ± 0.0986 | 0.3638 ± 0.0728 |
| E4 | FacebookAI/xlm-roberta-large | none | IT | len256_lr1e-05_ep4_bs8x2_wu0.1_fp16 | 6 | 0,1 | 42,43,44 | 0.3437 ± 0.0999 | 0.3002 ± 0.0776 | 0.3931 ± 0.1299 | 0.3387 ± 0.0977 | 0.3442 ± 0.1061 |
| M3x8 | FacebookAI/xlm-roberta-large | none | nan | nan | 6 | 0,1 | 42,43,44 | 0.6048 ± 0.0138 | – | – | – | – |
