| hang | model | context | n_fold | macro_f1 | macro_f1_sd | f1_yes_implicit | f1_yes_implicit_sd | macro_f1_EN | macro_f1_EN_sd | macro_f1_IT | macro_f1_IT_sd | macro_f1_NL | macro_f1_NL_sd | macro_f1_FA | macro_f1_FA_sd | chenh_macro_f1 | chenh_f1_implicit | so_fold_tang_macro | tang_hon_1SD_macro | tang_hon_1SD_implicit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | tfidf_lr | none | 5 | 0.5333 | 0.0134 | 0.3892 | 0.0210 | 0.5323 | 0.0052 | 0.5338 | 0.0337 | 0.5292 | 0.0217 | 0.2546 | 0.0545 | 0.0000 | 0.0000 | 0 | False | False |
| title | tfidf_lr | ctx_title | 5 | 0.5234 | 0.0251 | 0.3658 | 0.0221 | 0.5260 | 0.0120 | 0.5415 | 0.0382 | 0.4906 | 0.0379 | 0.2800 | 0.0300 | -0.0099 | -0.0234 | 1 | False | False |
| title + desc | tfidf_lr | ctx_title_desc | 5 | 0.5294 | 0.0223 | 0.3654 | 0.0401 | 0.5268 | 0.0189 | 0.5421 | 0.0328 | 0.5095 | 0.0370 | 0.2456 | 0.0285 | -0.0039 | -0.0238 | 1 | False | False |
| emoji -> chữ | tfidf_lr+demoji | none | 5 | 0.5335 | 0.0121 | 0.3926 | 0.0146 | 0.5336 | 0.0086 | 0.5332 | 0.0259 | 0.5296 | 0.0210 | 0.2655 | 0.0335 | 0.0002 | 0.0034 | 3 | False | False |
| class_weight="balanced" (= baseline) | tfidf_lr | none | 5 | 0.5333 | 0.0134 | 0.3892 | 0.0210 | 0.5323 | 0.0052 | 0.5338 | 0.0337 | 0.5292 | 0.0217 | 0.2546 | 0.0545 | 0.0000 | 0.0000 | 0 | False | False |
| nhân đôi implicit | tfidf_lr+dup_impl | none | 5 | 0.5285 | 0.0168 | 0.3507 | 0.0263 | 0.5274 | 0.0066 | 0.5264 | 0.0295 | 0.5274 | 0.0272 | 0.1938 | 0.0263 | -0.0048 | -0.0385 | 1 | False | False |
