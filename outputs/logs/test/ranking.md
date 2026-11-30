# Crop-type ranking (Test A macro F1)

Generated 2026-11-30T16:48:54 by `python -m src.code.test compare --rule lightest_tied`.

| rank | name | parameters | macro_F1 | OA | kappa | gap_CI95 | tied_with_best | testB_mean_macro_F1 | production_pick |
|---|---|---|---|---|---|---|---|---|---|
| 1 | tempcnn_A_hpo | 649762.0000 | 0.6986 | 0.8561 | 0.8418 | [+0.000, +0.000] | True |  | False |
| 2 | inceptiontime_A_hpo | 158050.0000 | 0.6912 | 0.8518 | 0.8372 | [-0.004, +0.021] | True | 0.3329 | True |
| 3 | transformer_A_hpo | 422114.0000 | 0.6877 | 0.8466 | 0.8316 | [+0.002, +0.020] | False |  | False |
| 4 | P2 MSResNet [2_croptype_final_kaggle_run1] |  | 0.6865 | 0.8472 | 0.8322 | [-0.001, +0.027] | True |  | False |
| 5 | P2 TempCNN [2_croptype_final_kaggle_run1] |  | 0.6835 | 0.8493 | 0.8344 | [+0.005, +0.026] | False |  | False |
| 6 | msresnet_A_hpo | 2127842.0000 | 0.6831 | 0.8457 | 0.8306 | [+0.003, +0.029] | False |  | False |
| 7 | lstm_A_hpo | 423224.0000 | 0.6811 | 0.8468 | 0.8316 | [+0.006, +0.030] | False |  | False |
| 8 | ltae_A_hpo | 40066.0000 | 0.6767 | 0.8401 | 0.8246 | [+0.011, +0.034] | False |  | False |
| 9 | L2 PSE+L-TAE 9k [3_croptype_light_final_kaggle_run1] |  | 0.6732 | 0.8438 | 0.8285 | [+0.015, +0.037] | False | 0.3198 | False |
| 10 | L1 CropHarvest LSTM [3_croptype_light_final_kaggle_run1] |  | 0.6708 | 0.8375 | 0.8217 | [+0.014, +0.043] | False | 0.3225 | False |
| 11 | P2 Random Forest (500 trees, depth 25) [2_croptype_final_kaggle_run1] |  | 0.6680 | 0.8385 | 0.8226 | [+0.017, +0.045] | False |  | False |
| 12 | L4 Extra Trees [3_croptype_light_final_kaggle_run1] |  | 0.6603 | 0.8364 | 0.8202 | [+0.023, +0.056] | False | 0.2909 | False |
| 13 | L4 QUANT [3_croptype_light_final_kaggle_run1] |  | 0.6583 | 0.8365 | 0.8204 | [+0.027, +0.056] | False | 0.2953 | False |
| 14 | L3 ELECTS-LSTM [3_croptype_light_final_kaggle_run1] |  | 0.6521 | 0.8310 | 0.8146 | [+0.030, +0.064] | False |  | False |
| 15 | P8 Random Forest (500 trees, Tran 2022) [2_croptype_final_kaggle_run1] |  | 0.6473 | 0.8225 | 0.8051 | [+0.035, +0.069] | False |  | False |
| 16 | P3 Random Forest (random search) [2_croptype_final_kaggle_run1] |  | 0.6141 | 0.7968 | 0.7777 | [+0.060, +0.113] | False |  | False |
| 17 | P7 Random Forest (100 trees, 1,000/class) [2_croptype_final_kaggle_run1] |  | 0.6126 | 0.7943 | 0.7751 | [+0.061, +0.115] | False |  | False |
| 18 | P6 Random Forest (20 trees, 1,500/class) [2_croptype_final_kaggle_run1] |  | 0.5997 | 0.7862 | 0.7660 | [+0.074, +0.128] | False |  | False |
| 19 | L4 Hydra [3_croptype_light_final_kaggle_run1] |  | 0.5219 | 0.7462 | 0.7230 | [+0.141, +0.216] | False |  | False |
