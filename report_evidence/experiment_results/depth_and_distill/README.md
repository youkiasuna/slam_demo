# 深度模型與蒸餾

| 收錄資料 | 原始位置 | 參考尺度 |
| --- | --- | --- |
| [sim_eval/](sim_eval/) | `outputs/runs/seed42_depth_smooth_20261023_185230/` 同名評估 JSON | Gazebo 深度；raw 或 rescaled 依各檔及更新紀錄區分 |
| [training/](training/) | `outputs/distill/<student>/history.json` | 訓練損失及對 DA3 教師的驗證誤差 |
| [貼紙重算 CSV](sticker_depth_error_recomputed.csv) | `outputs/real/tags1208rec_20261208_150929/tag_depth_eval.npz` | 根據實體貼紙及相機標定的距離參考 |
| [報告版 CSV](08_real_depth_error_from_docs_report_data.csv) | `docs/report/data/08_real_depth_error.csv` | 報告節錄，使用距離分箱、有號中位百分比誤差及樣本數 |

[更新 016](../../../docs/updates/2026-10-24_016_迴環實測_故障矩陣_深度蒸餾.md) 記錄 1131 張模擬測試影格上的比較和 `eval_student.sh`，以及教師 DA3 Metric Large、學生 Depth Anything V2 Small 的訓練方法。[更新 069](../../../docs/updates/2026-11-04_069_深度蒸餾接實車錄影.md) 的實車目錄介面測試使用仿造目錄和現有影格。[更新 089](../../../docs/updates/2026-12-08_089_實車貼紙測距與地圖深度改用DA3原始.md) 記錄實車貼紙資料及預設值切換。[更新 151](../../../docs/updates/2026-12-17_151_模型架構圖訓練結果圖與狀態圖.md) 指定 [訓練圖](../../../report_assets/8_models/train_depth.png) 的歷程來源。以原始 JSON 區分各設定與資料集。
