# SLAM Demo 期末研究佐證

以 GitHub `main` 的 [3fc3928](https://github.com/youkiasuna/slam_demo/commit/3fc39283c005b33e793f81964bcb66abfe103b67) 為程式核對基準。實驗日期以原始場次及更新紀錄為準。各紀錄初次入版的 Git commit 見 [updates.csv](updates.csv)。這些提交可追溯文件版本，實車 bag 的執行版本以場次自帶的版本資訊為準。未見執行 commit 的場次記為未知。

| 資料 | 內容 |
| --- | --- |
| [操作情境](operational_scenario.md) | 實車和模擬入口、階段切換、存圖、開機定位、導航、失效與恢復判斷 |
| [系統架構](system_architecture.md) | ROS 2 節點、Topics、TF、資料流，以及上游元件、本組整合修改和自行開發 |
| [實驗結果](experiment_results/README.md) | 定位、深度與蒸餾、迴環與掃描、重新定位、模擬與實車導航 |
| [實車展示](real_robot_demo/README.md) | 照片、場地、軌跡、場次歸屬及 [影片索引](real_robot_demo/videos.csv) |
| [失效分析](failure_analysis/README.md) | 原始事件路徑、時序、案例圖、停止命令與重新錨定 |
| [缺證與補測](missing_evidence.md) | 連續影片、外部量測、功能驗證及實驗設計 |
| [收錄檔案索引](files.csv) | 已收錄各檔的路徑、位元組數和 SHA-256。索引本身由 Git 版本管理。 |

`outputs/` 是本機原始資料目錄。可公開的小型量化資料收入本目錄，已入版圖表以相對路徑引用。ROS bag、私人影格、模型權重、大型原始影片與 Polycam PLY 留存於原始位置。所有時間欄位以原始用途解讀，ROS 日誌的 epoch 與影格 bag 接收時間可對齊，檔名與表格的本地時間採 UTC+8。

## 重現

先用 [專案 README](../README.md) 安裝 Pixi 及 ROS 2 環境。以當前證據版本建立臨時工作副本，將有權限取得的 `outputs/` 掛載為唯讀，從副本根目錄執行下列指令。各工具會在副本的 `report_evidence/` 內寫入重算結果。Gazebo、OpenVINS 或實車的完整重跑須依相關更新紀錄設定版本、場景、校正與參數。

```bash
TZ=Asia/Makassar pixi run python report_evidence/tools/extract_real_events.py
pixi run python report_evidence/tools/recompute_vio_comparison.py
pixi run python report_evidence/tools/recompute_sim_nav.py
pixi run python report_evidence/tools/recompute_sticker_depth.py
pixi run python report_evidence/tools/recompute_loop_swept_area.py
pixi run python report_evidence/tools/baseline_per_run.py
TZ=Asia/Makassar pixi run python report_evidence/tools/failure_case_series.py full093_20261208_174459 nav1214_ip14p_20261214_164908 nav1216_20261216_153625 nav1216d_20261216_160639 nav1216n_20261216_173939 nav_map_1216_2005_fixed_20261217_162323 nav_map_1217_1741_20261218_112123 new_map_1217_1638_20261217_165909 new_map_1217_2151_20261217_215937
```

失效與基準窗工具使用 ROS 2 Python 訊息及 rosbag2 讀取器。若直接呼叫環境內的 Python，需把該環境的路徑加入 `AMENT_PREFIX_PATH`。繪圖需能匯入 `matplotlib`，影格匯出需能匯入 `cv2`。最後一項會萃取原始影格，重算結果須再次檢查影像隱私。各數據表的選取條件及所需路徑見分項索引。
