# 專案規則

## 每次更新（必須遵守）

1. commit 訊息用中文：第一行是摘要，空一行後列出變更重點。
2. 每次更新新增一份完整紀錄：`docs/updates/YYYY-MM-DD_NNN_主題.md`，編號 NNN 連續遞增。
   內容包含：背景、變更內容、驗證結果（實際跑過的指令與數字）、尚未驗證的部分、下一步。
3. 在 `CHANGELOG.md` 表格最上方加一行，連到該份紀錄。
4. README 的階段狀態有變時一併更新。
5. 推送到 GitHub `youkiasuna/slam_demo`。

## 開發原則

- Gazebo 真值只給評估程式與資料收集駕駛，不可進入 SLAM / 導航。
- 不提供輪式里程計給 SLAM / 導航（實車沒有編碼器）。
- 輸出一律寫到 `outputs/`（已被 git 忽略）。
- 環境用專案內的 pixi，不修改 conda 環境。
- 跑 GPU 工作前先用 `nvidia-smi` 確認沒有其他人的程式在用。
