# 圖庫：實車照片、車上畫面與 2D 地圖

收錄範圍：更新紀錄（docs/updates/）裡出現過的圖與地圖，以及 report_assets/ 裡已整理好的實車圖。
表中的「紀錄」是提到這個檔名、或提到它來源錄影／分析的更新紀錄編號（取自 report_assets/README.md 的來源欄與 grep）；「—」是兩者都找不到。
重新產生：`pixi run python report_assets/14_gallery/make_gallery.py`（要有本機的 outputs/）。

## 1. 實車照片（車本體）

| 檔案 | 內容 | 來源 | 紀錄 |
| --- | --- | --- | --- |
| [13_car/car_overview.jpg](../13_car/car_overview.jpg) | 左前方全車，框出 L298N、ESP32、MPU6050；標出手機與 2 顆 18650 | 組員拍的 13.jpg（原檔不進 git） | 197 |
| [13_car/car_esp32_mpu.jpg](../13_car/car_esp32_mpu.jpg) | 正前方 ESP32 與 MPU6050 近照 | 組員拍的 12.jpg（原檔不進 git） | 197 |

## 2. 車上相機畫面與操作畫面（實車錄影）

| 檔案 | 內容 | 來源 | 紀錄 |
| --- | --- | --- | --- |
| [1_real/real_1120_boxes.jpg](../1_real/real_1120_boxes.jpg) | 實驗室地面與收納箱 | 11-20 錄影 `space_s1b`（iPhone 11） | — |
| [1_real/real_1202_boxes.jpg](../1_real/real_1202_boxes.jpg) | 同一區收納箱 | 12-02 錄影 `calib1202` | — |
| [1_real/real_1208_apriltag_near.jpg](../1_real/real_1208_apriltag_near.jpg) | 近距離的量距貼紙 | 12-08 錄影 `tags1208rec` | 089 |
| [1_real/real_1208_apriltag_far.jpg](../1_real/real_1208_apriltag_far.jpg) | 遠處兩張量距貼紙 | 同上 | 089 |
| [1_real/real_1214_iphone14_chairs_tag.jpg](../1_real/real_1214_iphone14_chairs_tag.jpg) | 椅子腳與貼紙 | 12-14 錄影 `room1214` | 123 |
| [1_real/real_1214_iphone14_checkerboard.jpg](../1_real/real_1214_iphone14_checkerboard.jpg) | 收納箱、地上膠帶、遠處棋盤格 | 同上 | 123 |
| [1_real/real_1214_iphone14_boxes_tag.jpg](../1_real/real_1214_iphone14_boxes_tag.jpg) | 工作台下的收納箱與貼紙 | 同上 | 123 |
| [1_real/calib_iphone14_checkerboard.png](../1_real/calib_iphone14_checkerboard.png) | 相機校正的棋盤格 | iPhone 14 Plus 校正 | 122 |
| [1_real/policy_replay_agree.jpg](../1_real/policy_replay_agree.jpg) | 模仿開車重播：人（綠）與模型（紅）一致 | 11-20 錄影離線重播 | 073 |
| [1_real/policy_replay_disagree.jpg](../1_real/policy_replay_disagree.jpg) | 同上，兩者不一致 | 同上 | 073 |
| [6_more/real_1208_depth_1.png](../6_more/real_1208_depth_1.png)、[_2](../6_more/real_1208_depth_2.png)、[_3](../6_more/real_1208_depth_3.png) | 原圖＋DA3 深度圖（鐵櫃、椅腳、收納箱） | 12-08 `tags1208rec` 第 127、149、217 s | 089、130 |
| [6_more/real_1214_replay_rviz.png](../6_more/real_1214_replay_rviz.png) | RViz：畫面、地圖、代價地圖、點雲、路線 | 重播 12-14 `nav1214_ip14p` | 131 |
| [6_more/real_1214_replay_web_dashboard.png](../6_more/real_1214_replay_web_dashboard.png) | 遙控網頁 | 同上 | 131 |
| [6_more/launcher_page.png](../6_more/launcher_page.png) | 啟動頁（IP 已遮） | — | 190 |
| [from_outputs/1218_montage.png](from_outputs/1218_montage.png) | 認位置 A／B 的畫面與關鍵幀並排 | outputs/analysis_1218/montage.png | 185、189 |


## 3. 2D 地圖（同一畫法重畫）

- 單張：[maps/](maps/)，檔名是「編號_日期_名稱」。圖上沒有任何文字或比例尺，只有地圖本身：每格 0.05 m 放大成 2 × 2 像素（每公尺 40 px），上方是 +y。
- 總表：[sheet_real.png](sheet_real.png)（實車 26 張，每格邊長 15.8 m）、[sheet_sim.png](sheet_sim.png)（模擬 4 張，每格邊長 11.0 m）。每格同一比例，上方只標編號。
- 每張的來源、日期、面積與紀錄：[地圖清單.md](地圖清單.md)（程式產生）、[maps.json](maps.json)。
- 畫法：黑＝障礙、白＝空地、灰＝沒看過。map.npz 取 logodds ≥ 0.6 為障礙、≤ −0.6 為空地（同 tools/eval_map_vs_scan.py）；map.pgm 取 0／254／205。

## 4. 已經做好的地圖圖表（在其他資料夾）

| 檔案 | 內容 | 紀錄 |
| --- | --- | --- |
| [2_mapping/real_1202_map_before_vs_after.png](../2_mapping/real_1202_map_before_vs_after.png) | 12-02 迴環修正前後 | 080、081 |
| [2_mapping/real_1208_map_before_loop.png](../2_mapping/real_1208_map_before_loop.png)、[after](../2_mapping/real_1208_map_after_loop.png) | 12-08 `full090` 迴環修正前後 | 091 |
| [2_mapping/real_1208_map_old_depth_setting.png](../2_mapping/real_1208_map_old_depth_setting.png)、[new](../2_mapping/real_1208_map_new_depth_setting.png) | 12-08 深度設定新舊 | 089 |
| [2_mapping/1216_兩次建圖.png](../2_mapping/1216_兩次建圖.png)、[1216_地圖校正四版本.png](../2_mapping/1216_地圖校正四版本.png) | 12-16 兩次建圖、地圖校正 | 133 |
| [2_mapping/1217_沿左牆路線.png](../2_mapping/1217_沿左牆路線.png) | 12-17 沿左牆自動建圖軌跡 | 169 |
| [3_trajectory/real_nav_1216.png](../3_trajectory/real_nav_1216.png) | 12-16 實車導航 4 個目標 | 128、153 |
| [3_trajectory/real_failures.png](../3_trajectory/real_failures.png) | 四種實車失敗 | 155 |
| [5_charts/06_real_map_1208.png](../5_charts/06_real_map_1208.png)、[07_real_loop_closure.png](../5_charts/07_real_loop_closure.png)、[09_real_new_phone_on_old_map.png](../5_charts/09_real_new_phone_on_old_map.png) | 12-08 地圖、迴環、新手機對舊地圖 | 見 docs/report/README.md |
| [5_charts/11_real_coverage.png](../5_charts/11_real_coverage.png) | 兩輪建圖面積對時間 | 168 |
| [10_process/A_建圖流程時間軸.png](../10_process/A_建圖流程時間軸.png)、[B_地圖與畫面對照.png](../10_process/B_地圖與畫面對照.png) | 建圖時間軸、地圖與畫面對照 | 174 |
| [12_env/lab_map_obstacles.png](../12_env/lab_map_obstacles.png) | 12-17 地圖與障礙區 O1–O4 | 190 |
| [12_env/lab_scan_topview.png](../12_env/lab_scan_topview.png)、[map_vs_scan_overlay.png](../12_env/map_vs_scan_overlay.png) | Polycam 俯視圖、地圖對掃描 | 195、196、199 |
| [from_outputs/1202_r3_full_vs_loop081d.png](from_outputs/1202_r3_full_vs_loop081d.png) | 12-02 第 3 段：080 對 081 迴環並排 | 081 |
| [from_outputs/1208_full090_live_map_raw.png](from_outputs/1208_full090_live_map_raw.png)、[loop](from_outputs/1208_full090_live_map_loop.png) | 12-08 `full090` 即時地圖（修正前／後） | 091–093 |
| [from_outputs/1216_map_correction.png](from_outputs/1216_map_correction.png) | 12-16 ip14b 走過的路再清一次 | 130 |
| [from_outputs/1216_map_compare_138.png](from_outputs/1216_map_compare_138.png) | 12-16 實車與重播修正後的地圖對照 | 139 |
| 模擬：[2_mapping/sim_map_depth_gt.png](../2_mapping/sim_map_depth_gt.png)、[da3](../2_mapping/sim_map_depth_da3.png)、[student](../2_mapping/sim_map_depth_student.png) | 模擬 seed 42，三種深度建圖 | 017 |

`from_outputs/` 是原本只在 outputs/（不進 git）的圖，原檔複製。
