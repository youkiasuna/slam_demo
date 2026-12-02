# 實車調參

車子組好、[HARDWARE.md](HARDWARE.md) 第 1–3 步（韌體自檢、手機串流、相機內參）通過之後，照這裡的順序調。
每一步都是「錄一段 → 跑工具 → 看結果 → `--write` 寫回 `hw/car.yaml`」。工具會先備份 `car.yaml.bak`，
有警告時不寫入。寫回後 `scripts/run_real.sh` 下次啟動會自動重產 `car.json`；要手動重產就跑 `pixi run python hw/make_car_manifest.py`。

每一步的結果（JSON、圖）都存在錄影資料夾（`outputs/real/<run>/calib_*.json`）或 `outputs/calib/`。
**請 Claude 一起調時，把錄影資料夾路徑貼給它就好**，它會讀 bag、log 和這些結果。

## 總覽

| 步驟 | 要錄 / 要做什麼 | 工具 | 調的參數（`hw/car.yaml`） | 通過條件 |
| --- | --- | --- | --- | --- |
| 1 | 錄 30 s：靜止 3 s → 直線前進 1 s → 停 → 原地左轉 3 s | `hw/calib_imu.py axes` | `imu.axes` | 晶片傾斜 < 3°、軸向不用改 |
| 2 | 車子放地上，工具自己開 | `hw/calib_motor.py` | `esp32.min_duty`、`esp32.max_wheel_speed`、`track_width` | 直線偏轉 < 0.1 rad/s |
| 3 | 錄 20 分鐘以上，完全不動 | `hw/calib_imu.py noise` | `imu.*_noise_density`、`imu.*_random_walk` | 沒有「在動」的警告 |
| 4 | 錄 60 s：拿起車子對著有紋理的地方慢慢繞三個軸轉 | `hw/calib_cam_imu.py` | `camera.rpy_in_base_deg`、`camera.time_offset_s` | 相關 ≥ 0.8、殘差 < 0.05 rad/s |
| 5 | （裝了編碼器）直線 3 m 一段、原地轉各 3 圈一段 | `hw/calib_wheels.py radius / track` | `wheel_radius`、`track_width` | 左右差 < 5%、各段差 < 10% |
| 6 | 繞一圈回到出發點，錄 2–3 次 | `tools/tune_openvins.py` | `openvins_set` | 漂移 + 尺度誤差最小、沒有失敗 |
| 7 | 監督下閉環 | `scripts/run_real.sh` | — | HARDWARE.md 第 6 步 |

錄影一律用只錄影模式（手機也要開著串流，`run_real.sh` 會先檢查影像頻率）：

```bash
ESP32_IP=<IP> RECORD_ONLY=1 VIEW=0 RUN_NAME=<名字> pixi run bash scripts/run_real.sh
# 另開終端遙控（pixi 啟動時會把 ROS_DOMAIN_ID 設回 61，要在 pixi 裡面用 env 設成 run_real.sh 的 70）：
pixi run env ROS_DOMAIN_ID=70 python hw/teleop_key.py --topic /cmd_vel
# 或網頁遙控（另一台裝置的瀏覽器開 http://<主機 IP>:8445；搖桿 / 鍵盤、車上手機的畫面、放開或斷線就停、同時只給一台開，070）：
pixi run env ROS_DOMAIN_ID=70 python hw/teleop_web.py --topic /cmd_vel
```

準備好要開車才啟動錄影：影像是原始 bgr8，約 0.7 GB / 分鐘（070 第一段 12 分鐘只有 87 秒在開，8.4 GB）。

## 1. IMU 軸向

`esp32_bridge` 用 `imu.axes` 把 MPU6050 的晶片軸換成車身軸（x 前、y 左、z 上）。設錯時 VIO 拿到的加速度、角速度方向就是錯的，所以第一個做。

1. 錄影：靜止 3 s → 按前進 1 s → 停 → 原地左轉約 3 s → 停。`/cmd_vel` 也會錄進去，工具用它切段。
2. `pixi run python hw/calib_imu.py axes --run outputs/real/<run>`
   - `suggested_axes` 和目前一樣（`changed: false`）就通過；不一樣就加 `--write`，**然後重新錄影**（舊錄影已經套用舊軸向）。
   - `tilt_from_nearest_axis_deg` > 3°：晶片裝歪了，墊平。OpenVINS 假設 IMU 和車身同向。
   - 「左轉時陀螺儀 z 不是正值」：遙控方向或馬達接線反了，先回 HARDWARE.md 第 1 步測馬達方向。

晶片傾斜超過 3° 時 axes 工具會警告：墊平，或用 `hw/calib_imu.py tilt` 量安裝角度寫進 `imu.rpy_in_base_deg`（072，見 HARDWARE.md 第 0 節）。

## 2. 馬達與運動學

`esp32_bridge` 把 `/cmd_vel` 換成左右輪 duty，要三個數：死區 `min_duty`、duty 1 時的輪速 `max_wheel_speed`、
等效輪距 `track_width`（用原地轉的實際轉速換算，可能和捲尺量的輪距不同）。

```bash
pixi run python hw/calib_motor.py --ip <ESP32 IP>          # 先不寫，看結果
pixi run python hw/calib_motor.py --ip <ESP32 IP> --write
```

- 車子放地上、四周 1 m 淨空、前方 1.5 m 可以直走。工具會：原地左右轉找死區 → 直線前進 2 s 再倒退回來 → 三種 duty 原地轉。
- 沒有編碼器時，直線段結束會停下來問你走了多遠（從出發點量到車子同一個位置）；量好也可以直接給 `--distance`。
- 直線段的 `straight_yaw_rate` 超過 0.1 rad/s：左右馬達快慢差很多，先檢查接線與電池；閉環時 VIO 會修。
- 滿電和快沒電各量一次，看 `max_wheel_speed` 差多少（還沒量過）。

## 3. IMU 雜訊

```bash
# 車子開機放在地上（不要放在會被碰到的桌子），手機串流開著，錄 20 分鐘以上
pixi run python hw/calib_imu.py noise --run outputs/real/<run>            # 看結果與 calib_imu_noise.png
pixi run python hw/calib_imu.py noise --run outputs/real/<run> --write
```

- Allan 偏差：白雜訊密度很準（合成資料誤差 < 2%），random walk 20 分鐘的錄影約 ±20%。
- 靜止錄影量不到馬達震動。070：TT 馬達開車時 IMU 的高頻雜訊（扣 0.5 s 移動平均的標準差）換算成密度，陀螺儀 0.0018–0.0056、
  加速度 0.026–0.037，原本的初值（2.6e-4 / 1.2e-2）小了 7–20 / 2–3 倍，兩段實車錄影 OpenVINS 都發散；改成 3e-3 / 3e-2 後
  路程 705 → 17.6 m。量完靜止的值後要和開車時的比較，取大的。
- 建議值 = 估計 × 3（`--inflate`）。倍數沒有量測依據（靜止錄影量不到馬達震動），之後用實車錄影的 VIO 結果（第 6 步）再調。
- `gravity_m_s2` 離 9.807 超過 0.15：加速度計零點偏，記下來告訴 Claude（OpenVINS 可以用 `OV_ACCEL_SCALE` 補比例）。

## 4. 相機與 IMU 的角度、時間差

影像算出的轉速和陀螺儀比對，不需要棋盤格或 Kalibr。

1. 錄影：拿起整台車（手機和 ESP32 都在車上），對著有很多紋理的地方（書櫃、海報），慢慢繞左右、前後、上下三個軸各轉 3–5 次，共 60 s 左右。
   不要晃太快（模糊），也不要只轉一個軸。
2. `pixi run python hw/calib_cam_imu.py --run outputs/real/<run>`
   - `time_offset_s`：瀏覽器不支援 captureTime 時，影像用畫面到達時間（`phone/static/index.html`），這時 td 是負的；OpenVINS 用它當初值，執行中再微調。
   - `all_axes_observable: false`：只有一個軸在轉（例如是開車的錄影），只能定俯仰與側傾，yaw 沿用原本設定。
   - `change_from_prior_deg`：和 `car.yaml` 原本手量的角度差多少；超過 10° 先確認手機架有沒有鬆。
3. 沒有警告就加 `--write`。

模擬驗證（更新紀錄 062）：模擬錄影找回 −2 ms / 俯仰 0.7°；把影像時間故意加 40 ms、減 100 ms，都找回到 1 ms 以內。

實車（070）：一般開車的錄影（只有繞 z 軸轉）就能定時間差、俯仰與側傾（yaw 沿用）。兩段錄影各自算出 −40.5 / −46 ms、
俯仰 −6.5° / −8.1°（相關 0.984、殘差 0.038 / 0.041 rad/s），手量的「沒有傾斜」其實往上仰約 7°。開頭很長的靜止錄影用 `--start` 跳過。

## 5. 編碼器（裝了以後）

`hw/car.yaml` 的 `encoder.enabled: true`、`counts_per_rev` 照馬達規格填（每圈脈衝 × 減速比 × 4 倍頻），韌體 `USE_ENCODERS 1`。

```bash
# 地上貼兩條膠帶、捲尺量距離（3 m 以上），從第一條遙控直線開到第二條停住
pixi run python hw/calib_wheels.py radius --run outputs/real/<run> --distance 3.00 --write
# 原地左轉 3 圈、停、右轉 3 圈（開頭先靜止 2 s）
pixi run python hw/calib_wheels.py track --run outputs/real/<run> --write
```

- `left_right_ratio` 偏離 1 超過 5%：輪徑不同或一邊打滑。
- `track` 寫回的是等效輪距，會蓋掉第 2 步量的值（有編碼器時這個比較準）。

## 6. VIO 參數

模擬調好的 OpenVINS 參數不一定適合手機（JPEG、模糊、MPU6050 比模擬吵）。在實車錄影上掃一遍：

1. 地上貼一個膠帶當起終點，遙控繞房間一圈回到同一點、同一個方向停 3 s。一直加減速、轉彎（沒有編碼器時不要等速直線）。錄 2–3 次。
2. 每個錄影資料夾放一個 `reference.json`：
   ```json
   {"closed_loop": true, "path_length_m": 12.4}
   ```
   `path_length_m` 可省略；有的話是捲尺量的路線長（例如繞桌子一圈），用來算尺度誤差。
3. 掃描（每組每份錄影約 1 倍錄影時間，一次只跑一個）：
   ```bash
   pixi run python tools/tune_openvins.py --runs outputs/real/<run1> outputs/real/<run2>
   pixi run python tools/tune_openvins.py --runs ... --only base sigma_px_2 zupt_disp_1   # 只跑幾組
   pixi run python tools/tune_openvins.py --runs ... --wheel                              # 有編碼器
   ```
   參數組在 [slam/openvins/tune_real.yaml](../slam/openvins/tune_real.yaml)，可以自己加。結果 `outputs/calib/tune_<時間>/summary.md`。
   先比 `base` 和 `hist_none`（不做直方圖等化）：模擬的手機影像在預設等化下靜止視差 5 px、初始化很慢或失敗，關掉後和乾淨影像差不多（更新紀錄 067）。
   車子停著時 `openvins.log` 一直出現「platform moving too much」、`disparity is` 大於 1，就是這個情況。
   同一組參數重跑結果就會差約 10%（模擬：同一份錄影 0.258 / 0.288 m），所以要用 2–3 份錄影的平均，差異小於 10% 的不算改善。
4. 最好的組合填進 `car.yaml` 的 `openvins_set`（例如 `"up_msckf_sigma_px=2 zupt_max_disparity=1.0"`），實車與離線重播都會套用。

單份錄影離線跑：`MANIFEST=<run>/car/car.json PLAY_START=<秒> pixi run bash scripts/run_openvins.sh outputs/real/<run> <標籤>`。
`PLAY_START` 跳過開頭的靜止等待（留開車前幾秒靜止給初始化）；錄影裡的 `car/car.json` 是錄影當時的設定，第 1–5 步改過 `car.yaml`
要用新的設定就先 `pixi run python hw/make_car_manifest.py --out <run>/car_新` 再給 `MANIFEST`（070 的做法）。

注意：掃描用的是**目前的** `car.yaml`（第 1–5 步的結果會套到舊錄影上），只有相機內參沿用錄影當時的。
改了 `imu.axes` 的話舊錄影的 IMU 方向就和新設定不一樣。只差繞 z 轉（例如 075 的 `x,y,z` → `y,-x,z`）時舊錄影還能用：
manifest 加 `imu.data_yaw_deg`（錄到的資料繞 z 轉了幾度，車身 = Rz(data_yaw) · 資料；075 之前的錄影是 −90），
或 `run_openvins.sh` 的 `OV_IMU_YAW=-90`（播放時把 `/imu/data` 轉回車身方向）。其他情況要重錄。

### 深度模型（選用）

`run_real.sh` 預設用 DA3（老師）估深度；設 `DEPTH_STUDENT_CKPT=outputs/distill/<名稱>/best.pt` 才用蒸餾的學生。
學生只用模擬影像訓練過，在模擬資料上已經到頂（更多資料、更大模型、手機式增強都停在 AbsRel 0.089–0.090，更新紀錄 016、061），
要讓它適應真的手機影像，用實車錄影讓老師標註再重訓：

```bash
pixi run bash depth/distill/prepare.sh outputs/real/<run1> outputs/real/<run2>        # 匯出影格（10 Hz）+ DA3 標註
pixi run -e depth python depth/distill/train.py train --out outputs/distill/student_real  # 模擬 + 實車所有標好的錄影一起訓練
DEPTH_STUDENT_CKPT=outputs/distill/student_real/best.pt ESP32_IP=<IP> pixi run bash scripts/run_real.sh
```

實車錄影只匯出開車那段（`/cmd_vel` 有非零指令前後 3 秒，`export_frames.py --drive-only`，prepare.sh 對實車自動加），靜止等待的畫面幾乎一樣。
實車沒有真值：訓練時的驗證是每 10 張取 1 張和老師比（和訓練幀相鄰），只能看有沒有學起來；
要看實車上有沒有變好，留一段**不拿來訓練**的錄影比學生和老師（070 的兩段都拿去訓練了）；
`depth/distill/eval_student.sh` 仍然只能在模擬的 seed 42 上測，實際效果看建圖與閉環。

## 7. 閉環

照 [HARDWARE.md](HARDWARE.md) 第 6 步。第一次自主導航：目標 1–2 m、人在旁邊、手放在馬達電源開關上。
