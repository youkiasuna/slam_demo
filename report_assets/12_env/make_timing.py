import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']='Noto Sans CJK JP'
INK='#14213D'; PICK='#D9661F'; GRAY='#8A97AB'
lanes=['手機相機（15 Hz）','ESP32 IMU（約 200 Hz）','OpenVINS 定位（約 38 Hz）','DA3 深度（約 4.8 Hz）','佔據格建圖（地圖 1 Hz）','Nav2 控制器（20 Hz）','vio_guard 安全監控','esp32_bridge → 馬達（20 Hz）']
y={n:len(lanes)-i for i,n in enumerate(lanes)}
fig,ax=plt.subplots(figsize=(14,6.4),dpi=150)
T=600
# camera captures and arrivals (median 56 ms)
for t in range(0,T,67):
    ax.plot([t],[y[lanes[0]]],'|',ms=18,color=INK,mew=2)
# IMU batches: samples every 5 ms
for t in range(0,T,5): ax.plot([t],[y[lanes[1]]],'|',ms=7,color=GRAY,mew=1)
# OpenVINS outputs every ~26 ms
for t in range(42,T,26): ax.plot([t],[y[lanes[2]]],'|',ms=12,color=INK,mew=1.5)
# highlight frame captured at t=67
ax.annotate('',xy=(67+56,y[lanes[2]]+0.25),xytext=(67,y[lanes[0]]-0.25),arrowprops=dict(arrowstyle='->',color=PICK,lw=2))
ax.text(67+60,y[lanes[0]]-0.55,'影像傳到電腦 中位 56 ms',color=PICK,fontsize=11)
ax.text(67+60,y[lanes[2]]+0.3,'位姿輸出 晚於時間戳 中位 43 ms',color=PICK,fontsize=11)
# DA3: frame picked every ~208 ms, inference 50 ms
for t0 in (67+56, 67+56+208, 67+56+416):
    if t0+50>T: continue
    ax.add_patch(plt.Rectangle((t0,y[lanes[3]]-0.2),50,0.4,color=PICK,alpha=.85))
ax.text(67+56+55,y[lanes[3]]+0.28,'每張推論約 50 ms（RTX 3090）',color=INK,fontsize=11)
# mapper integrates after depth
for t0 in (67+56+50, 67+56+258, 67+56+466):
    if t0>T: continue
    ax.plot([t0],[y[lanes[4]]],'D',ms=7,color=INK)
ax.annotate('',xy=(67+56+50,y[lanes[4]]+0.2),xytext=(67+56+50,y[lanes[3]]-0.2),arrowprops=dict(arrowstyle='->',color=INK,lw=1.2))
ax.text(67+56+58,y[lanes[4]]-0.45,'深度＋當時位姿 → 更新格子',fontsize=11,color=INK)
# Nav2 20 Hz
for t in range(10,T,50): ax.plot([t],[y[lanes[5]]],'|',ms=14,color=INK,mew=2)
for t in range(10,T,50): ax.plot([t+1.8],[y[lanes[6]]],'|',ms=14,color=PICK,mew=2)
ax.text(215,y[lanes[6]]-0.5,'Nav2 指令到放行 中位 1.8 ms；VIO 異常時改送 0',fontsize=11,color=INK)
for t in range(12,T,50): ax.plot([t],[y[lanes[7]]],'s',ms=6,color=INK)
ax.text(215,y[lanes[7]]-0.5,'UDP 送左右輪 duty；ESP32 超過 300 ms 沒收到就停車',fontsize=11,color=INK)
ax.set_yticks([y[n] for n in lanes]); ax.set_yticklabels(lanes,fontsize=12)
ax.set_xlim(-5,T); ax.set_ylim(0.3,len(lanes)+0.8); ax.set_xlabel('時間（ms）',fontsize=12)
for s in ('top','right','left'): ax.spines[s].set_visible(False)
ax.grid(axis='x',alpha=.3)
ax.set_title('實車資料時序（12-16 nav1216d 錄影量測；DA3 推論時間為模擬量測）',fontsize=13)
fig.tight_layout(); fig.savefig('/media/ee303/1tb/slam_demo/report_assets/12_env/timing_sequence.png')
