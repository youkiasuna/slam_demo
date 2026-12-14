"""120：從 bag 離線重播 vio_guard 的 SlowVioDetector（尺度塌縮），比較指令乘不同車速比例（實際/指令）時的觸發時間，
並列觸發前 4 s VIO/真值速度比與真值速度。用法：.pixi/envs/default/bin/python tools/slow_vio_replay.py <run 目錄>...（bag 要有 /cmd_vel、/clock、/slam/odom、/sim/truth_odom、/vio_guard/state）"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'nav'))
from vio_guard import SlowVioDetector
from rosbags.highlevel import AnyReader
from pathlib import Path
def load(run):
    ev=[];clk=[]
    with AnyReader([Path(run)/'bag']) as r:
        conns=[c for c in r.connections if c.topic in('/cmd_vel','/clock','/slam/odom','/sim/truth_odom','/vio_guard/state')]
        for c,ts,raw in r.messages(connections=conns):
            m=r.deserialize(raw,c.msgtype)
            if c.topic=='/clock': clk.append((ts,m.clock.sec+m.clock.nanosec*1e-9)); continue
            if c.topic=='/cmd_vel': ev.append([ts,None,'cmd',abs(m.linear.x)]); continue
            if c.topic=='/vio_guard/state': ev.append([ts,None,'state',m.data]); continue
            st=m.header.stamp.sec+m.header.stamp.nanosec*1e-9; v=m.twist.twist.linear
            ev.append([ts,st,'vio' if c.topic=='/slam/odom' else 'tru',float(np.hypot(v.x,v.y))])
    clk=np.array(clk)
    for e in ev:
        if e[1] is None: e[1]=float(np.interp(e[0],clk[:,0],clk[:,1]))
    ev.sort(key=lambda e:e[0]); return ev
def replay(ev,gain):
    d=SlowVioDetector(); state='ok'; trig=[]; tru=[]; vio=[]; last=-1e9
    for ts,t,k,v in ev:
        if k=='state':
            if v!=state and v=='ok': d.reset()
            state=v; continue
        if k=='tru': tru.append((t,v)); continue
        if state!='ok': continue
        if k=='vio': d.add_vio(t,v); vio.append((t,v))
        else: d.add_cmd(t,v*gain)
        if t-last>1.0 and d.faulty():
            trig.append(t); last=t; d.reset()
    tru=np.array(tru); vio=np.array(vio); out=[]
    for t in trig:
        mt=(tru[:,0]>t-4)&(tru[:,0]<=t); mv=(vio[:,0]>t-4)&(vio[:,0]<=t)
        out.append((round(t,1), round(vio[mv,1].mean()/max(tru[mt,1].mean(),1e-3),2), round(tru[mt,1].mean(),3)))
    return out
for run in sys.argv[1:]:
    ev=load(run)
    print(Path(run).name[:12], 'g1.0', replay(ev,1.0), '| g1.2', replay(ev,1.2), flush=True)
