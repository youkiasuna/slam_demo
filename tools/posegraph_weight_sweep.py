"""120：離線掃位姿圖權重（lap_graph 的 loop_scale 途中迴環邊、close_scale 終點對起點邊），看建圖圈地圖偏移（lap_records 修正後對 truth.tum 的中位/90%）。
用法：.pixi/envs/default/bin/python tools/posegraph_weight_sweep.py <輸出.jsonl> <run 目錄>...（要有 lap_keyframes.pkl、lap_records.npz、truth.tum；GRID 改下面）"""
import json, pickle, sys, itertools
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'tools'))
from nav.posegraph import lap_graph, pose2, correction2
from nav.slam_tf_bridge import partial_loop_correction
from eval_nav_map_relative import corrected_record_xy, load_tum
GRID=[(1,1),(0.3,1),(0.1,1),(0.03,1),(3,1),(10,1),(3,3),(1,0.3)]
out=open(sys.argv[1],'w')
for run in map(Path,sys.argv[2:]):
    try:
        d=pickle.load(open(run/'lap_keyframes.pkl','rb')); z=np.load(run/'lap_records.npz'); tr=load_tum(run/'truth.tum')
        L=d['loop']
        if L.get('open') or 't_map_cam_vio' not in L: continue
        kfs=[SimpleNamespace(**k) for k in d['keyframes']]
        # 121：和即時一樣只用 after_recovery（120 時沒有 after_recovery 就用「關鍵幀間隔 > 10 s」，會斷開起步前的第 0→1 條邊，和即時不同）
        breaks=[k for k,kf in enumerate(kfs) if getattr(kf,'after_recovery',False)]
        extra=[(i,j,np.asarray(m)) for i,j,m,inl in d['loop_edges'] if inl>=100]
        t=np.asarray(z['stamps'],float); ti=np.clip(np.searchsorted(tr[:,0],t),0,len(tr)-1)
        last=pose2(L['t_map_cam_vio']); lc=pose2(partial_loop_correction(L['center'],L['shift_xy'],L['yaw'],1.0)@L['t_map_cam_vio'])
        p0=[pose2(k.t_map_cam) for k in kfs]
        res={'run':run.name,'live':float(np.median(np.linalg.norm(tr[ti,1:3]-corrected_record_xy(z['xy'],z['dist'],t,json.loads(str(z['loop']))),axis=1)))}
        for ls,cs in GRID:
            opt,n=lap_graph(kfs,d['intr'],last,lc,extra_edges=extra,support={'min_support':1},vio_gate=False,breaks=breaks,loop_scale=ls,close_scale=cs)
            nodes=[[k.stamp,*correction2(p0[i],opt[i])] for i,k in enumerate(kfs)]+[[L['stamp'],*correction2(last,opt[-1])]]
            e=np.linalg.norm(tr[ti,1:3]-corrected_record_xy(z['xy'],z['dist'],t,{'keyframes':nodes}),axis=1)
            res[f'{ls}/{cs}']=[float(np.median(e)),float(np.percentile(e,90))]
        res['nloop']=n; res['breaks']=len(breaks)
        out.write(json.dumps(res)+'\n'); out.flush()
    except Exception as ex:
        print(run.name, type(ex).__name__, ex, file=sys.stderr)
