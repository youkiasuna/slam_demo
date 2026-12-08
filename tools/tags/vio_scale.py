"""用貼紙檢查 VIO 尺度：同一張貼紙 6 s 內的兩次偵測（< 2 m），相機位移的「真值」= 兩次 相機→貼紙 向量（PnP 長度、VIO 旋轉）之差，
和 VIO 的相機位移比（最小平方）。12-08：1.04（地板里程算的路徑只有 VIO 的 1/1.38）。
用法：python tools/tags/vio_scale.py <run> <offline_map 標籤>"""
import sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot

run, lab = sys.argv[1], sys.argv[2]
tum = np.loadtxt(f"{run}/offline_map/{lab}/slam_base.tum")
def rpy(x, y, z, r, p, yw):
    m = np.eye(4); m[:3, :3] = Rot.from_euler("xyz", [r, p, yw]).as_matrix(); m[:3, 3] = [x, y, z]; return m
Tb = rpy(0.195, 0.065, 0.08, -0.021293, -0.0521853, 0) @ rpy(0, 0, 0, -1.5708, 0, -1.5708)   # car.urdf 相機光學座標
det = np.load(f"{run}/tags_det.npz")["det"]
A, B = [], []
for tid in np.unique(det[:, 1]).astype(int):
    rows = det[(det[:, 1] == tid) & (np.linalg.norm(det[:, 2:5], axis=1) < 2.0)]
    S = []
    for r in rows:
        i = int(np.argmin(np.abs(tum[:, 0] - r[0])))
        if abs(tum[i, 0] - r[0]) > 0.04:
            continue
        m = np.eye(4); m[:3, :3] = Rot.from_quat(tum[i, 4:8]).as_matrix(); m[:3, 3] = tum[i, 1:4]; M = m @ Tb
        S.append((r[0], M[:3, 3], M[:3, :3] @ r[2:5]))
    for a in range(len(S)):
        for b in range(a + 1, len(S)):
            if S[b][0] - S[a][0] > 6:
                break
            dv, dt = S[b][1] - S[a][1], S[a][2] - S[b][2]
            if np.linalg.norm(dt[:2]) > 0.3:
                A.append(dv[:2]); B.append(dt[:2])
A, B = np.array(A), np.array(B)
ratio = np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)
print(f"配對 {len(A)}、最小平方比例 VIO/貼紙 {np.sum(A * B) / np.sum(B * B):.2f}、逐對中位 {np.median(ratio):.2f}（p25 {np.percentile(ratio, 25):.2f}、p75 {np.percentile(ratio, 75):.2f}）")
