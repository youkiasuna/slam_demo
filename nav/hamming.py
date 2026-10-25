"""ORB 描述子的暴力 2-NN 比對 + 比例測試（Lowe ratio），一次比對多張關鍵幀。

有 CUDA 版 PyTorch 時在 GPU 上算：256 位元的描述子轉成 ±1 向量，Hamming 距離 = (256 − 內積) / 2，
一次矩陣乘法算完當下畫面對全部關鍵幀的距離。全域重新定位每次要比對 67–130 張關鍵幀，CPU 的 BFMatcher
會把 OpenCV 的執行緒攤到所有核心，VIO 恢復期間 relocalizer 吃到約 3 核（b22，更新紀錄 025）。
沒有 GPU 時退回 cv2.BFMatcher，結果相同（同樣的距離、同樣的比例測試，平手時比例測試不通過，與順序無關）。
"""

from __future__ import annotations

import cv2
import numpy as np

try:
    import torch
except ImportError:   # 預設的 ROS 環境沒有 PyTorch，pixi 的 depth 環境才有
    torch = None


def gpu_available() -> bool:
    return torch is not None and torch.cuda.is_available()


class RatioMatcher:
    """match(query, dbs) → 每張關鍵幀一個 (K, 2) int 陣列 [query 索引, 關鍵幀索引]，依 query 索引排序。"""

    def __init__(self, ratio: float = 0.75, use_gpu: bool = True, chunk: int = 32):
        self.ratio = ratio
        self.gpu = use_gpu and gpu_available()
        self.chunk = chunk   # 每次在 GPU 上算幾張關鍵幀（距離矩陣 1000 × 32 × 1000 個 fp16 約 64 MB）
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        if self.gpu:
            self.device = torch.device("cuda")
            self.shifts = torch.arange(7, -1, -1, device=self.device, dtype=torch.uint8)   # 與 np.unpackbits 同順序

    def match(self, query: np.ndarray, dbs: list[np.ndarray]) -> list[np.ndarray]:
        if self.gpu:
            return self._match_gpu(query, dbs)
        return [self._match_cpu(query, d) for d in dbs]

    def _match_cpu(self, query: np.ndarray, db: np.ndarray) -> np.ndarray:
        if db is None or len(db) < 2:
            return np.zeros((0, 2), int)
        good = [(p[0].queryIdx, p[0].trainIdx) for p in self.bf.knnMatch(query, db, k=2)
                if len(p) == 2 and p[0].distance < self.ratio * p[1].distance]
        return np.array(good, int).reshape(-1, 2)

    def _pm1(self, packed: np.ndarray) -> "torch.Tensor":
        """(…, 32) uint8 → (…, 256) 的 ±1 fp16（在 GPU 上解開位元，只傳打包的資料）。"""
        x = torch.from_numpy(np.ascontiguousarray(packed)).to(self.device, non_blocking=True)
        bits = (x.unsqueeze(-1) >> self.shifts) & 1
        return bits.flatten(-2).to(torch.float16).mul_(2).sub_(1)

    def _match_gpu(self, query: np.ndarray, dbs: list[np.ndarray]) -> list[np.ndarray]:
        out: list[np.ndarray] = [np.zeros((0, 2), int)] * len(dbs)
        if query is None or len(query) == 0:
            return out
        q = self._pm1(query)                                            # (Nq, 256)
        idx = [i for i, d in enumerate(dbs) if d is not None and len(d) >= 2]
        for s in range(0, len(idx), self.chunk):
            part = idx[s:s + self.chunk]
            m = max(len(dbs[i]) for i in part)
            packed = np.zeros((len(part), m, query.shape[1]), np.uint8)
            valid = np.zeros((len(part), m), bool)
            for j, i in enumerate(part):
                packed[j, :len(dbs[i])] = dbs[i]
                valid[j, :len(dbs[i])] = True
            d = self._pm1(packed)                                       # (P, M, 256)
            dist = (256.0 - torch.einsum("qb,pmb->pqm", q, d).float()) * 0.5   # (P, Nq, M)，整數距離
            dist.masked_fill_(~torch.from_numpy(valid).to(self.device)[:, None, :], 1e4)
            best, arg = dist.topk(2, dim=2, largest=False)              # (P, Nq, 2)
            ok = best[..., 0] < self.ratio * best[..., 1]
            ok_c, arg_c = ok.cpu().numpy(), arg[..., 0].cpu().numpy()
            for j, i in enumerate(part):
                qi = np.flatnonzero(ok_c[j])
                out[i] = np.stack([qi, arg_c[j, qi]], axis=1).astype(int)
        return out
