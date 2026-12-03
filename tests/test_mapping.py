import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "tools"))
import frames  # noqa: E402
import generate_world as gw  # noqa: E402
from mapping.evaluate import dilate, evaluate  # noqa: E402
from mapping.gt_map import gt_grid  # noqa: E402
from mapping.occupancy import FREE, OCCUPIED, UNKNOWN, GridSpec, MapperParams, OccupancyMapper  # noqa: E402

W, H, F = 160, 120, 100.0
INTR = (F, F, W / 2, H / 2)
# 測試影像焦距小，取樣要密一點，2 m 外相鄰射線間隔才會小於格子
DENSE = MapperParams(pixel_stride=2)


def camera_pose(x=0.0, y=0.0, yaw=0.0, height=0.16):
    """相機光學座標 → 世界座標；車頭朝 yaw。"""
    c, s = np.cos(yaw), np.sin(yaw)
    r_world_base = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    t = np.eye(4)
    t[:3, :3] = r_world_base @ frames.R_BASE_OPTICAL
    t[:3, 3] = (x, y, height)
    return t


def render_wall(t_wc, wall_x=2.0, wall_top=1.0):
    """解析渲染：x = wall_x 的牆（高 wall_top）加上 z = 0 的地板，其餘看不到（inf）。"""
    v, u = np.mgrid[0:H, 0:W]
    d_cam = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u, float)], axis=-1)
    d_world = d_cam @ t_wc[:3, :3].T
    o = t_wc[:3, 3]
    depth = np.full((H, W), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_wall = (wall_x - o[0]) / d_world[..., 0]
        z_at_wall = o[2] + s_wall * d_world[..., 2]
        hit_wall = (s_wall > 0) & (z_at_wall >= 0) & (z_at_wall <= wall_top)
        s_floor = -o[2] / d_world[..., 2]
        hit_floor = (s_floor > 0) & (d_world[..., 2] < 0)
    s = np.where(hit_wall, s_wall, np.inf)
    s = np.where(hit_floor & (s_floor < s), s_floor, s)
    depth[np.isfinite(s)] = s[np.isfinite(s)]  # 方向向量的 z 分量為 1，所以 s 就是深度
    return depth


def test_wall_is_occupied_and_space_in_front_is_free():
    spec = GridSpec(resolution=0.05, origin_xy=(-1.0, -2.0), size_xy=(80, 80))
    mapper = OccupancyMapper(spec, DENSE)
    t = camera_pose()
    for _ in range(3):
        mapper.integrate(render_wall(t), INTR, t)
    grid = mapper.grid()
    cell = lambda x, y: tuple(spec.world_to_cell(np.array([[x, y]]))[0])
    assert grid[cell(2.01, 0.0)] == OCCUPIED
    assert grid[cell(1.0, 0.0)] == FREE
    assert grid[cell(2.6, 0.0)] == UNKNOWN          # 牆後面看不到
    assert grid[cell(-0.5, 0.0)] == UNKNOWN         # 相機後方


def test_wall_taller_than_obstacle_band_is_still_marked():
    spec = GridSpec(resolution=0.05, origin_xy=(-1.0, -2.0), size_xy=(80, 80))
    mapper = OccupancyMapper(spec, DENSE)
    t = camera_pose()
    for _ in range(3):
        mapper.integrate(render_wall(t, wall_top=3.0), INTR, t)
    cell = tuple(spec.world_to_cell(np.array([[2.01, 0.0]]))[0])
    assert mapper.grid()[cell] == OCCUPIED


def test_mark_free_disk():
    spec = GridSpec(resolution=0.05, origin_xy=(-1.0, -1.0), size_xy=(40, 40))
    mapper = OccupancyMapper(spec)
    mapper.mark_free_disk((0.0, 0.0), 0.25)
    grid = mapper.grid()
    assert grid[20, 20] == FREE and grid[0, 0] == UNKNOWN


def test_gt_grid_has_walls_and_obstacles(tmp_path):
    manifest = gw.generate_world(tmp_path / "w", seed=42)
    spec = GridSpec()
    gt = gt_grid(manifest, spec)
    cell = lambda x, y: tuple(spec.world_to_cell(np.array([[x, y]]))[0])
    assert gt[cell(3.95, 0.0)] == OCCUPIED
    assert gt[cell(-2.8, 0.0)] == FREE
    assert gt[cell(4.3, 0.0)] == UNKNOWN
    o = manifest["obstacles"][0]
    assert gt[cell(o["x"], o["y"])] == OCCUPIED


def test_evaluate_perfect_and_unknown():
    gt = np.full((10, 10), FREE, np.int8)
    gt[0, :] = OCCUPIED
    perfect = evaluate(gt.copy(), gt)
    assert perfect["occ_iou"] == 1.0 and perfect["known_ratio"] == 1.0 and perfect["false_free_rate"] == 0.0
    empty = evaluate(np.full_like(gt, UNKNOWN), gt)
    assert empty["known_ratio"] == 0.0 and empty["occ_iou"] == 0.0


def test_evaluate_flags_false_free():
    gt = np.full((10, 10), FREE, np.int8)
    gt[5, 5] = OCCUPIED
    pred = np.full_like(gt, FREE)
    report = evaluate(pred, gt)
    assert report["false_free_rate"] == pytest.approx(1 / 100)


def test_dilate():
    m = np.zeros((5, 5), bool)
    m[2, 2] = True
    assert dilate(m, 1).sum() == 5


def test_frame_scale_recovers_known_scale():
    import rescale_depth as rd
    t = camera_pose()
    depth = render_wall(t, wall_top=3.0)
    rng = np.random.default_rng(0)
    # 牆上隨機取點當成 VIO 特徵點（世界座標）
    pts = np.stack([np.full(200, 2.0), rng.uniform(-0.8, 0.8, 200), rng.uniform(0.2, 0.9, 200)], 1)
    pred = np.where(np.isfinite(depth), depth / 1.3, 0.0)   # 預測深度系統性少 1.3 倍
    scale, n = rd.frame_scale(pts, t, pred, INTR)
    assert n >= 15
    assert scale == pytest.approx(1.3, rel=0.03)


def test_ray_over_low_obstacle_does_not_clear_it():
    """看向遠處高牆的射線從矮箱子上方越過，箱子仍要標成 occupied。"""
    spec = GridSpec(resolution=0.05, origin_xy=(-1.0, -2.0), size_xy=(100, 80))
    mapper = OccupancyMapper(spec, DENSE)
    t = camera_pose()
    box = (1.0, 1.2)   # x 範圍，高 0.3 m 的矮箱子
    for _ in range(3):
        wall = render_wall(t, wall_x=3.0, wall_top=3.0)
        near = render_wall(t, wall_x=box[0], wall_top=0.3)
        depth = np.where(np.isfinite(near) & (near < wall), near, wall)
        mapper.integrate(depth, INTR, t)
    cell = tuple(spec.world_to_cell(np.array([[1.01, 0.0]]))[0])
    assert mapper.grid()[cell] == OCCUPIED


def test_inverse_affine_fit_recovers_depth():
    import rescale_depth as rd
    t = camera_pose()
    depth = render_wall(t, wall_top=3.0)
    rng = np.random.default_rng(1)
    wall = np.stack([np.full(100, 2.0), rng.uniform(-0.8, 0.8, 100), rng.uniform(0.2, 0.9, 100)], 1)
    floor = np.stack([rng.uniform(0.6, 1.9, 100), rng.uniform(-0.3, 0.3, 100), np.zeros(100)], 1)
    pts = np.concatenate([wall, floor])   # 深度要有範圍，兩個參數才分得開
    a, b = 0.02, 0.1
    disparity = np.where(np.isfinite(depth), (1.0 / depth - b) / a, 0.0)   # 反深度 = a·視差 + b
    fit, n = rd.frame_inverse_affine(pts, t, disparity, INTR)
    assert n >= 15
    assert fit[0] == pytest.approx(a, rel=0.05) and fit[1] == pytest.approx(b, abs=0.02)


def test_loop_rebuild_from_downsampled_depth_matches_full():
    """迴環重建用的降取樣深度（每 4 像素、pixel_stride 2）取到與原解析度 pixel_stride 8 相同的像素，地圖應幾乎相同。"""
    from nav.live_mapper import RECORD_STRIDE, record_depth, record_intrinsics

    full = OccupancyMapper(GridSpec(0.05, (-1.0, -3.0), (100, 120)), MapperParams(pixel_stride=8))
    small = OccupancyMapper(full.spec, MapperParams(pixel_stride=8 // RECORD_STRIDE))
    for yaw in np.radians([-30, -10, 10, 30]):
        t = camera_pose(yaw=yaw)
        depth = render_wall(t, wall_x=2.025)   # 牆放在格子中間：在格子邊界上時 1e-7 的誤差就會換格
        full.integrate(depth, INTR, t)
        small.integrate(record_depth(depth).astype(np.float32), record_intrinsics(INTR), t)
    a, b = full.grid() == OCCUPIED, small.grid() == OCCUPIED
    assert a.sum() > 20
    assert (a & b).sum() / (a | b).sum() > 0.95


def _live_frames(n, bad_from=None):
    """模擬即時建圖：第 i 張在 x = 0.1 i、時間戳 i 秒；bad_from 之後位姿是錯的（VIO 發散）。"""
    from nav.live_mapper import record_depth

    frames_ = []
    for i in range(n):
        t_true = camera_pose(x=0.1 * i, yaw=np.radians(10 * np.sin(i)))
        depth = render_wall(t_true, wall_x=2.025)
        t_est = camera_pose(x=0.1 * i, y=0.8 * (i - bad_from + 1), yaw=0.5) if bad_from is not None and i >= bad_from else t_true
        frames_.append((depth, t_est, float(i)))
    records = [(record_depth(d), t, t[:2, 3].copy(), 0.0, s) for d, t, s in frames_]
    return frames_, records


def test_map_rollback_restores_state_before_cutoff():
    """回滾 = 快照 + 重播紀錄，結果應和「只整合截止時間前的影格」相同。"""
    from nav.live_mapper import MapHistory

    spec = GridSpec(0.05, (-1.0, -3.0), (100, 120))
    frames_, records = _live_frames(14, bad_from=10)
    for cutoff in (2.5, 8.0, 10.0):
        live = OccupancyMapper(spec, MapperParams(pixel_stride=8))
        hist = MapHistory(period_s=3.0)
        rec = []
        for (depth, t, s), r in zip(frames_, records):
            live.integrate(depth, INTR, t)
            live.mark_free_disk((t[0, 3], t[1, 3]), 0.2)
            rec.append(r)
            hist.maybe_snapshot(live, s, len(rec))
        kept = hist.rollback(live, rec, cutoff, INTR, 0.2)
        ref = OccupancyMapper(spec, MapperParams(pixel_stride=8))
        for depth, t, s in frames_:
            if s < cutoff:
                ref.integrate(depth, INTR, t)
                ref.mark_free_disk((t[0, 3], t[1, 3]), 0.2)
        assert [r[4] for r in kept] == [s for _, _, s in frames_ if s < cutoff]
        assert live.frames == ref.frames
        a, b = live.grid(), ref.grid()
        assert (a == b).all(), cutoff    # 錯誤位姿的影格會改變約 1.3% 的格子；回滾後應完全一致
        assert all(sn.stamp < cutoff for sn in hist.snapshots)


def test_lock_known_keeps_lap_cells_and_fills_unknown():
    # 建圖圈看到 x = 2 的牆後鎖住；之後定位偏了 0.5 m（看起來牆在 x = 2.5）：原本的牆不能被 free 射線擦掉，牆後 unknown 的格子照常補上
    spec = GridSpec(resolution=0.05, origin_xy=(-1.0, -2.0), size_xy=(80, 80))
    cell = lambda x, y: tuple(spec.world_to_cell(np.array([[x, y]]))[0])
    t = camera_pose()
    for locked in (False, True):
        mapper = OccupancyMapper(spec, DENSE)
        for _ in range(3):
            mapper.integrate(render_wall(t), INTR, t)
        if locked:
            assert mapper.lock_known() > 0
        for _ in range(10):
            mapper.integrate(render_wall(t, wall_x=2.5), INTR, t)
        grid = mapper.grid()
        assert grid[cell(2.51, 0.0)] == OCCUPIED
        assert (grid[cell(2.01, 0.0)] == OCCUPIED) == locked


def _room_field():
    from mapping.scan_match import LikelihoodField, ScanMatchParams
    spec = GridSpec()
    x, y = spec.cell_centers()
    occ = ((np.abs(np.abs(x) - 3.0) < 0.05) & (np.abs(y) < 3.05)) | ((np.abs(np.abs(y) - 3.0) < 0.05) & (np.abs(x) < 3.05))
    occ |= (np.abs(x - 1.0) < 0.25) & (np.abs(y + 0.5) < 0.4)
    p = ScanMatchParams()
    return LikelihoodField(occ, spec, p.sigma), np.stack([x[occ], y[occ]], 1), p


def test_scan_match_recovers_pose_offset():
    """估計位姿偏 (0.2, −0.15)、3° 時，障礙點對回建圖圈地圖的修正抵消偏差（誤差在半格內）。"""
    import math
    from mapping.scan_match import correction_matrix, match, transform
    field, occ_xy, p = _room_field()
    c = np.array([0.5, 0.8])
    seen = occ_xy[(np.linalg.norm(occ_xy - c, axis=1) < 3.5) & (occ_xy[:, 0] > c[0] - 0.5)]
    seen = seen + np.random.default_rng(0).normal(0.0, 0.01, seen.shape)   # 格子中心上的點在一格內怎麼移分數都一樣
    err = (0.2, -0.15, math.radians(3.0))
    est = transform(seen, c, *err)
    r = match(field, est, c + err[:2], p)
    assert r.inliers == r.points and r.min_drop > 0.1
    m = correction_matrix(r, c + err[:2])
    back = est @ m[:2, :2].T + m[:2, 3]
    assert np.abs(back - seen).max() < 0.025


def test_scan_match_single_wall_is_degenerate():
    """只看到一面牆：沿牆方向怎麼移分數都一樣，尖度為 0，不能接受。"""
    from mapping.scan_match import match, transform
    from nav.live_mapper import scan_ok
    field, occ_xy, p = _room_field()
    c = np.array([0.5, 0.8])
    wall = occ_xy[(occ_xy[:, 0] > 2.9) & (np.abs(occ_xy[:, 1]) < 1.0)]
    r = match(field, transform(wall, c, 0.1, 0.1, 0.0), c, p)
    assert r.min_drop < 0.02
    assert not scan_ok(r, 30, 30, 0.1)


def test_mark_free_disk_override_clears_locked_phantom():
    """鎖住的格子平常不會被車體圓盤改掉；位姿確認過時（override_locked）車子站的地方一定可通行，畫錯的障礙物要清掉。"""
    m = OccupancyMapper(GridSpec(), MapperParams())
    x, y = m.spec.cell_centers()
    near = (x - 0.0) ** 2 + (y - 0.0) ** 2 <= 0.2 ** 2
    m.logodds[near] = 3.0                      # 畫錯、被鎖住的障礙物
    m.lock_known()
    m.mark_free_disk((0.0, 0.0), 0.2)
    assert (m.grid()[near] == OCCUPIED).all()
    m.mark_free_disk((0.0, 0.0), 0.2, override_locked=True)
    assert (m.grid()[near] == FREE).all()
    m.integrate(np.full((48, 64), np.nan, np.float32), (50.0, 50.0, 32.0, 24.0), np.eye(4))   # 之後的整合不會還原
    assert (m.grid()[near] == FREE).all()


def test_observable_correction_keeps_only_perpendicular_to_single_wall():
    """只看到一面牆（x = 3 的牆，沿 y）時估計位姿偏 (0.1, 0.1)：整體退化，但垂直牆的 x 分量可觀 → 只修 x。"""
    from mapping.scan_match import match, observable_correction, transform
    field, occ_xy, p = _room_field()
    c = np.array([0.5, 0.8])
    wall = occ_xy[(occ_xy[:, 0] > 2.9) & (np.abs(occ_xy[:, 1]) < 1.0)]
    wall = wall + np.random.default_rng(1).normal(0.0, 0.01, wall.shape)
    r = match(field, transform(wall, c, 0.1, 0.1, 0.0), c, p)
    assert r.min_drop < 0.02 and r.perp_drop > 0.1
    dx, dy, _ = observable_correction(r, 0.1)
    assert abs(dx + 0.1) < 0.03 and abs(dy) < 1e-9


def reference_integrate(m, depth, intr, t_wc):
    """081 以前的寫法（每條射線都展開、np.unique 去重），用來檢查分組展開（更新紀錄 082）逐格相同。"""
    p = m.params
    pts_cam = m._rays(depth, *intr)
    pts = pts_cam @ t_wc[:3, :3].T + t_wc[:3, 3]
    origin = t_wc[:3, 3]
    ranges = np.linalg.norm(pts_cam, axis=1)
    is_obstacle = (pts[:, 2] >= p.obstacle_min_z) & (pts[:, 2] <= p.obstacle_max_z) & (ranges <= p.max_range)
    is_floor = pts[:, 2] <= p.floor_max_z
    far = ~(is_obstacle | is_floor) | (ranges > p.max_range)
    direction = pts[:, :2] - origin[:2]
    dist2d = np.linalg.norm(direction, axis=1)
    limit = np.where(far, np.minimum(dist2d, p.max_range), dist2d)
    scale = np.divide(limit, dist2d, out=np.ones_like(limit), where=dist2d > 1e-9)
    end_z = origin[2] + (pts[:, 2] - origin[2]) * scale
    start = m.spec.world_to_cell(origin[None, :2])[0]
    delta = m.spec.world_to_cell(origin[:2] + direction * scale[:, None]) - start
    n = np.abs(delta).max(axis=1) + 1
    ray = np.repeat(np.arange(len(n)), n)
    step = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    t = np.where(n[ray] > 1, step / np.maximum(n[ray] - 1, 1), 0.0)
    cells = np.round(start + delta[ray] * t[:, None]).astype(np.int64)
    low = origin[2] + (end_z[ray] - origin[2]) * t <= p.clear_max_z
    last = step == n[ray] - 1
    lin = lambda c: np.unique(c[m.spec.in_bounds(c)] @ np.array([m.spec.size_xy[0], 1]))
    hits = lin(cells[last & (is_obstacle & ~far)[ray]])
    free = np.setdiff1d(lin(cells[low & ((is_floor & ~far)[ray] | ~last)]), hits, assume_unique=True)
    m._update(free, p.miss_logodds)
    m._update(hits, p.hit_logodds)


def test_grouped_ray_expansion_matches_reference():
    """終點格 + 分類相同的射線只展開終點最低的一條（082）：和每條都展開的結果逐格相同。
    長方形格子（抓 i/j 寫反）、相機靠近邊界（射線出界）、深度隨機放大縮小（有地板、障礙、太高、太遠的點）。"""
    rng = np.random.default_rng(0)
    spec = GridSpec(resolution=0.05, origin_xy=(-1.0, -1.5), size_xy=(90, 60))
    new, ref = OccupancyMapper(spec, DENSE), OccupancyMapper(spec, DENSE)
    for k in range(12):
        t = camera_pose(x=rng.uniform(-1.2, 2.0), y=rng.uniform(-1.6, 1.4), yaw=rng.uniform(-np.pi, np.pi),
                        height=rng.uniform(0.1, 0.4))
        depth = render_wall(t, wall_x=rng.uniform(1.0, 3.0), wall_top=rng.uniform(0.05, 2.0))
        noisy = rng.random(depth.shape) < 0.3
        depth[noisy] *= rng.uniform(0.3, 3.0, noisy.sum())
        new.integrate(depth, INTR, t)
        reference_integrate(ref, depth, INTR, t)
        if k == 6:
            new.lock_known()
            ref.lock_known()
        ref.restore_locked()
    assert (new.logodds != 0).sum() > 500
    np.testing.assert_array_equal(new.logodds, ref.logodds)


def test_mark_free_disk_bbox_matches_full_grid():
    """圓盤只算外接框（082）：和整張格子算的結果相同，含部分或完全出界。"""
    spec = GridSpec(resolution=0.05, origin_xy=(-1.0, -1.5), size_xy=(90, 60))
    x, y = spec.cell_centers()
    for xy, r in (((0.013, -0.027), 0.2), ((-1.05, 0.0), 0.25), ((3.45, 1.45), 0.3), ((9.0, 9.0), 0.2), ((0.0, 0.0), 0.001)):
        m = OccupancyMapper(spec)
        m.mark_free_disk(xy, r)
        expect = np.where((x - xy[0]) ** 2 + (y - xy[1]) ** 2 <= r ** 2, m.params.free_threshold - 0.1, 0.0)
        np.testing.assert_array_equal(m.logodds, expect.astype(np.float32))
