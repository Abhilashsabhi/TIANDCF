"""Per-bag lead-vehicle series from a raw_extract npz (stage 1 of build_scenes).

Lead = in-ROI detection with the widest box (same rule as the original
pipeline), but the tracker ID is kept so scenes can be split at identity changes.
Output is one row per camera frame that has a lead, on the camera clock.
"""
import numpy as np

W, H = 1280, 720
# original lane trapezoid: bottom 30%-70% of width at y=H, top 48%-52% at y=H/2
def in_roi(x1, y2, x2):
    cx = (x1 + x2) / 2
    ok = y2 >= H * 0.5
    frac = np.clip((y2 - H * 0.5) / (H * 0.5), 0, 1)
    half = W * (0.02 + 0.18 * frac)
    return ok & (np.abs(cx - W / 2) <= half)


def ego_speed(z, t):
    g = z['gnss']
    if len(g) < 2:
        return np.full_like(t, np.nan)
    v = np.hypot(g[:, 4], g[:, 5])
    return np.interp(t, g[:, 1], v)


def radar_lead(z, t, sensor, y_gate=1.8, min_score=None):
    """Nearest in-lane forward radar object at each time t (bag clock). Returns dist, vabs_x."""
    r = z['radar']
    r = r[r[:, 2] == sensor]
    d = np.full(len(t), np.nan); va = np.full(len(t), np.nan)
    if not len(r):
        return d, va
    thr = min_score if min_score is not None else (0.5 if sensor in (24, 25) else 50)
    r = r[(np.abs(r[:, 5]) < y_gate) & (r[:, 4] > 1) & (r[:, 8] >= thr)]
    if not len(r):
        return d, va
    ts, idx = np.unique(r[:, 1], return_index=True)
    groups = np.split(np.arange(len(r)), idx[1:])
    best = np.array([g[np.argmin(r[g, 4])] for g in groups])
    tb = r[best, 1]
    j = np.searchsorted(tb, t)
    for i, ti in enumerate(t):
        c = [k for k in (j[i] - 1, j[i]) if 0 <= k < len(tb)]
        if not c:
            continue
        k = min(c, key=lambda k: abs(tb[k] - ti))
        if abs(tb[k] - ti) <= 0.08:
            d[i] = r[best[k], 4]; va[i] = r[best[k], 9]
    return d, va


def lead_series(z, radar_sensor=24):
    fr, dets, dl = z['frames'], z['dets'], z['det_lidar']
    if not len(dets):
        return None
    off = np.median(fr[:, 1] - fr[:, 0])           # camera header -> bag clock
    t_cam = fr[:, 0] + off
    cls_ok = np.isin(dets[:, 2], [2, 5, 7])          # car, bus, truck as lead candidates
    roi = in_roi(dets[:, 4], dets[:, 7], dets[:, 6])
    cand = np.where(cls_ok & roi)[0]
    if not len(cand):
        return None
    wid = dets[cand, 6] - dets[cand, 4]
    # widest per frame
    order = np.lexsort((-wid, dets[cand, 0]))
    cand, wid = cand[order], wid[order]
    _, first = np.unique(dets[cand, 0], return_index=True)
    lead = cand[first]

    # LiDAR range per detection: nearest-in-time scan with a finite robust depth
    rows = {}
    for r in dl:
        di = int(r[0])
        if np.isfinite(r[6]) and r[5] >= 5:
            if di not in rows or abs(r[2]) < abs(rows[di][2]):
                rows[di] = r
    out = np.full((len(lead), 9), np.nan)
    for k, di in enumerate(lead):
        f = int(dets[di, 0])
        out[k, 0] = t_cam[f]
        out[k, 1] = dets[di, 1]
        out[k, 2] = dets[di, 2]
        out[k, 3] = wid[first][k] if False else dets[di, 6] - dets[di, 4]
        if di in rows:
            out[k, 4] = rows[di][6]                  # d_rob
            out[k, 5] = rows[di][4]                  # d_med (original estimator)
            out[k, 6] = rows[di][2]                  # dt of scan used
    t = out[:, 0]
    out[:, 7] = ego_speed(z, t)
    rd, rv = radar_lead(z, t, radar_sensor)
    out[:, 8] = rd
    return dict(t=t, track=out[:, 1].astype(int), cls=out[:, 2].astype(int), bw=out[:, 3],
                d_rob=out[:, 4], d_med=out[:, 5], dt_scan=out[:, 6], v_ego=out[:, 7],
                radar_d=out[:, 8], radar_va=rv if False else _radar_va(z, t, radar_sensor))


def _radar_va(z, t, sensor):
    return radar_lead(z, t, sensor)[1]
