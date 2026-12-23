"""R2: why does calibrated IDM give T~0.5 s and a_max~0.5 m/s^2? Compare calibration objectives and a fixed-T fit."""
import sys, time, pickle, numpy as np
import benchmark as B
from benchmark import *
import benchmark_cv as C
bags, fold_of = C.folds(); keys = sorted(bags); out = {}
BASE = [(5, 80), (0.2, 4), (0.2, 5), (0.2, 6), (0.5, 10)]
def calib(bounds, x, tlen=150, onestep=False):
    B.CLASSICAL['IDM'] = (B.idm, bounds, False); oT = B.T; B.T = tlen
    try:
        if not onestep: p, sim, ab = B.calibrate('IDM', x, 0, maxit=80)
        else:
            from scipy.optimize import differential_evolution
            Hh = B.H; X = x[:, :, :]; gap, v, vl = X[:, :, 0], X[:, :, 1], X[:, :, 3]; a = (v[:, 1:] - v[:, :-1]) / DT
            hist = np.stack([gap[:, Hh - 1:-1], v[:, Hh - 1:-1], vl[:, Hh - 1:-1] - v[:, Hh - 1:-1]], 2); a = a[:, Hh - 1:]
            def obj(p):
                h = hist.reshape(-1, 3)[:, None, :]; return float(np.mean((B.idm(p, h, vl[:, Hh - 1:-1].reshape(-1)) - a.reshape(-1)) ** 2))
            p = differential_evolution(obj, bounds, maxiter=80, popsize=12, seed=0, tol=1e-6, polish=False).x
    finally: B.T = oT
    return p
def evalp(p, x):
    B.CLASSICAL['IDM'] = (B.idm, BASE, False)
    g, v = rollout(lambda h, vl: B.idm(p, h, vl), x); return metrics(g, v, x, True)
for f in range(5):
    t0 = time.time(); test_k = [k for k in keys if fold_of[k] == f]; trv = [k for k in keys if fold_of[k] != f]
    r2 = np.random.RandomState(f); r2.shuffle(trv); nv = max(1, len(trv) // 9); tr_k = trv[nv:]
    xte, bte = C.windows(bags, test_k, T); xtr, _ = C.windows(bags, tr_k, 5)
    cal = xtr[np.random.RandomState(0).choice(len(xtr), 800, replace=False)]
    seg = np.concatenate([cal[:, s:s + 40] for s in range(0, 100, 20)])        # 4-s segments (1 s history + 3 s rollout)
    cfg = {'rollout14': lambda: calib(BASE, cal), 'rollout3': lambda: calib(BASE, seg, 40), 'onestep': lambda: calib(BASE, cal, onestep=True),
           'T1.0': lambda: calib([(5, 80), (1.0, 1.0001), (0.2, 5), (0.2, 6), (0.5, 10)], cal), 'T1.5': lambda: calib([(5, 80), (1.5, 1.5001), (0.2, 5), (0.2, 6), (0.5, 10)], cal)}
    for name, fn in cfg.items():
        p = fn(); eg, ev, c = evalp(p, xte); d = out.setdefault(name, dict(eg=[], ev=[], c=[], bag=[], p=[]))
        d['eg'] += list(eg); d['ev'] += list(ev); d['c'] += list(c); d['bag'] += list(bte); d['p'].append([float(a) for a in p])
    a_ego = (cal[:, 1:, 1] - cal[:, :-1, 1]) / DT; m = (cal[:, :, 1] > 12) & (cal[:, :, 1] < 16)
    out.setdefault('data', []).append(dict(a_pct=np.percentile(a_ego, [1, 50, 99]).tolist(), gap_over_v=float(np.median(cal[:, :, 0][m] / cal[:, :, 1][m]))))
    print(f'fold {f} done {time.time()-t0:.0f}s', flush=True)
pickle.dump(out, open(R + 'diag_idm.pkl', 'wb')); print('ALL_DONE')
