import sys, time, numpy as np
import benchmark as B
from benchmark import *
import benchmark_cv as C
bags, fold_of = C.folds(); keys = sorted(bags); f = 0
test_k = [k for k in keys if fold_of[k] == f]; trv = [k for k in keys if fold_of[k] != f]
r2 = np.random.RandomState(f); r2.shuffle(trv); nv = max(1, len(trv) // 9); tr_k = trv[nv:]
xte, _ = C.windows(bags, test_k, T); xtr, _ = C.windows(bags, tr_k, 5)
cal = xtr[np.random.RandomState(0).choice(len(xtr), 800, replace=False)]
def run(name, bounds=None, maxit=60, seed=0):
    old = B.CLASSICAL[name]
    if bounds is not None: B.CLASSICAL[name] = (old[0], bounds, old[2])
    t0 = time.time(); p, sim, ab = B.calibrate(name, cal, 0, seed=seed, maxit=maxit)
    g, v = sim(p, cal); tr = metrics(g, v, cal)['rmse_gap']; g, v = sim(p, xte); te = metrics(g, v, xte)
    B.CLASSICAL[name] = old
    print(f'{name:6s} maxit={maxit} seed={seed} train {tr:.2f} test {te["rmse_gap"]:.2f} coll {te["collision_rate"]:.2f} params {np.round(p,2)} atbound {ab} {time.time()-t0:.0f}s', flush=True)
g, v = rollout(lambda h, vl: np.zeros(len(h)), xte); print('const', metrics(g, v, xte)['rmse_gap'])
run('IDM'); run('IDM', [(5, 80), (0.2, 4), (0.2, 5), (0.2, 6), (0.5, 10)])
for s in (0, 1, 2): run('Gipps', maxit=200, seed=s)
run('Gipps', [(5, 45), (0.2, 4), (0.5, 8), (0.5, 8), (0.1, 2.5), (0.5, 10)], maxit=60, seed=0)
run('GHR'); run('GHR', [(1e-3, 100), (-1, 3), (-1, 3)], maxit=100)
run('OVM'); run('OVM', maxit=150)
