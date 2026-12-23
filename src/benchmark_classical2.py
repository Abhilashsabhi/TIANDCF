"""Re-calibrate IDM / OVM / GHR with wider bounds and more generations (5 folds), and check Gipps equilibrium gap."""
import sys, time, pickle, numpy as np
import benchmark as B
from benchmark import *
import benchmark_cv as C
B.CLASSICAL['IDM'] = (B.CLASSICAL['IDM'][0], [(5, 80), (0.2, 4), (0.2, 5), (0.2, 6), (0.5, 10)], False)
B.CLASSICAL['GHR'] = (B.CLASSICAL['GHR'][0], [(1e-3, 100), (-1, 3), (-1, 3)], False)
if __name__ == '__main__':
    bags, fold_of = C.folds(); keys = sorted(bags); out = {}; t0 = time.time(); allx = []
    for f in range(5):
        test_k = [k for k in keys if fold_of[k] == f]; trv = [k for k in keys if fold_of[k] != f]
        r2 = np.random.RandomState(f); r2.shuffle(trv); nv = max(1, len(trv) // 9); tr_k = trv[nv:]
        xte, bte = C.windows(bags, test_k, T); xtr, _ = C.windows(bags, tr_k, 5); allx.append(xte)
        cal = xtr[np.random.RandomState(0).choice(len(xtr), 800, replace=False)]
        for name in ('IDM', 'OVM', 'GHR'):
            p, sim, ab = calibrate(name, cal, 0, maxit=100); g, v = sim(p, xte); eg, ev, c = metrics(g, v, xte, True)
            d = out.setdefault(name, dict(eg=[], c=[], bag=[], p=[], ab=[])); d['eg'] += list(eg); d['c'] += list(c); d['bag'] += list(bte); d['p'].append([float(a) for a in p]); d['ab'].append(ab)
        print(f'fold {f} done {time.time()-t0:.0f}s', flush=True)
    X = np.concatenate(allx); m = (X[:, :, 1] > 12) & (X[:, :, 1] < 16)
    out['data_gap_at_14ms'] = (float(np.median(X[:, :, 0][m])), float(np.percentile(X[:, :, 0][m], 25)), float(np.percentile(X[:, :, 0][m], 75)))
    pickle.dump(out, open(R + 'classical2.pkl', 'wb')); print('ALL_DONE')
