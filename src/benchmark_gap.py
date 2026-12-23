"""Sensitivity of the benchmark to the gap definition gap = LiDAR range - c (c: sensor-to-bumper allowance).
Same 5-fold recording-level protocol as benchmark_cv.py; IDM, constant speed, rollout NN/LSTM (1 seed)."""
import sys, time, pickle, numpy as np
import benchmark as B
from benchmark import *
import benchmark_cv as C
OFFS = [0.5, 1.5, 2.5, 3.5]
if __name__ == '__main__':
    bags, fold_of = C.folds(); keys = sorted(bags); out = {}
    for c in OFFS:
        C.VEH_LEN = c; t0 = time.time(); o = out.setdefault(c, {})
        for f in range(5):
            test_k = [k for k in keys if fold_of[k] == f]; trv = [k for k in keys if fold_of[k] != f]
            rng = np.random.RandomState(f); rng.shuffle(trv); nv = max(1, len(trv) // 9); val_k, tr_k = trv[:nv], trv[nv:]
            xte, bte = C.windows(bags, test_k, T); xva, _ = C.windows(bags, val_k, T); xtr, _ = C.windows(bags, tr_k, 5)
            cal = xtr[np.random.RandomState(0).choice(len(xtr), min(800, len(xtr)), replace=False)]
            def add(name, g, v):
                eg, ev, cc = metrics(g, v, xte, True); d = o.setdefault(name, dict(eg=[], ev=[], c=[], bag=[]))
                d['eg'] += list(eg); d['ev'] += list(ev); d['c'] += list(cc); d['bag'] += list(bte)
            g, v = rollout(lambda h, vl: np.zeros(len(h)), xte); add('ConstSpeed', g, v)
            p, sim, ab = calibrate('IDM', cal, 0); g, v = sim(p, xte); add('IDM', g, v)
            o.setdefault('_params', []).append([float(a) for a in p])
            for kind in ('NN', 'LSTM'):
                add(f'{kind}_rollout', *rollout(C.train_rollout(kind, xtr, xva, 0), xte))
            print(f'offset {c} fold {f} done {time.time()-t0:.0f}s', flush=True)
        pickle.dump(out, open(R + 'gap_sens.pkl', 'wb'))
    print('ALL_DONE')
