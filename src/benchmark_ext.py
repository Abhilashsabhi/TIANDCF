"""History ablation (H=10 vs 40, scored from step 40) with NN/LSTM/TF/PINN, rollout-trained, 5-fold bag CV.
Run: CF_H=10 CF_E0=40 python3 src/benchmark_ext.py  (and CF_H=40)"""
import sys, time, pickle, os, numpy as np
from benchmark import *
import benchmark_cv as C
if __name__ == '__main__':
    bags, fold_of = C.folds(); keys = sorted(bags); out = {}
    for f in [int(a) for a in os.environ.get('CF_FOLDS','0,1,2,3,4').split(',')]:
        t0 = time.time()
        test_k = [k for k in keys if fold_of[k] == f]; trv = [k for k in keys if fold_of[k] != f]
        rng = np.random.RandomState(f); rng.shuffle(trv); nv = max(1, len(trv) // 9); val_k, tr_k = trv[:nv], trv[nv:]
        xte, bte = C.windows(bags, test_k, T); xva, _ = C.windows(bags, val_k, T); xtr, _ = C.windows(bags, tr_k, 5)
        for kind in ('NN', 'LSTM', 'TF', 'PINN'):
            for seed in range(2):
                g, v = rollout(C.train_rollout(kind, xtr, xva, seed), xte)
                eg, ev, c = metrics(g, v, xte, True); d = out.setdefault(kind, dict(eg=[], ev=[], c=[], bag=[]))
                d['eg'] += list(eg); d['ev'] += list(ev); d['c'] += list(c); d['bag'] += list(bte)
        print(f'H={H} fold {f} done {time.time()-t0:.0f}s', flush=True)
        pickle.dump(out, open(R + f'ext_H{H}' + os.environ.get('CF_TAG', '') + '.pkl', 'wb'))
    print('ALL_DONE')
