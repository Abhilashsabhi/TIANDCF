"""Propagate measured range noise into the benchmark: models trained on clean data, test windows (history and
reference) perturbed with (a) white Gaussian noise at the radar-LiDAR within-recording robust sigma, (b) empirical
radar-LiDAR residuals sampled by range bin (heavy-tailed upper bound: includes radar association errors)."""
import sys, os, time, pickle, numpy as np
import benchmark as B
from benchmark import *
import benchmark_cv as C
S = [s for s in pickle.load(open(R + 'stage1_lead.pkl', 'rb')) if s['radar_sensor'] == 24]
BINS = [0, 10, 20, 30, 50, 1e9]; res = [[] for _ in BINS[:-1]]
for s in S:
    m = np.isfinite(s['d_rob']) & np.isfinite(s['radar_d'])
    if m.sum() < 30: continue
    d, r = s['d_rob'][m], s['radar_d'][m] - s['d_rob'][m]; r = r - np.median(r)
    for k in range(len(BINS) - 1):
        q = (d >= BINS[k]) & (d < BINS[k + 1]); res[k] += list(r[q][::5])
res_full = [np.array(x) for x in res]; res = res_full; print('residual sizes', [len(x) for x in res], 'robust sigma', [round(1.4826 * np.median(np.abs(x)), 2) for x in res], flush=True)
SIG = 1.4826 * 0.25
CAP = {'trim1': 1.0, 'trim2': 2.0}
def perturb(x, kind, rng):
    y = x.copy(); g = y[:, :, 0] + 1.5
    if kind == 'gauss': n = rng.normal(0, SIG, g.shape)
    else:
        pool = [r_[np.abs(r_) <= CAP[kind]] if kind in CAP else r_ for r_ in res]
        n = np.zeros_like(g); b = np.clip(np.searchsorted(BINS, g, side='right') - 1, 0, len(res) - 1)
        for k in range(len(res)):
            q = b == k; n[q] = rng.choice(pool[k], q.sum())
    y[:, :, 0] = np.maximum(y[:, :, 0] + n, 0.1); return y
if __name__ == '__main__':
    bags, fold_of = C.folds(); keys = sorted(bags); out = {}; rng = np.random.RandomState(0); t0 = time.time()
    for f in range(5):
        test_k = [k for k in keys if fold_of[k] == f]; trv = [k for k in keys if fold_of[k] != f]
        r2 = np.random.RandomState(f); r2.shuffle(trv); nv = max(1, len(trv) // 9); val_k, tr_k = trv[:nv], trv[nv:]
        xte, bte = C.windows(bags, test_k, T); xva, _ = C.windows(bags, val_k, T); xtr, _ = C.windows(bags, tr_k, 5)
        cal = xtr[np.random.RandomState(0).choice(len(xtr), min(800, len(xtr)), replace=False)]
        p, sim, ab = calibrate('IDM', cal, 0); accs = {k: C.train_rollout(k, xtr, xva, 0) for k in ('NN', 'LSTM')}
        for kind in os.environ.get('NOISE_KINDS', 'clean,gauss,empirical,trim1,trim2').split(','):
            for rep in range(1 if kind == 'clean' else 3):
                xt = xte if kind == 'clean' else perturb(xte, kind, rng)
                tag = f'{kind}{rep}'; o = out.setdefault(tag, {})
                for name, fn in (('ConstSpeed', None), ('IDM', None), ('NN', 'NN'), ('LSTM', 'LSTM')):
                    if name == 'ConstSpeed': g, v = rollout(lambda h, vl: np.zeros(len(h)), xt)
                    elif name == 'IDM': g, v = sim(p, xt)
                    else: g, v = rollout(accs[fn], xt)
                    eg, ev, c = metrics(g, v, xt, True); d = o.setdefault(name, dict(eg=[], c=[], bag=[]))
                    d['eg'] += list(eg); d['c'] += list(c); d['bag'] += list(bte)
        print(f'fold {f} done {time.time()-t0:.0f}s', flush=True)
        pickle.dump(out, open(R + 'noise_results.pkl', 'wb'))
    print('ALL_DONE')
