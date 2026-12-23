"""7x7 cross-dataset generalisation: train on one dataset, closed-loop test on all (H=10, same horizon)."""
import config
import sys, os, time, pickle, numpy as np
from benchmark import *
import benchmark as B
import benchmark_cv as C
EXT = config.EXT
CAP_TRAIN, CAP_TEST = 6000, 1500

def ext(name, split):
    a = np.load(f'{EXT}{name}_{split}.npy', allow_pickle=True).astype(np.float32)   # (N,4,L): gap, v_ego, v_rel, v_lead
    if a.shape[2] == 375:                                    # HighD 25 Hz -> 10 Hz
        tt = np.linspace(0, 374, T); a = np.stack([[np.interp(tt, np.arange(375), r) for r in ch] for ch in a.transpose(1, 0, 2)], 0).transpose(1, 0, 2)
    return a.transpose(0, 2, 1).astype(np.float32)           # (N,T,4)

def sub(x, n, seed):
    return x if len(x) <= n else x[np.random.RandomState(seed).choice(len(x), n, replace=False)]

def tiand():
    W = load_windows()
    return dict(train=W['train']['x'], val=W['val']['x'], test=W['test']['x'])   # test only: val is used for epoch selection

if __name__ == '__main__':
    names = ['TIAND-CF', 'HighD', 'Lyft', 'NGSIM', 'Waymo', 'SPMD1', 'SPMD2']
    D = {}
    for n in names:
        if n == 'TIAND-CF': D[n] = tiand()
        else: D[n] = dict(train=ext(n, 'train'), val=ext(n, 'val'), test=ext(n, 'test'))
        # TIAND test = held-out test windows only (disjoint from the validation windows used for epoch selection)
        print(n, {k: v.shape for k, v in D[n].items()}, flush=True)
    models = ['IDM', 'NN', 'LSTM']; res = {m: {} for m in models}
    for src in names:
        xtr = sub(D[src]['train'], CAP_TRAIN, 0); xva = sub(D[src]['val'], 300, 1); t0 = time.time()
        p, sim, ab = calibrate('IDM', sub(xtr, 800, 2), 0)
        accs = {k: C.train_rollout(k, xtr, xva, 0) for k in ('NN', 'LSTM')}
        for tgt in names:
            xte = sub(D[tgt]['test'], CAP_TEST, 3)
            g, v = sim(p, xte); res['IDM'][(src, tgt)] = metrics(g, v, xte); res['IDM'][(src, tgt)]['pw'] = metrics(g, v, xte, True)[::2] if False else tuple(metrics(g, v, xte, True))
            for k in ('NN', 'LSTM'):
                g, v = rollout(accs[k], xte); res[k][(src, tgt)] = metrics(g, v, xte); res[k][(src, tgt)]['pw'] = tuple(metrics(g, v, xte, True))
        res['IDM_params'] = res.get('IDM_params', {}); res['IDM_params'][src] = [float(a) for a in p]
        print(f'trained on {src} done {time.time()-t0:.0f}s IDM params {np.round(p,2)}', flush=True)
        pickle.dump(res, open(R + 'cross_results_pw.pkl', 'wb'))
    print('ALL_DONE')
