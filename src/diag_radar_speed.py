"""R5: does using the radar Doppler lead speed instead of the range-derived lead speed change the IDM benchmark?"""
import sys, time, pickle, numpy as np
import benchmark as B
from benchmark import *
import benchmark_cv as C
bags, fold_of = C.folds(); keys = sorted(bags)
def wins(ks, stride):
    A, Rr, bg = [], [], []
    for kk in ks:
        for c in bags[kk]:
            if c['radar_sensor'] != 24: continue
            va = np.asarray(c['radar_va'], float); x = np.stack([c['spacing'] - 1.5, c['v_ego'], c['v_rel'], c['v_lead']], 1)
            for s0 in range(0, len(x) - T + 1, stride):
                w = va[s0:s0 + T]; ok = np.isfinite(w)
                if ok.mean() < 0.9: continue
                w = np.interp(np.arange(T), np.where(ok)[0], w[ok]); xr = x[s0:s0 + T].copy(); xr[:, 3] = w
                A.append(x[s0:s0 + T]); Rr.append(xr); bg.append(f'{kk[0]}/{kk[1]}')
    return np.array(A, np.float32), np.array(Rr, np.float32), np.array(bg)
res = {'sg': dict(eg=[], ev=[]), 'radar': dict(eg=[], ev=[]), 'const_sg': dict(eg=[], ev=[]), 'const_radar': dict(eg=[], ev=[])}; n = 0
for f in range(5):
    test_k = [k for k in keys if fold_of[k] == f]; trv = [k for k in keys if fold_of[k] != f]
    r2 = np.random.RandomState(f); r2.shuffle(trv); nv = max(1, len(trv) // 9); tr_k = trv[nv:]
    xs, xr, _ = wins(test_k, T); ts, tr, _ = wins(tr_k, 5); n += len(xs)
    sel = np.random.RandomState(0).choice(len(ts), min(800, len(ts)), replace=False)
    for tag, tr_x, te_x in (('sg', ts[sel], xs), ('radar', tr[sel], xr)):
        p, sim, ab = calibrate('IDM', tr_x, 0, maxit=80); g, v = sim(p, te_x); eg, ev, c = metrics(g, v, te_x, True)
        res[tag]['eg'] += list(eg); res[tag]['ev'] += list(ev)
        g, v = rollout(lambda h, vl: np.zeros(len(h)), te_x); eg, ev, c = metrics(g, v, te_x, True); res['const_' + tag]['eg'] += list(eg); res['const_' + tag]['ev'] += list(ev)
    print('fold', f, 'done', flush=True)
for k, d in res.items(): print(k, 'gap RMSE %.2f speed RMSE %.2f' % (np.sqrt(np.mean(np.square(d['eg']))), np.sqrt(np.mean(np.square(d['ev'])))), 'n', len(d['eg']))
pickle.dump(res, open(R + 'diag_radar_speed.pkl', 'wb')); print('ALL_DONE')
