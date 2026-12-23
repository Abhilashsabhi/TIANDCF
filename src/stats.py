import sys, json, pickle, glob, numpy as np
import config
R = config.R
S = pickle.load(open(R + 'scenes_v2.pkl', 'rb'))
out = {}
dur = np.array([len(c['t']) * .1 for c in S]); out['scenes'] = len(S); out['minutes'] = float(dur.sum() / 60)
out['dur_med'] = float(np.median(dur)); out['dur_p5_p95'] = [float(x) for x in np.percentile(dur, [5, 95])]
out['by_city'] = {c: [sum(x['city'] == c for x in S), float(sum(len(x['t']) for x in S if x['city'] == c) * .1 / 60)] for c in sorted(set(x['city'] for x in S))}
A = lambda k: np.concatenate([c[k] for c in S])
sp, ve, vr, vl = A('spacing'), A('v_ego'), A('v_rel'), A('v_lead'); gap = sp - 1.5
thw = sp / np.maximum(ve, 0.1); ttc = np.where(vr < -0.1, sp / np.maximum(-vr, 0.1), np.inf)
q = lambda a: [float(x) for x in np.percentile(a, [5, 25, 50, 75, 95])]
out['speed_ego'] = q(ve); out['range'] = q(sp); out['thw'] = q(thw); out['v_rel'] = q(vr)
out['ttc_lt_4s_frac'] = float((ttc < 4).mean()); out['thw_lt_1s_frac'] = float((thw < 1).mean())
out['min_ttc_per_scene_p50'] = float(np.median([np.min(np.where(c['v_rel'] < -0.1, c['spacing'] / np.maximum(-c['v_rel'], .1), np.inf)) for c in S]))
out['n_tracks_per_scene_mean'] = float(np.mean([c['n_tracks'] for c in S]))
out['lead_class'] = {n: int(sum(c['cls'] == k for c in S)) for n, k in (('car', 2), ('bus', 5), ('truck', 7))}
out['radar24_scenes'] = int(sum(c['radar_sensor'] == 24 for c in S)); out['radar3_scenes'] = int(sum(c['radar_sensor'] == 3 for c in S))
# surrounding traffic composition from all raw detections
cnt = {}; nf = 0; ndet = 0; roi_frames = 0
for f in sorted(glob.glob(R + 'raw_extract/*/*.npz'))[::4]:      # every 4th bag
    z = np.load(f); d = z['dets']; names = z['class_names']; nf += len(z['frames']); ndet += len(d)
    for k, n in zip(*np.unique(d[:, 2].astype(int), return_counts=True)): cnt[str(names[k])] = cnt.get(str(names[k]), 0) + int(n)
out['traffic'] = dict(frames=nf, dets_per_frame=ndet / nf, class_share={k: v / ndet for k, v in sorted(cnt.items(), key=lambda t: -t[1])})
# IDM at the ablation horizon (scored from step 40)
import os; os.environ['CF_H'] = '10'; os.environ['CF_E0'] = '40'
import benchmark as B, benchmark_cv as C
bags, fold_of = C.folds(); keys = sorted(bags); EG, EV, CO, BG = [], [], [], []
for f in range(5):
    tk = [k for k in keys if fold_of[k] == f]; tr = [k for k in keys if fold_of[k] != f]
    xte, bte = C.windows(bags, tk, B.T); xtr, _ = C.windows(bags, tr, 5)
    cal = xtr[np.random.RandomState(0).choice(len(xtr), 800, replace=False)]
    p, sim, ab = B.calibrate('IDM', cal, 0); g, v = sim(p, xte); eg, ev, c = B.metrics(g, v, xte, True)
    EG += list(eg); EV += list(ev); CO += list(c); BG += list(bte)
EG, EV, CO, BG = map(np.array, (EG, EV, CO, BG)); ub = np.unique(BG); idx = {b: np.where(BG == b)[0] for b in ub}; rng = np.random.RandomState(0)
f_ = lambda s: (np.sqrt((EG[s] ** 2).mean()), np.sqrt((EV[s] ** 2).mean()), CO[s].mean())
Bs = np.array([f_(np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])) for _ in range(400)]); ci = np.percentile(Bs, [2.5, 97.5], 0)
out['idm_from40'] = dict(n=len(EG), gap=float(f_(np.arange(len(EG)))[0]), gap_ci=[float(ci[0, 0]), float(ci[1, 0])], speed=float(f_(np.arange(len(EG)))[1]), coll=float(f_(np.arange(len(EG)))[2]))
json.dump(out, open(R + 'dataset_stats.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
