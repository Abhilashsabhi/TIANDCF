"""Stage 3: write the per-scene CSV files (CF_DATA_v2/scene<id>.csv) and a scene manifest from scenes_v2.pkl.

The CSVs do not record which bag a scene came from, so manifest.csv maps scene id -> session, bag, start time, fold.
Run:  python3 src/export_csv.py
"""
import os, pickle, numpy as np, pandas as pd
from scipy.signal import savgol_filter
import config

def fold_of_recordings(S, seed=42, k=5):
    """Recording-level 5-fold split used by every benchmark; must stay identical to benchmark_cv.folds()."""
    bags = {}
    for c in S: bags.setdefault((c['city'], c['bag']), []).append(c)
    rng = np.random.RandomState(seed); fold = {}
    for city in sorted(set(b[0] for b in bags)):
        ks = sorted(b for b in bags if b[0] == city); rng.shuffle(ks)
        for i, b in enumerate(ks): fold[b] = i % k
    return fold

if __name__ == '__main__':
    S = pickle.load(open(config.R + 'scenes_v2.pkl', 'rb')); out = config.R + 'CF_DATA_v2/'; os.makedirs(out, exist_ok=True)
    fold = fold_of_recordings(S); rows = []
    for c in S:
        df = pd.DataFrame({'Time': c['t'] - c['t'][0], 'Ego_Speed': c['v_ego'], 'Lead_Speed': c['v_lead'], 'Fused_Distance': c['spacing'],
                           'Relative_Speed': c['v_rel'], 'Ego_Accel': c['a_ego'],
                           'Lead_Accel': savgol_filter(c['v_lead'], 11, 2, deriv=1, delta=0.1),
                           'Radar_Range': c['radar_d'], 'Radar_Lead_Speed': c['radar_va'], 'Radar_Sensor': c['radar_sensor']}).round(4)
        df['Time'] = np.round(c['t'] - c['t'][0], 1)
        df.to_csv(out + f"scene{c['id']}.csv", index=False)       # NaN (no radar match) is written as an empty field
        rows.append(dict(scene_id=c['id'], session=c['city'], bag=c['bag'], bag_clock_start=float(c['t'][0]), duration_s=round(len(c['t']) * 0.1, 1),
                         n_samples=len(c['t']), radar_sensor=c['radar_sensor'], majority_track_id=c['track'], n_track_ids=c['n_tracks'],
                         majority_coco_class=c['cls'], fold=fold[(c['city'], c['bag'])]))
    pd.DataFrame(rows).to_csv(out + 'manifest.csv', index=False)
    print('wrote', len(S), 'scene CSVs and manifest.csv to', out)
