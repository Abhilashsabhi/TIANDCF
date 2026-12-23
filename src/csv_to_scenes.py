"""Rebuild scenes_v2.pkl from the released per-scene CSVs + manifest.csv (for users who do not have the raw bags).

The benchmarks (benchmark*.py, diag_*.py) read scenes_v2.pkl. Values come from CSVs rounded to 4 decimals, so results match the
bag-derived pickle to rounding. Fields needing the raw extraction (stage1_lead.pkl) are not rebuilt: benchmark_noise.py,
sensing_analysis.py, lag.py, make_figs*.py need that stage, the other benchmark scripts do not.
Run:  python3 src/csv_to_scenes.py [--force]
"""
import os, sys, pickle, numpy as np, pandas as pd
import config
d = config.R + 'CF_DATA_v2/'; out = config.R + 'scenes_v2.pkl'
if os.path.exists(out) and '--force' not in sys.argv: sys.exit(f'{out} exists; pass --force to overwrite')
m = pd.read_csv(d + 'manifest.csv'); S = []
for r in m.itertuples():
    df = pd.read_csv(d + f'scene{r.scene_id}.csv'); g = lambda c: df[c].to_numpy(float)
    S.append(dict(t=r.bag_clock_start + g('Time'), spacing=g('Fused_Distance'), v_ego=g('Ego_Speed'), v_rel=g('Relative_Speed'), v_lead=g('Lead_Speed'),
                  a_ego=g('Ego_Accel'), radar_d=g('Radar_Range'), radar_va=g('Radar_Lead_Speed'), city=r.session, bag=r.bag, radar_sensor=int(r.radar_sensor),
                  track=int(r.majority_track_id), n_tracks=int(r.n_track_ids), cls=int(r.majority_coco_class), frac_implausible=0.0, id=int(r.scene_id)))
pickle.dump(S, open(out, 'wb')); print('wrote', len(S), 'scenes to', out)
