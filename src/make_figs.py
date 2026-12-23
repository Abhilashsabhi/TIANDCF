import sys, pickle, json, numpy as np, matplotlib; matplotlib.use('Agg')
import config
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
R = config.R; O = config.FIG
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.linewidth': 1.1, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
S = pickle.load(open(R + 'scenes_v2.pkl', 'rb')); A = lambda k: np.concatenate([c[k] for c in S])
# 1 duration
d = np.array([len(c['t']) * .1 for c in S]); fig, ax = plt.subplots(figsize=(3.4, 2.3)); ax.hist(d, bins=np.arange(15, 75, 2.5), color='royalblue', edgecolor='black', linewidth=0.6)
ax.set_xlabel('Scene duration (s)'); ax.set_ylabel('Scenes'); plt.savefig(O + 'fig1_duration_dist.png'); plt.close()
# 2/3 operating domain
sp, ve, vr = A('spacing'), A('v_ego'), A('v_rel')
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
h = axs[0].hexbin(ve, sp, gridsize=45, extent=(5, 28, 0, 80), bins='log', cmap='inferno', mincnt=1); axs[0].set_xlabel('Ego speed (m/s)'); axs[0].set_ylabel('LiDAR range (m)'); axs[0].set_title('(a)', loc='left')
h2 = axs[1].hexbin(vr, sp, gridsize=45, extent=(-12, 6, 0, 80), bins='log', cmap='inferno', mincnt=1); axs[1].set_xlabel('Relative speed (m/s)'); axs[1].set_title('(b)', loc='left')
fig.colorbar(h2, ax=axs, label='log$_{10}$ frames', fraction=0.03); plt.savefig(O + 'fig2_operating_domain.png'); plt.close()
# 4 sample trajectory: longest scene with radar 24
c = max([x for x in S if x['radar_sensor'] == 24], key=lambda x: len(x['t'])); t = c['t'] - c['t'][0]
fig, axs = plt.subplots(3, 1, figsize=(3.5, 5.0), sharex=True)
axs[0].plot(t, c['v_ego'], label='ego', color='#3b6ea5'); axs[0].plot(t, c['v_lead'], label='lead (LiDAR+ego)', color='#c0392b'); axs[0].plot(t, c['radar_va'], '.', ms=1.5, color='#7f8c8d', label='lead (radar)')
axs[0].set_ylabel('Speed (m/s)'); axs[0].legend(frameon=False, fontsize=7, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.28))
axs[1].plot(t, c['spacing'], color='#3b6ea5', label='LiDAR'); axs[1].plot(t, c['radar_d'] - np.nanmedian(c['radar_d'] - c['spacing']), '.', ms=1.5, color='#7f8c8d', label='radar (offset removed)'); axs[1].set_ylabel('Range (m)'); axs[1].legend(frameon=False, fontsize=7)
axs[2].plot(t, c['a_ego'], color='#3b6ea5'); axs[2].set_ylabel('Ego accel. (m/s$^2$)'); axs[2].set_xlabel('Time (s)'); plt.savefig(O + 'fig4_sample_trajectory.png'); plt.close()
print('sample scene', c['bag'], len(c['t']) * .1)
# 5 radar validation
st = pickle.load(open(R + 'stage1_lead.pkl', 'rb')); D, E = [], []
for s in st:
    if s['radar_sensor'] != 24: continue
    m = np.isfinite(s['d_rob']) & np.isfinite(s['radar_d']); D += list(s['d_rob'][m]); E += list((s['radar_d'] - s['d_rob'])[m])
D, E = np.array(D), np.array(E); edges = [0, 10, 20, 30, 50, 80]; fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
axs[0].boxplot([E[(D >= a) & (D < b)] for a, b in zip(edges[:-1], edges[1:])], labels=[f'{a}-{b}' for a, b in zip(edges[:-1], edges[1:])], showfliers=False, whis=(5, 95)); axs[0].set_xlabel('LiDAR range (m)'); axs[0].set_ylabel('Radar - LiDAR (m)'); axs[0].set_title('(a)', loc='left')
vl_, ra_ = [], []
for c in S:
    if c['radar_sensor'] != 24: continue
    m = np.isfinite(c['radar_va']); vl_ += list(c['v_lead'][m]); ra_ += list(c['radar_va'][m])
axs[1].hexbin(ra_, vl_, gridsize=40, extent=(0, 30, 0, 30), bins='log', cmap='inferno', mincnt=1); axs[1].plot([0, 30], [0, 30], 'k--', lw=.8); axs[1].set_xlabel('Radar lead speed (m/s)'); axs[1].set_ylabel('LiDAR-derived lead speed (m/s)'); axs[1].set_title('(b)', loc='left')
plt.savefig(O + 'fig5_radar_validation.png'); plt.close()
# 6 benchmark bars
o = pickle.load(open(R + 'cv_results.pkl', 'rb')); rng = np.random.RandomState(0); names = ['IDM', 'IDMM', 'GHR', 'OVM', 'Gipps', 'NN_1step', 'LSTM_1step', 'NN_rollout', 'LSTM_rollout']
lab = ['IDM', 'IDMM', 'GHR', 'OVM', 'Gipps', 'NN\n(1-step)', 'LSTM\n(1-step)', 'NN\n(rollout)', 'LSTM\n(rollout)']; pts, los, his = [], [], []
for k in names:
    eg, bg = np.array(o[k]['eg']), np.array(o[k]['bag']); ub = np.unique(bg); idx = {b: np.where(bg == b)[0] for b in ub}
    B = [np.sqrt((eg[np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])] ** 2).mean()) for _ in range(300)]; p = np.sqrt((eg ** 2).mean()); pts.append(p); los.append(p - np.percentile(B, 2.5)); his.append(np.percentile(B, 97.5) - p)
fig, ax = plt.subplots(figsize=(3.5, 2.6)); ax.bar(range(len(names)), pts, yerr=[los, his], color=['#7f8c8d'] * 5 + ['#e6a23c'] * 2 + ['#3b6ea5'] * 2, capsize=2); ax.set_xticks(range(len(names))); ax.set_xticklabels(lab, fontsize=6.5); ax.set_ylabel('Gap RMSE (m)'); ax.set_yscale('log'); plt.savefig(O + 'fig6_benchmark.png'); plt.close()
# 7 cross-dataset heatmaps (style of regen_heatmap.py: YlOrRd, bold diagonal, Trained on / Tested on)
r = pickle.load(open(R + 'cross_results_pw.pkl', 'rb')); N = ['TIAND-CF', 'HighD', 'Lyft', 'NGSIM', 'Waymo', 'SPMD1', 'SPMD2']
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
for ax, m in zip(axs, ('IDM', 'NN', 'LSTM')):
    g = np.array([[r[m][(a, b)]['rmse_gap'] for b in N] for a in N]); im = ax.imshow(np.log10(g), cmap='YlOrRd', vmin=0.4, vmax=1.9)
    for a in range(7):
        for b in range(7): ax.text(b, a, f'{g[a, b]:.0f}' if g[a, b] >= 10 else f'{g[a, b]:.1f}', ha='center', va='center', fontsize=5.5, color='white' if np.log10(g[a, b]) > 1.2 else 'black', fontweight='bold' if a == b else 'normal')
    ax.set_xticks(range(7)); ax.set_xticklabels(N, rotation=45, ha='right', fontsize=6.5); ax.set_title(m, fontsize=9)
axs[0].set_yticks(range(7)); axs[0].set_yticklabels(N, fontsize=6.5); axs[0].set_ylabel('Trained on'); fig.supxlabel('Tested on', fontsize=8, y=-0.08)
plt.savefig(O + 'fig7_crossdataset_heatmap.png'); plt.close()
# 8 KDE + range table
EXT = config.EXT; rows = {}; feats = {}
for n in ['HighD', 'Lyft', 'NGSIM', 'Waymo', 'SPMD1', 'SPMD2']:
    a = np.concatenate([np.load(f'{EXT}{n}_{s}.npy', allow_pickle=True) for s in ('train', 'val', 'test')]).astype(np.float32); a = a[:, :, ::(2.5 if False else 1)]
    if n == 'HighD': a = a[:, :, ::int(2.5)] if False else a[:, :, :]
    feats[n] = (a[:, 0].ravel(), a[:, 1].ravel(), a[:, 2].ravel())
feats['TIAND-CF'] = (sp, ve, vr)
tab = {}
for n, (g, v, rr) in feats.items(): tab[n] = [float(x) for x in np.percentile(g, [5, 50]) ] + [float(np.percentile(g, 75) - np.percentile(g, 25)), float(np.percentile(g, 95))]
json.dump(tab, open(R + 'range_table.json', 'w'), indent=1)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2)); cols = plt.cm.tab10(np.arange(7))
rs = np.random.RandomState(0)
for (n, (g, v, rr)), cl in zip(feats.items(), cols):
    for ax, x, lim in zip(axs, (v, g, rr), ((0, 40), (0, 120), (-8, 8))):
        x = x[rs.choice(len(x), min(len(x), 40000), replace=False)]; xs = np.linspace(*lim, 200); ax.plot(xs, gaussian_kde(x)(xs), color='#e84393' if n == 'TIAND-CF' else cl, lw=2.2 if n == 'TIAND-CF' else 1, label=n)
for ax, t in zip(axs, ('Ego speed (m/s)', 'Range (m)', 'Relative speed (m/s)')): ax.set_xlabel(t); ax.set_yticks([])
axs[0].legend(frameon=False, fontsize=5.5); plt.savefig(O + 'fig8_kde.png'); plt.close()
print(json.dumps({k: [round(x, 1) for x in v] for k, v in tab.items()}))
