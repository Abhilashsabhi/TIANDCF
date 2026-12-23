"""Unified closed-loop car-following benchmark on TIAND-CF v2.

Data layout is (N, T, 4) with channels [gap, v_ego, v_rel, v_lead]; every model sees the same
H-step history, is rolled out in closed loop for the remaining T-H steps, and is scored on the
full horizon (no early termination). gap = LiDAR range - VEH_LEN (net bumper gap approx.).
"""
import config
import numpy as np, pickle, json, sys, time
from scipy.optimize import differential_evolution
R = config.R
import os
DT = 0.1; T = 150; H = int(os.environ.get('CF_H', 10)); E0 = int(os.environ.get('CF_E0', H)); VEH_LEN = 1.5; A_MIN, A_MAX = -8.0, 4.0


# ---------------------------------------------------------------- data
def load_windows(seed=42):
    S = pickle.load(open(R + 'scenes_v2.pkl', 'rb'))
    bags = {}
    for c in S:
        bags.setdefault((c['city'], c['bag']), []).append(c)
    rng = np.random.RandomState(seed)
    split_of = {}
    for city in sorted(set(k[0] for k in bags)):
        ks = sorted(k for k in bags if k[0] == city); rng.shuffle(ks)
        n = len(ks); a, b = int(round(.7 * n)), int(round(.85 * n))
        for i, k in enumerate(ks):
            split_of[k] = 'train' if i < a else 'val' if i < b else 'test'
    out = {s: dict(x=[], bag=[], sc=[]) for s in ('train', 'val', 'test')}
    for (city, bag), cs in bags.items():
        sp = split_of[(city, bag)]
        for c in cs:
            x = np.stack([c['spacing'] - VEH_LEN, c['v_ego'], c['v_rel'], c['v_lead']], 1)
            L = len(x)
            starts = range(0, L - T + 1, 5) if sp == 'train' else range(0, L - T + 1, T)   # test/val non-overlapping
            for s0 in starts:
                out[sp]['x'].append(x[s0:s0 + T]); out[sp]['bag'].append(f'{city}/{bag}'); out[sp]['sc'].append(c['id'])
    for sp in out:
        out[sp]['x'] = np.array(out[sp]['x'], np.float32); out[sp]['bag'] = np.array(out[sp]['bag']); out[sp]['sc'] = np.array(out[sp]['sc'])
    return out


# ---------------------------------------------------------------- closed-loop simulator (batched)
def rollout(accel_fn, x, speed_fn=None):
    """x: (N,T,4). accel_fn(hist (N,H,3)->a (N,)) or speed_fn. Returns gap, v (N,T) with true values for t<H."""
    N = len(x)
    gap = x[:, :, 0].astype(np.float64).copy(); v = x[:, :, 1].astype(np.float64).copy(); vl = x[:, :, 3].astype(np.float64)
    for t in range(E0, T):
        hist = np.stack([gap[:, t - H:t], v[:, t - H:t], vl[:, t - H:t] - v[:, t - H:t]], 2)
        if speed_fn is not None:
            vn = np.maximum(0.0, speed_fn(hist, vl[:, t - 1]))
        else:
            a = np.clip(accel_fn(hist, vl[:, t - 1]), A_MIN, A_MAX)
            vn = np.maximum(0.0, v[:, t - 1] + a * DT)
        v[:, t] = vn
        gap[:, t] = gap[:, t - 1] + 0.5 * DT * ((vl[:, t] - vn) + (vl[:, t - 1] - v[:, t - 1]))
    return gap, v


def metrics(gap, v, x, per_window=False):
    g0, v0 = x[:, E0:, 0], x[:, E0:, 1]
    gs = np.maximum(gap[:, E0:], 0.0)                       # error uses clamped gap after contact
    coll = (gap[:, E0:] < 0).any(1)
    e_gap = np.sqrt(((gs - g0) ** 2).mean(1)); e_v = np.sqrt(((v[:, E0:] - v0) ** 2).mean(1))
    if per_window: return e_gap, e_v, coll
    return dict(rmse_gap=float(np.sqrt((e_gap ** 2).mean())), rmse_speed=float(np.sqrt((e_v ** 2).mean())), collision_rate=float(coll.mean()))


# ---------------------------------------------------------------- classical models
def idm(p, h, vl):
    v0, Tg, am, b, s0 = p; s, v = h[:, -1, 0], h[:, -1, 1]; dv = v - vl
    sstar = s0 + np.maximum(0, v * Tg + v * dv / (2 * np.sqrt(am * b)))
    return am * (1 - (v / v0) ** 4 - (sstar / np.maximum(s, 0.1)) ** 2)

def idmm(p, h, vl):  # IDM with a multiplicative time-gap adaptation term (kept simple, 6 params)
    v0, Tg, am, b, s0, beta = p; s, v = h[:, -1, 0], h[:, -1, 1]; dv = v - vl
    sstar = s0 + np.maximum(0, v * Tg * beta + v * dv / (2 * np.sqrt(am * b)))
    return am * (1 - (v / v0) ** 4 - (sstar / np.maximum(s, 0.1)) ** 2)

def ovm(p, h, vl):
    al, V1, V2, C1, C2 = p; s, v = h[:, -1, 0], h[:, -1, 1]
    return al * (V1 + V2 * np.tanh(C1 * s - C2) - v)

def ghr(p, h, vl):
    C, m, l = p; s, v = np.maximum(h[:, -1, 0], 0.1), np.maximum(h[:, -1, 1], 0.1)
    return C * v ** m * (vl - v) / s ** l

def gipps_speed(p, h, vl):
    V, a, b, bh, tau, s0 = p; s, v = h[:, -1, 0], h[:, -1, 1]
    vfree = v + 2.5 * a * tau * (1 - v / V) * np.sqrt(0.025 + np.clip(v / V, 0, 5))
    disc = (b * tau) ** 2 + b * (2 * (s - s0) - v * tau - vl ** 2 / bh)
    vsafe = np.where(disc >= 0, -b * tau + np.sqrt(np.maximum(disc, 0)), 0.0)
    vg = np.minimum(np.minimum(vfree, vsafe), V)
    return v + (vg - v) * min(DT / tau, 1.0)     # Gipps speed is the value after tau; apply the implied acceleration over one step

CLASSICAL = {
    'IDM':   (idm,  [(5, 45), (0.2, 4), (0.2, 5), (0.2, 6), (0.5, 10)], False),
    'IDMM':  (idmm, [(5, 45), (0.2, 4), (0.2, 5), (0.2, 6), (0.5, 10), (0.5, 3)], False),
    'OVM':   (ovm,  [(0.01, 3), (0, 20), (0, 30), (0.01, 1), (0, 6)], False),
    'GHR':   (ghr,  [(1e-3, 10), (-1, 3), (-1, 3)], False),
    'Gipps': (gipps_speed, [(5, 45), (0.2, 4), (0.5, 8), (0.5, 8), (0.1, 2.5), (0.5, 10)], True),
}

def calibrate(name, xtr, penalty, seed=0, maxit=60):
    fn, bounds, is_speed = CLASSICAL[name]
    def sim(p, x):
        if is_speed: return rollout(None, x, speed_fn=lambda h, vl: fn(p, h, vl))
        return rollout(lambda h, vl: fn(p, h, vl), x)
    def obj(p):
        g, v = sim(p, xtr)
        eg, ev, c = metrics(g, v, xtr, True)
        return float(np.mean(eg ** 2 + ev ** 2) + penalty * c.mean() * 100)
    r = differential_evolution(obj, bounds, maxiter=maxit, popsize=12, seed=seed, tol=1e-6, polish=False, workers=1)
    p = r.x
    at_bound = [i for i, (lo, hi) in enumerate(bounds) if min(p[i] - lo, hi - p[i]) < 0.01 * (hi - lo)]
    return p, sim, at_bound


# ---------------------------------------------------------------- neural models
def make_nn(kind, hid=64):
    import torch, torch.nn as nn
    mu_t = torch.tensor([20.0, 14.0, 0.0]); sd_t = torch.tensor([20.0, 6.0, 4.0])
    class M(nn.Module):
        def __init__(s):
            super().__init__()
            if kind in ('NN', 'PINN'):
                s.f = nn.Sequential(nn.Linear(H * 3, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))
            elif kind == 'LSTM':
                s.r = nn.LSTM(3, hid, batch_first=True, num_layers=2); s.o = nn.Linear(hid, 1)
            elif kind == 'TF':   # causal transformer encoder over the history (no access to future lead speed)
                d = 32; s.inp = nn.Linear(3, d); s.pos = nn.Parameter(torch.zeros(1, H, d))
                s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 64, 0.0, batch_first=True), 2); s.o = nn.Linear(d, 1)
                s.register_buffer('mask', torch.triu(torch.ones(H, H, dtype=torch.bool), 1))
            if kind == 'PINN':   # a = w*IDM(theta) + (1-w)*NN, theta learned (physics-informed hybrid)
                s.th = nn.Parameter(torch.log(torch.tensor([30.0, 1.5, 1.0, 2.0, 2.0]))); s.w = nn.Parameter(torch.tensor(0.0))
                s.register_buffer('mu', mu_t); s.register_buffer('sd', sd_t)
        def forward(s, h):
            if kind in ('NN', 'PINN'): y = s.f(h.flatten(1)).squeeze(-1)
            elif kind == 'LSTM': y = s.o(s.r(h)[0][:, -1]).squeeze(-1)
            else: y = s.o(s.enc(s.inp(h) + s.pos, mask=s.mask)[:, -1]).squeeze(-1)
            if kind == 'PINN':
                raw = h[:, -1] * s.sd + s.mu; sg, v, vr = raw[:, 0], raw[:, 1], raw[:, 2]
                v0, Tg, am, b, s0 = torch.exp(s.th); dv = -vr
                ss = s0 + torch.clamp(v * Tg + v * dv / (2 * torch.sqrt(am * b)), min=0)
                a_idm = am * (1 - (v / v0) ** 4 - (ss / torch.clamp(sg, min=0.1)) ** 2)
                w = torch.sigmoid(s.w); return w * torch.clamp(a_idm, -8, 4) + (1 - w) * y
            return y
    return M()

MU = np.array([20.0, 14.0, 0.0], np.float32); SD = np.array([20.0, 6.0, 4.0], np.float32)

def train_nn(kind, tr, va, seed, epochs=25, dev=os.environ.get('CF_DEV','cuda')):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    def pairs(x):   # (history, next accel) at every position; accel target = (v[t+1]-v[t])/dt
        hs, ys = [], []
        for t in range(H, T - 1):
            h = np.stack([x[:, t - H:t, 0], x[:, t - H:t, 1], x[:, t - H:t, 3] - x[:, t - H:t, 1]], 2)
            hs.append(h); ys.append((x[:, t, 1] - x[:, t - 1, 1]) / DT)
        return np.concatenate(hs), np.concatenate(ys)
    Xt, Yt = pairs(tr); Xv, Yv = pairs(va)
    Xt = torch.tensor((Xt - MU) / SD, dtype=torch.float32); Yt = torch.tensor(np.clip(Yt, A_MIN, A_MAX), dtype=torch.float32)
    Xv = torch.tensor((Xv - MU) / SD, dtype=torch.float32).to(dev); Yv = torch.tensor(np.clip(Yv, A_MIN, A_MAX), dtype=torch.float32).to(dev)
    m = make_nn(kind).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    best, state = 1e9, None
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 1024):
            idx = perm[i:i + 1024]; xb, yb = Xt[idx].to(dev), Yt[idx].to(dev)
            loss = ((m(xb) - yb) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl_ = float(((m(Xv) - Yv) ** 2).mean())
        if vl_ < best: best, state = vl_, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state); m.eval()
    def accel(h, vl):
        import torch
        with torch.no_grad():
            return m(torch.tensor((h - MU) / SD, dtype=torch.float32).to(dev)).cpu().numpy().astype(np.float64)
    return accel


# ---------------------------------------------------------------- bootstrap
def boot(vals_fn, bags, n=1000, seed=0):
    ub = np.unique(bags); rng = np.random.RandomState(seed); idx = {b: np.where(bags == b)[0] for b in ub}; out = []
    for _ in range(n):
        s = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]); out.append(vals_fn(s))
    return np.percentile(np.array(out), [2.5, 97.5], axis=0)


def evaluate(name, g, v, x, bags):
    eg, ev, c = metrics(g, v, x, True)
    f = lambda s: [np.sqrt((eg[s] ** 2).mean()), np.sqrt((ev[s] ** 2).mean()), c[s].mean()]
    allw = np.arange(len(x)); pt = f(allw); ci = boot(f, bags)
    return dict(model=name, rmse_gap=float(pt[0]), rmse_speed=float(pt[1]), collision_rate=float(pt[2]),
                ci_gap=[float(ci[0, 0]), float(ci[1, 0])], ci_speed=[float(ci[0, 1]), float(ci[1, 1])], ci_coll=[float(ci[0, 2]), float(ci[1, 2])])


if __name__ == '__main__':
    W = load_windows()
    for s in W: print(s, W[s]['x'].shape, 'bags', len(np.unique(W[s]['bag'])), 'scenes', len(np.unique(W[s]['sc'])))
    te = W['test']; res = []
    rng = np.random.RandomState(0)
    cal = W['train']['x'][rng.choice(len(W['train']['x']), min(800, len(W['train']['x'])), replace=False)]
    # trivial reference: constant-speed (zero accel)
    g, v = rollout(lambda h, vl: np.zeros(len(h)), te['x']); res.append(evaluate('ConstSpeed', g, v, te['x'], te['bag']))
    for name in CLASSICAL:
        for pen in (0, 1):
            t0 = time.time(); p, sim, ab = calibrate(name, cal, pen)
            g, v = sim(p, te['x']); r = evaluate(f'{name}{"+pen" if pen else ""}', g, v, te['x'], te['bag'])
            r['params'] = [float(a) for a in p]; r['at_bound'] = ab; res.append(r)
            print(r['model'], 'gap %.2f speed %.2f coll %.3f' % (r['rmse_gap'], r['rmse_speed'], r['collision_rate']), 'params', np.round(p, 3), 'at_bound', ab, '%.0fs' % (time.time() - t0), flush=True)
    for kind in ('NN', 'LSTM'):
        rs = []
        for seed in range(3):
            acc = train_nn(kind, W['train']['x'], W['val']['x'], seed)
            g, v = rollout(acc, te['x']); rs.append(evaluate(f'{kind}_s{seed}', g, v, te['x'], te['bag']))
        r = dict(rs[0]); r['model'] = kind
        for k in ('rmse_gap', 'rmse_speed', 'collision_rate'): r[k] = float(np.mean([q[k] for q in rs])); r[k + '_std'] = float(np.std([q[k] for q in rs]))
        res.append(r); print(kind, 'gap %.2f±%.2f speed %.2f±%.2f coll %.3f' % (r['rmse_gap'], r['rmse_gap_std'], r['rmse_speed'], r['rmse_speed_std'], r['collision_rate']), flush=True)
    json.dump(res, open(R + 'benchmark_results.json', 'w'), indent=1)
