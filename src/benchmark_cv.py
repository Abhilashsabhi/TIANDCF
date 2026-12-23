"""5-fold bag-level CV; classical (GA-free DE calibration), single-step NN/LSTM and rollout-trained NN/LSTM."""
import sys, os, json, time, pickle, numpy as np, torch
import benchmark as B
from benchmark import *
dev = os.environ.get('CF_DEV', 'cuda')

def folds(seed=42, k=5):
    S = pickle.load(open(R + 'scenes_v2.pkl', 'rb'))
    bags = {}
    for c in S: bags.setdefault((c['city'], c['bag']), []).append(c)
    rng = np.random.RandomState(seed); fold_of = {}
    for city in sorted(set(b[0] for b in bags)):
        ks = sorted(b for b in bags if b[0] == city); rng.shuffle(ks)
        for i, b in enumerate(ks): fold_of[b] = i % k
    return bags, fold_of

def windows(bags, keys, stride):
    xs, bg = [], []
    for kk in keys:
        for c in bags[kk]:
            x = np.stack([c['spacing'] - VEH_LEN, c['v_ego'], c['v_rel'], c['v_lead']], 1)
            for s0 in range(0, len(x) - T + 1, stride): xs.append(x[s0:s0 + T]); bg.append(f'{kk[0]}/{kk[1]}')
    return np.array(xs, np.float32), np.array(bg)

def train_rollout(kind, tr, va, seed, epochs=40, K=30):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    m = make_nn(kind).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    Xt = torch.tensor(tr, device=dev); mu = torch.tensor(MU, device=dev); sd = torch.tensor(SD, device=dev)
    def accel_t(h): return torch.clamp(m((h - mu) / sd), A_MIN, A_MAX)
    best, state = 1e9, None
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 256):
            x = Xt[perm[i:i + 256]]; t0 = rng.randint(H, T - K)
            gap = x[:, t0 - H:t0, 0].clone(); v = x[:, t0 - H:t0, 1].clone(); vl = x[:, t0 - H:t0 + K, 3]
            loss = 0
            for j in range(K):
                h = torch.stack([gap[:, -H:], v[:, -H:], vl[:, j:j + H] * 0 + vl[:, H - 1 + j:H + j][:, :1].expand(-1, H) - v[:, -H:]], 2) if False else \
                    torch.stack([gap[:, -H:], v[:, -H:], vl[:, j:j + H] - v[:, -H:]], 2)
                a = accel_t(h); vn = torch.clamp(v[:, -1] + a * DT, min=0)
                gn = gap[:, -1] + 0.5 * DT * ((vl[:, H + j] - vn) + (vl[:, H - 1 + j] - v[:, -1]))
                gap = torch.cat([gap, gn[:, None]], 1); v = torch.cat([v, vn[:, None]], 1)
                tg = x[:, t0 + j, 0]; tv = x[:, t0 + j, 1]
                loss = loss + ((torch.clamp(gn, min=-5) - tg) / 20) ** 2 .mean() if False else loss + (((torch.clamp(gn, min=-5) - tg) / 20) ** 2).mean() + (((vn - tv) / 6) ** 2).mean()
            loss = loss / K; opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        def acc(h, vl_):
            with torch.no_grad(): return accel_t(torch.tensor(h, dtype=torch.float32, device=dev)).cpu().numpy().astype(np.float64)
        g, v_ = rollout(acc, va); r = metrics(g, v_, va); sc = r['rmse_gap'] / 20 + r['rmse_speed'] / 6 + r['collision_rate']
        if sc < best: best, state = sc, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(state); m.eval()
    def acc(h, vl_):
        with torch.no_grad(): return accel_t(torch.tensor(h, dtype=torch.float32, device=dev)).cpu().numpy().astype(np.float64)
    return acc

if __name__ == '__main__':
    bags, fold_of = folds(); out = {}; keys = sorted(bags)
    for f in range(5):
        t0 = time.time()
        test_k = [k for k in keys if fold_of[k] == f]; trv = [k for k in keys if fold_of[k] != f]
        rng = np.random.RandomState(f); rng.shuffle(trv); nv = max(1, len(trv) // 9); val_k, tr_k = trv[:nv], trv[nv:]
        xte, bte = windows(bags, test_k, T); xva, _ = windows(bags, val_k, T); xtr, _ = windows(bags, tr_k, 5)
        print(f'fold {f}: train {len(xtr)} val {len(xva)} test {len(xte)}', flush=True)
        cal = xtr[np.random.RandomState(0).choice(len(xtr), min(800, len(xtr)), replace=False)]
        def add(name, g, v):
            eg, ev, c = metrics(g, v, xte, True); d = out.setdefault(name, dict(eg=[], ev=[], c=[], bag=[]))
            d['eg'] += list(eg); d['ev'] += list(ev); d['c'] += list(c); d['bag'] += list(bte)
        g, v = rollout(lambda h, vl: np.zeros(len(h)), xte); add('ConstSpeed', g, v)
        for name in B.CLASSICAL:
            p, sim, ab = calibrate(name, cal, 0); g, v = sim(p, xte); add(name, g, v)
            out.setdefault('_params', {}).setdefault(name, []).append([float(a) for a in p])
        for kind in ('NN', 'LSTM'):
            for seed in range(2):
                add(f'{kind}_1step', *rollout(train_nn(kind, xtr, xva, seed), xte))
                add(f'{kind}_rollout', *rollout(train_rollout(kind, xtr, xva, seed), xte))
        print(f'fold {f} done {time.time()-t0:.0f}s', flush=True)
        pickle.dump(out, open(R + 'cv_results.pkl', 'wb'))
    print('ALL_DONE')
