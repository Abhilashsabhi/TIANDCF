"""DDPG baseline (reward of the original DDPG car-following environment: speed matching, TTC/gap safety, jerk, -100 on collision), vectorised, trained per CV fold, evaluated closed loop."""
import sys, os, time, pickle, numpy as np, torch, torch.nn as nn
from benchmark import *
import benchmark_cv as C
torch.set_num_threads(16)
AMIN, AMAX = -5.0, 3.0
def mlp(i, o, h=64): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))
def obs_t(gap, v, vl): return torch.clamp(torch.stack([gap / 120, v / 41.67, (vl - v) / 20], -1), -1, 1)

def reward(gap_n, v_n, a, a_prev, vl_n, vr_prev):
    r_eff = -0.4 * (v_n - vl_n) ** 2
    ttc = torch.where(vr_prev < -1e-3, gap_n / torch.clamp(-vr_prev, min=1e-3), torch.full_like(gap_n, 1e9))
    r_saf = torch.where(gap_n <= 2.0, torch.full_like(gap_n, -20.0), torch.where(ttc < 3.0, -0.4 * (3.0 - ttc) ** 2, torch.zeros_like(gap_n)))
    r_com = -0.2 * ((a - a_prev) / DT) ** 2
    return r_eff + r_saf + r_com

def train_ddpg(x, seed, rounds=150, n_env=256):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    X = torch.tensor(x)
    actor, critic = mlp(3, 1), mlp(4, 1)
    ta, tc = mlp(3, 1), mlp(4, 1); ta.load_state_dict(actor.state_dict()); tc.load_state_dict(critic.state_dict())
    oa, oc = torch.optim.Adam(actor.parameters(), 1e-4), torch.optim.Adam(critic.parameters(), 1e-3)
    act = lambda net, o: AMIN + (AMAX - AMIN) * (torch.tanh(net(o).squeeze(-1)) + 1) / 2
    buf = {k: [] for k in 'o a r o2 d'.split()}; cap = 400000
    for rd in range(rounds):
        w = X[torch.tensor(rng.choice(len(X), n_env))]
        gap, v = w[:, 9, 0].clone(), w[:, 9, 1].clone(); a_prev = torch.zeros(n_env); alive = torch.ones(n_env, dtype=torch.bool)
        sigma = max(0.3, 1.5 * (1 - rd / rounds))
        for t in range(10, T):
            vl, vlp = w[:, t, 3], w[:, t - 1, 3]; o = obs_t(gap, v, vlp)
            with torch.no_grad(): a = torch.clamp(act(actor, o) + sigma * torch.randn(n_env), AMIN, AMAX)
            vn = torch.clamp(v + a * DT, min=0.001); gn = gap + 0.5 * DT * ((vl - vn) + (vlp - v))
            r = reward(gn, vn, a, a_prev, vl, vlp - v); col = gn < 0; r = r - 100.0 * col
            o2 = obs_t(gn, vn, vl); d = col | (t == T - 1)
            idx = alive.nonzero().squeeze(-1)
            for k, val in zip('o a r o2 d'.split(), (o, a, r, o2, d.float())): buf[k].append(val[idx].detach())
            alive = alive & ~col; gap, v, a_prev = gn, vn, a
            if not alive.any(): break
            if t % 2 == 0 and sum(len(b) for b in buf['o']) > 5000:
                B = {k: torch.cat(buf[k][-1500:]) for k in buf}; j = torch.randint(0, len(B['o']), (256,)); b = {k: B[k][j] for k in B}
                with torch.no_grad():
                    q2 = tc(torch.cat([b['o2'], ((act(ta, b['o2']) - AMIN) / (AMAX - AMIN) * 2 - 1)[:, None]], 1)).squeeze(-1)
                    y = b['r'] / 10 + 0.99 * (1 - b['d']) * q2
                an = (b['a'] - AMIN) / (AMAX - AMIN) * 2 - 1
                lc = ((critic(torch.cat([b['o'], an[:, None]], 1)).squeeze(-1) - y) ** 2).mean(); oc.zero_grad(); lc.backward(); oc.step()
                aa = (torch.tanh(actor(b['o']).squeeze(-1)))
                la = -critic(torch.cat([b['o'], aa[:, None]], 1)).mean(); oa.zero_grad(); la.backward(); oa.step()
                for n, tn in ((actor, ta), (critic, tc)):
                    for p, q in zip(n.parameters(), tn.parameters()): q.data.mul_(0.995).add_(0.005 * p.data)
        for k in buf: buf[k] = buf[k][-(cap // n_env):]
    def policy(h, vl):
        with torch.no_grad():
            o = obs_t(torch.tensor(h[:, -1, 0], dtype=torch.float32), torch.tensor(h[:, -1, 1], dtype=torch.float32), torch.tensor(vl, dtype=torch.float32))
            return act(actor, o).numpy().astype(np.float64)
    return policy

if __name__ == '__main__':
    bags, fold_of = C.folds(); keys = sorted(bags); out = dict(eg=[], ev=[], c=[], bag=[])
    for f in range(5):
        t0 = time.time(); test_k = [k for k in keys if fold_of[k] == f]; tr_k = [k for k in keys if fold_of[k] != f]
        xte, bte = C.windows(bags, test_k, T); xtr, _ = C.windows(bags, tr_k, 5)
        pol = train_ddpg(xtr, f); g, v = rollout(pol, xte); eg, ev, c = metrics(g, v, xte, True)
        out['eg'] += list(eg); out['ev'] += list(ev); out['c'] += list(c); out['bag'] += list(bte)
        print(f'fold {f}: gap {np.sqrt((eg**2).mean()):.2f} speed {np.sqrt((ev**2).mean()):.2f} coll {c.mean():.3f} {time.time()-t0:.0f}s', flush=True)
        pickle.dump(out, open(R + 'ddpg_cv.pkl', 'wb'))
    print('ALL_DONE')
