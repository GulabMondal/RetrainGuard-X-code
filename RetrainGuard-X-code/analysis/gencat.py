"""Generator validation by attack category (review M1): anchor detection rate on generated episodes vs on the real
template episodes they are built from, grouped by the targeted process stage. Seed-0 anchors, 2,000 draws per anchor."""
import json, re, numpy as np, sys
sys.path.insert(0, 'src'); from rgx2 import *
def stage(col, ds):
    if ds == 'swat': m = re.search(r'(\d)\d\d', col); return 'Stage ' + m.group(1) if m else '?'
    return col.split('_')[0]
res = {}
for ds in ['hai2103', 'hai2204', 'swat']:
    D = load(ds); A, U = D['anchor'], D['upd']; WIN = len(U) // 8; pool = U[int(WIN * 0.4):WIN]
    S = ep_list(D['real']); TPL, DUR = templates(S); sd = A.std(0) + 1e-3
    cat = []
    for X, s, e in S:
        z = np.abs((X[s:e + 1] - X[max(0, s - 30):s].mean(0)) / sd).max(0); cat.append(stage(D['cols'][int(np.argmax(z))], ds))
    rng = np.random.default_rng(7); ks = []; pairs = []
    for _ in range(2000):                      # same generator as draw_pair, keeping the template index
        k = rng.integers(len(TPL)); f = rng.uniform(0.8, 1.25); m = rng.uniform(0.7, 1.3)
        sig = stretch(TPL[k], f) * m; dur = max(1, int(round(DUR[k] * f))); L = PRE + len(sig) + POST; p = rng.integers(0, len(pool) - L)
        base = pool[p:p + L]; inj = base.copy(); inj[PRE:PRE + len(sig)] += sig; pairs.append((inj, base, PRE, PRE + dur - 1)); ks.append(k)
    ks = np.array(ks)
    for det in ['IF', 'LSTM', 'USAD', 'TRF']:
        M = Det(det, 0).fit(A); g = det_vec(M, pairs); r = np.array(detect_real(M, S))
        out = {}
        for c in sorted(set(cat)):
            idx = [i for i, x in enumerate(cat) if x == c]; sel = np.isin(ks, idx)
            out[c] = dict(n_real=len(idx), real=float(r[idx].mean()), gen=float(g[sel].mean()), n_gen=int(sel.sum()))
        out['all'] = dict(n_real=len(S), real=float(r.mean()), gen=float(g.mean()), n_gen=len(g))
        res[f'{ds}|{det}'] = out; print(ds, det, {c: (round(v['real'], 2), round(v['gen'], 2)) for c, v in out.items()}, flush=True)
json.dump(res, open('results/gencat.json', 'w'), indent=1)
