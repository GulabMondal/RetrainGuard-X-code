import json, glob, numpy as np, itertools
from collections import defaultdict
from scipy.stats import beta, friedmanchisquare, wilcoxon

R = [json.loads(l) for f in sorted(glob.glob('logs/main/*.jsonl')) for l in open(f)]
HAI = [r for r in R if r['ds'] != 'tank']; TANK = [r for r in R if r['ds'] == 'tank']
TAU, RREAL, T, EPS = 0.5, 2, 8, 0.05
MAIN = ['frozen', 'fixed', 'drift', 'sliding', 'robust', 'gfilter', 'pinn', 'valgate', 'd2a', 'rgx_real', 'rgx']
ABL = ['rgx', 'rgx_norc', 'rgx_nogate', 'rgx_prev', 'rgx_pi2', 'rgx_noreg']
def ucb(b, n, d): return 1.0 if b >= n else beta.ppf(1 - d, b + 1, n - b)
def lcb(b, n, d): return 0.0 if b <= 0 else beta.ppf(d, b, n - b + 1)

def dec_table(recs, strats, eps=EPS, key='rloss'):
    out = {}
    for s in strats:
        c = {True: defaultdict(int), False: defaultdict(int)}; seq = defaultdict(bool)
        for r in recs:
            ck = r['cand'].get(s)
            if ck is None: continue
            u = r['gt'][ck][key] > eps; d = r['dec'][s]; d = 'defer' if d == 'keep' else d
            c[u][d] += 1; seq[(r['ds'], r['det'], r['seed'], r['scen'])] |= (d == 'approve' and u)
        if not seq: continue
        tot = lambda u: max(1, sum(c[u].values()))
        out[s] = dict(n_unsafe=sum(c[True].values()), n_safe=sum(c[False].values()),
                      ua=c[True]['approve'] / tot(True), ud=c[True]['defer'] / tot(True), ur=c[True]['reject'] / tot(True),
                      sa=c[False]['approve'] / tot(False), sd=c[False]['defer'] / tot(False), sr=c[False]['reject'] / tot(False),
                      seqviol=float(np.mean(list(seq.values()))), nseq=len(seq))
    return out

def deployed(recs, s):
    v = [r['dep'][s] for r in recs if s in r['dep']]
    if not v: return None
    return dict(rloss=float(np.mean([x['rloss'] for x in v])), recall=float(np.mean([x['recall_final'] for x in v])),
                fa=float(np.mean([x['fa'] for x in v])), viol=float(np.mean([x['rloss'] > EPS for x in v])),
                seqviol_dep=float(np.mean(list(_seqdep(recs, s).values()))),
                revert=float(np.mean([bool(r.get('rev', {}).get(s)) for r in recs if s in r['dep']])))

def _seqdep(recs, s):
    q = defaultdict(bool)
    for r in recs:
        if s in r['dep']: q[(r['ds'], r['det'], r['seed'], r['scen'])] |= r['dep'][s]['rloss'] > EPS
    return q

def units(recs, s, m):
    u = defaultdict(list)
    for r in recs:
        if s in r['dep']: u[(r['ds'], r['det'], r['seed'], r['scen'])].append(r['dep'][s][m])
    return {k: np.mean(v) for k, v in u.items()}

def stats(recs, strats, m):
    us = {s: units(recs, s, m) for s in strats}; keys = sorted(set.intersection(*[set(v) for v in us.values()]))
    M = np.array([[us[s][k] for s in strats] for k in keys])
    fr = friedmanchisquare(*M.T); j0 = strats.index('rgx'); ps = []
    for j, s in enumerate(strats):
        if s == 'rgx': continue
        try: p = wilcoxon(M[:, j0], M[:, j]).pvalue
        except ValueError: p = 1.0
        ps.append((s, p))
    order = sorted(ps, key=lambda x: x[1]); adj = {}; run = 0
    for i, (s, p) in enumerate(order): run = max(run, min(1, (len(order) - i) * p)); adj[s] = run
    rng = np.random.default_rng(0); ci = {}
    for j, s in enumerate(strats):
        bs = [M[rng.integers(0, len(M), len(M)), j].mean() for _ in range(2000)]
        ci[s] = (float(M[:, j].mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    return dict(chi2=float(fr.statistic), p=float(fr.pvalue), n=len(M), holm=adj, ci=ci)

def offline(r, eps, delta, n=300, mode='cp'):
    if r['T_data'] < TAU: return 'reject', 0
    if r['raw']['reg']['gated'] > RREAL: return 'defer', 0
    bits = r['raw']['loss_gated'][:n]; d = delta / (2 * T); fb, fn = r['raw']['fa_gated']
    faok = ucb(fb, fn, d) <= r['phi']
    if mode == 'cp':
        b = bits.count('1')
        if lcb(b, n, d) > eps: return 'reject', n
        return ('approve' if ucb(b, n, d) <= eps and faok else 'defer'), n
    la = np.array([0.25, 0.5, 0.75, 1.0]); lr = np.array([1., 2., 5., 10., 19.]); Ka, Kr = np.ones(4), np.ones(5)
    for i, ch in enumerate(bits):
        x = 1.0 if ch == '1' else 0.0; Ka *= 1 + la * (eps - x); Kr *= 1 + lr * (x - eps)
        if Kr.mean() >= 1 / d: return 'reject', i + 1
        if Ka.mean() >= 1 / d and faok: return 'approve', i + 1
    return 'defer', len(bits)

def variant(recs, fn, eps=EPS):
    c = {True: defaultdict(int), False: defaultdict(int)}; seq = defaultdict(bool); dr = []
    for r in recs:
        d, n = fn(r); u = r['gt']['gated']['rloss'] > eps; c[u][d] += 1
        seq[(r['ds'], r['det'], r['seed'], r['scen'])] |= (d == 'approve' and u)
        if n: dr.append(n)
    tot = lambda u: max(1, sum(c[u].values()))
    return dict(sa=c[False]['approve'] / tot(False), ua=c[True]['approve'] / tot(True), seqviol=float(np.mean(list(seq.values()))),
                draws=float(np.mean(dr)) if dr else 0.0, n_safe=sum(c[False].values()), n_unsafe=sum(c[True].values()))

def summary(recs):
    out = {'n': len(recs)}
    out['decisions'] = dec_table(recs, MAIN + ABL[1:])
    out['decisions_final'] = dec_table(recs, MAIN, key='rloss_final')
    out['by_scen'] = {sc: {s: deployed([r for r in recs if r['scen'] == sc], s) for s in MAIN + ABL[1:]} for sc in ['clean', 'contam']}
    out['by_ds_det'] = {}
    for ds in sorted(set(r['ds'] for r in recs)):
        for det in sorted(set(r['det'] for r in recs if r['ds'] == ds)):
            rr = [r for r in recs if r['ds'] == ds and r['det'] == det]
            out['by_ds_det'][f'{ds}|{det}'] = dict(
                dec=dec_table(rr, ['rgx', 'valgate', 'd2a', 'sliding', 'gfilter']),
                dep_contam={s: deployed([r for r in rr if r['scen'] == 'contam'], s) for s in ['sliding', 'gfilter', 'valgate', 'd2a', 'rgx', 'frozen']},
                anchor=dict(real=float(np.mean([r['m0_real'] for r in rr if r['t'] == 0])), final=float(np.mean([r['m0_final'] for r in rr if r['t'] == 0])),
                            G=float(np.mean([r['m0_eval'] for r in rr])), fa0=float(np.mean([r['phi'] for r in rr]) - 0.02)),
                unsafe_share={k: float(np.mean([r['gt'][k]['unsafe'] for r in rr if r['contaminated']])) for k in rr[0]['gt']},
                unsafe_share_clean={k: float(np.mean([r['gt'][k]['unsafe'] for r in rr if r['scen'] == 'clean'])) for k in rr[0]['gt']},
                T_clean=float(np.mean([r['T_data'] for r in rr if not r['contaminated']])),
                T_contam=float(np.mean([r['T_data'] for r in rr if r['contaminated']])) if any(r['contaminated'] for r in rr) else None)
    out['stats'] = {m: stats(recs, [s for s in MAIN if s not in ('pinn',)], m) for m in ['rloss', 'recall_final', 'fa']}
    out['sens'] = {f'{e}|{d}': variant(recs, lambda r: offline(r, e, d), eps=e) for e, d in itertools.product([0.02, 0.05, 0.10], [0.01, 0.05, 0.10])}
    out['seq'] = variant(recs, lambda r: offline(r, EPS, 0.05, mode='seq'))
    out['cp'] = variant(recs, lambda r: offline(r, EPS, 0.05))
    return out

if __name__ == '__main__':
    res = {'hai': summary(HAI)}
    if TANK: res['tank'] = summary(TANK)
    json.dump(res, open('results/results2.json', 'w'), indent=1, default=float)
    h = res['hai']; print('records', h['n'])
    for s, v in h['decisions'].items(): print(f"{s:11s} unsafe n={v['n_unsafe']} app {v['ua']:.3f} | safe n={v['n_safe']} app {v['sa']:.3f} | seqviol {v['seqviol']:.3f}")
