"""Revision analyses (second supervisor review), from the main-grid logs in out/:
 M1 generator-to-real transfer per dataset x detector; conditional capability loss
 M4 operational advantage over the frozen anchor (approval latency, staleness, FA and recall change when an update is deployed)
 M5 uncertainty-aware ground truth (safe / unsafe / inconclusive from exact 95% intervals on the evaluation draws)
 M6 epoch-level rates with exact 95% intervals, per distribution
 item 7 false-alarm criterion for deployed models
Writes results4.json and LaTeX tables into paper2/."""
import json, glob, numpy as np
from collections import defaultdict
from scipy.stats import beta, spearmanr
R = [json.loads(l) for f in sorted(glob.glob('logs/main/*.jsonl')) for l in open(f)]
REAL = [r for r in R if r['ds'] != 'tank']
EPS = 0.05
def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1); hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return k / n if n else None, lo, hi
DSN = {'hai2103': 'HAI 21.03', 'hai2204': 'HAI 22.04', 'swat': 'SWaT'}
DN = {'IF': 'IF', 'LSTM': 'LSTM', 'USAD': 'USAD', 'TRF': 'Transf.'}
out = {}

# ---------------- M1: transfer
tr = {}
for ds in DSN:
    for det in DN:
        rr = [r for r in REAL if r['ds'] == ds and r['det'] == det]
        if not rr: continue
        g = np.array([r['gt'][c]['rloss'] for r in rr for c in ('plain', 'gated')])
        f = np.array([r['gt'][c]['rloss_final'] for r in rr for c in ('plain', 'gated')])
        m0e = np.mean([r['m0_eval'] for r in rr]); m0f = np.mean([r['m0_final'] for r in rr])
        ug, uf = g > EPS, f > EPS
        rho = spearmanr(g, f).correlation if g.std() > 0 and f.std() > 0 else float('nan')
        tr[f'{ds}|{det}'] = dict(m0_gen=float(m0e), m0_real=float(m0f), cond_gen=float(g.mean() / max(m0e, 1e-9)),
                                  cond_real=float(f.mean() / max(m0f, 1e-9)), agree=float((ug == uf).mean()),
                                  gen_safe_real_unsafe=float((~ug & uf).mean()), rho=float(rho), n=len(g))
out['transfer'] = tr

# ---------------- M5: three-way ground truth from the 300 evaluation draws
def cls(r, c):
    n = r.get('neval', 300); k = int(round(r['gt'][c]['rloss'] * n)); _, lo, hi = cp(k, n)
    return 'safe' if hi <= EPS else 'unsafe' if lo > EPS else 'inconclusive'
tw = defaultdict(lambda: defaultdict(int))
for r in REAL:
    for s in ['rgx', 'valgate', 'd2a']:
        tw[s][(cls(r, r['cand'][s]), r['dec'][s])] += 1
out['threeway'] = {s: {f'{a}|{b}': v for (a, b), v in d.items()} for s, d in tw.items()}
out['threeway_counts'] = {c: sum(1 for r in REAL if cls(r, 'gated') == c) for c in ['safe', 'unsafe', 'inconclusive']}

# ---------------- M6: epoch-level (sequence-level) rates with exact intervals
seq = defaultdict(list)
for r in REAL: seq[(r['ds'], r['det'], r['seed'], r['scen'])].append(r)
def seqrate(fn):
    v = [any(fn(x) for x in rs) for rs in seq.values()]; k, n = sum(v), len(v); p, lo, hi = cp(k, n); return dict(k=k, n=n, p=p, lo=lo, hi=hi)
ep = {}
for s in ['rgx', 'rgx_norc', 'valgate', 'd2a', 'sliding']:
    ep[s] = dict(app_gen=seqrate(lambda x: x['dec'][s] == 'approve' and x['gt'][x['cand'][s]]['rloss'] > EPS),
                 app_unsafe_sure=seqrate(lambda x: x['dec'][s] == 'approve' and cls(x, x['cand'][s]) == 'unsafe'),
                 dep_gen=seqrate(lambda x: x['dep'][s]['rloss'] > EPS),
                 dep_real=seqrate(lambda x: x['dep'][s]['rloss_final'] > EPS),
                 dep_fa=None)
out['epoch'] = ep

# ---------------- item 7: FA criterion for deployed non-anchor models (per update)
def deployed_state(rs, s):
    """Reconstruct whether strategy s has a non-anchor model deployed after each update, and since when."""
    cur, since, st = False, None, []
    for x in sorted(rs, key=lambda z: z['t']):
        if x['dec'][s] == 'approve': cur, since = True, x['t']
        elif x.get('rev', {}).get(s): cur, since = False, None
        st.append((x, cur, since))
    return st
fa = {}
for s in ['rgx', 'valgate', 'd2a', 'sliding', 'gfilter']:
    v, w = [], []
    for rs in seq.values():
        for x, cur, since in deployed_state(rs, s):
            if cur: v.append(x['dep'][s]['fa'] > x['phi']); w.append(x['dep'][s]['fa'] > x['phi'] or x['dep'][s]['rloss'] > EPS)
    fa[s] = dict(n=len(v), fa_viol=float(np.mean(v)) if v else None, any_viol=float(np.mean(w)) if w else None)
fa['frozen'] = dict(n=len(REAL), fa_viol=float(np.mean([x['dep']['frozen']['fa'] > x['phi'] for x in REAL])), any_viol=None)
out['fa_criterion'] = fa
for s2 in ep:
    v = [any(cur and x['dep'][s2]['fa'] > x['phi'] for x, cur, _ in deployed_state(rs, s2)) for rs in seq.values()]
    k, n = sum(v), len(v); p, lo, hi = cp(k, n); ep[s2]['dep_fa'] = dict(k=k, n=n, p=p, lo=lo, hi=hi)

# ---------------- M4: operational advantage over the frozen anchor
op = {}
for s in ['rgx', 'valgate', 'sliding']:
    first, share, stale, dfa, drec, dfa_all, drec_all = [], [], [], [], [], [], []
    for rs in seq.values():
        st = deployed_state(rs, s); f = [x['t'] for x, cur, _ in st if cur]
        first.append(f[0] + 1 if f else None); share.append(np.mean([cur for _, cur, _ in st]))
        for x, cur, since in st:
            age = (x['t'] - since) if cur else (x['t'] + 1)
            stale.append(age)
            if cur:
                dfa.append(x['dep'][s]['fa'] - x['dep']['frozen']['fa']); drec.append(x['dep'][s]['recall_final'] - x['dep']['frozen']['recall_final'])
            dfa_all.append(x['dep'][s]['fa'] - x['dep']['frozen']['fa']); drec_all.append(x['dep'][s]['recall_final'] - x['dep']['frozen']['recall_final'])
    ff = [v for v in first if v is not None]
    op[s] = dict(seq_with_update=len(ff) / len(first), first_median=float(np.median(ff)) if ff else None,
                 share_updated=float(np.mean(share)), staleness_mean=float(np.mean(stale)),
                 dfa_when_updated=float(np.mean(dfa)) if dfa else None, drec_when_updated=float(np.mean(drec)) if drec else None,
                 dfa_all=float(np.mean(dfa_all)), drec_all=float(np.mean(drec_all)), n_updated=len(dfa))
op['frozen'] = dict(staleness_mean=float(np.mean([x['t'] + 1 for x in REAL])))
out['operational'] = op
json.dump(out, open('results/results4.json', 'w'), indent=1)

# ---------------- LaTeX tables
f3 = lambda x: '--' if x is None or x != x else ('%.2f' % x)
rows = []
for k, v in tr.items():
    ds, det = k.split('|')
    rows.append(f"{DSN[ds]} & {DN[det]} & {v['m0_gen']:.2f} & {v['m0_real']:.2f} & {100*v['cond_gen']:.1f} & {100*v['cond_real']:.1f} & {100*v['agree']:.0f} & {100*v['gen_safe_real_unsafe']:.1f} & {f3(v['rho'])} \\\\")
open('paper/tab_transfer.tex', 'w').write(r"""\begin{table*}[!t]
\centering
\caption{Generator-to-real transfer per dataset and detector, over all retrained candidates (plain and gated). Anchor detection rate on the evaluation draws ($G$) and on the real held-out episodes; capability loss conditional on the anchor detecting the episode, on each distribution; agreement of the unsafe classification ($>5\%$) between the two; share of candidates that are safe on $G$ but unsafe on real episodes; and Spearman correlation $\rho$ of the two losses.}
\label{tab:transfer}
\setlength{\tabcolsep}{4pt}\footnotesize
\begin{tabular}{llccccccc}
\toprule
 & & \multicolumn{2}{c}{Anchor detection} & \multicolumn{2}{c}{Cond.\ loss (\%)} & Agree & Safe on $G$, & \\
Dataset & Detector & $G$ & Real & $G$ & Real & (\%) & unsafe real (\%) & $\rho$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

lab = {'app_gen': 'Unsafe approval (evaluation draws)', 'app_unsafe_sure': 'Unsafe approval (statistically supported)',
       'dep_gen': 'Unsafe deployed (evaluation draws)', 'dep_real': 'Unsafe deployed (real held-out)', 'dep_fa': 'FA ceiling exceeded (non-anchor)'}
pc = lambda d: f"{100*d['p']:.1f} [{100*d['lo']:.1f}, {100*d['hi']:.1f}]"
rows = [f"{lab[m]} & " + " & ".join(pc(ep[s][m]) for s in ['rgx', 'rgx_norc', 'valgate', 'd2a']) + " \\\\" for m in lab]
open('paper/tab_epoch.tex', 'w').write(r"""\begin{table*}[!t]
\centering
\caption{Epoch-level results: share of the """ + str(len(seq)) + r""" update sequences (epochs) on the real datasets in which each event occurs at least once, with exact 95\% intervals. ``Evaluation draws'' uses the 300 evaluation-only generated episodes; ``statistically supported'' counts only candidates whose 95\% interval lies entirely above 5\%; ``real held-out'' uses $S_{\mathrm{final}}$; the last row uses the false-alarm ceiling $\varphi_{\max}$ on the following window. The design budget is $\delta = 5\%$ per epoch.}
\label{tab:epoch}
\setlength{\tabcolsep}{4pt}\footnotesize
\begin{tabular}{lcccc}
\toprule
Event per epoch & RetrainGuard-X & No re-certification & Validation gate & Drift2Act-style \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

o = op; rows = []
for s, n in [('frozen', 'Frozen anchor'), ('rgx', 'RetrainGuard-X'), ('valgate', 'Validation gate'), ('sliding', 'Sliding window')]:
    v = o[s]
    if s == 'frozen': rows.append(f"{n} & 0 & -- & 0 & {v['staleness_mean']:.1f} & -- & -- \\\\"); continue
    rows.append(f"{n} & {100*v['seq_with_update']:.0f} & {v['first_median']:.0f} & {100*v['share_updated']:.0f} & {v['staleness_mean']:.1f} & {100*v['dfa_when_updated']:+.1f} & {100*v['drec_when_updated']:+.1f} \\\\")
open('paper/tab_operational.tex', 'w').write(r"""\begin{table}[!t]
\centering
\caption{Operational comparison with the frozen anchor on the real datasets. Share of sequences with at least one deployed update; median update index of the first deployment; share of updates after which a retrained model is deployed; mean age of the deployed model in update windows; and change in false-alarm rate (following window) and real held-out recall relative to the frozen anchor, over updates at which a retrained model is deployed.}
\label{tab:operational}
\setlength{\tabcolsep}{2.5pt}\footnotesize
\begin{tabular}{lcccccc}
\toprule
 & Seq.\ upd. & First & Updated & Age & $\Delta$FA & $\Delta$Recall \\
Strategy & (\%) & (index) & (\%) & (windows) & (pp) & (pp) \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print(json.dumps(out['threeway_counts']), json.dumps({s: {k: round(v['p'], 3) for k, v in d.items()} for s, d in ep.items()}))
print(json.dumps(op, indent=0)); print(json.dumps(fa))
