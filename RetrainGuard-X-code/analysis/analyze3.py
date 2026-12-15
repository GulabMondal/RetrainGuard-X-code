"""Extra analyses requested in the supervisor review: attack-stratified results (item 14), event-level metrics (item 15),
and approval of clearly safe candidates. Writes results3.json and two LaTeX tables."""
import json, glob, re, numpy as np, sys
from collections import defaultdict
sys.path.insert(0, 'src'); from rgx2 import load, ep_list
R = [json.loads(l) for f in sorted(glob.glob('logs/main/*.jsonl')) for l in open(f)]
REAL = [r for r in R if r['ds'] != 'tank']
S = ['frozen', 'sliding', 'gfilter', 'valgate', 'd2a', 'rgx']
NM = {'frozen': 'Frozen anchor', 'sliding': 'Sliding window', 'gfilter': 'Physics filtering \\cite{grossmann2026physics}',
      'valgate': 'Validation gate', 'd2a': 'Drift2Act-style \\cite{drift2act2026}', 'rgx': '\\textbf{RetrainGuard-X}'}
DSN = {'hai2103': 'HAI 21.03', 'hai2204': 'HAI 22.04', 'swat': 'SWaT'}

def stage(col, ds):
    if ds == 'swat': m = re.search(r'(\d)\d\d', col); return 'Stage ' + m.group(1) if m else '?'
    return col.split('_')[0]

# ---- attack categories: the process stage whose channel deviates most during the episode
cat = {}
for ds in ['hai2103', 'hai2204', 'swat']:
    D = load(ds); mu, sd = D['anchor'].mean(0), D['anchor'].std(0) + 1e-3; c = []
    for X, s, e in ep_list(D['final']):
        z = np.abs((X[s:e + 1] - X[max(0, s - 30):s].mean(0)) / sd).max(0); c.append(stage(D['cols'][int(np.argmax(z))], ds))
    dur = [e - s + 1 for X, s, e in ep_list(D['final'])]
    cat[ds] = dict(stage=c, dur=['short' if d * 10 < 120 else 'long' for d in dur])

def strat(key):
    """Per category: share of anchor-detected episodes the deployed model misses (real capability loss)."""
    out = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in REAL:
        f0 = r['dep']['frozen']['fbits']; C = cat[r['ds']][key]
        for s in S:
            fb = r['dep'][s]['fbits']
            for i, (a, b) in enumerate(zip(f0, fb)):
                if a == '1':
                    g = f"{DSN[r['ds']]} {C[i]}" if key == 'stage' else C[i]
                    out[g][s][0] += (b == '0'); out[g][s][1] += 1
    return {g: {s: (v[0] / v[1] if v[1] else None, v[1]) for s, v in d.items()} for g, d in out.items()}

def event():
    out = {}
    for s in S:
        e = [r['dep'][s]['ev'] for r in REAL]
        g = lambda k: [x[k] for x in e if x[k] is not None]
        out[s] = dict(prec=float(np.mean(g('prec'))), auprc=float(np.mean(g('auprc'))), delay=float(np.median(g('delay'))),
                      recall=float(np.mean([r['dep'][s]['recall_final'] for r in REAL])))
    return out

def clear_safe():
    a = [r['dec']['rgx'] == 'approve' for r in REAL if r['gt']['gated']['rloss'] <= 0.025]
    b = [r['dec']['rgx'] == 'approve' for r in REAL if r['gt']['gated']['rloss'] <= 0.01]
    return dict(n25=len(a), sa25=float(np.mean(a)), n10=len(b), sa10=float(np.mean(b)))

res = dict(stage=strat('stage'), dur=strat('dur'), event=event(), clear=clear_safe(),
           ncat={ds: {k: int(sum(1 for x in v['stage'] if x == k)) for k in set(v['stage'])} for ds, v in cat.items()})
json.dump(res, open('results/results3.json', 'w'), indent=1)

f3 = lambda x: '--' if x is None else ('%.3f' % x).replace('0.', '.')
rows = []
for g in sorted(res['stage']) + ['short', 'long']:
    d = res['stage'][g] if g in res['stage'] else res['dur'][g]
    lab = g if g in res['stage'] else ('All, $<$2 min' if g == 'short' else 'All, $\\ge$2 min')
    rows.append(f"{lab} & {d['rgx'][1]} & " + " & ".join(f3(d[s][0]) for s in S[1:]) + " \\\\")
open('paper/tab_strat.tex', 'w').write(r"""\begin{table}[!t]
\centering
\caption{Results stratified by attack category on the real held-out episodes $S_{\mathrm{final}}$ (both scenarios, all detectors and seeds). Category is the process stage whose channel deviates most during the episode, and episode length. Entries are the share of anchor-detected episodes that the deployed model misses; $n$ counts anchor detections. Slid.: sliding window; Phys.: physics filtering \cite{grossmann2026physics}; Valid.: validation gate; D2A: Drift2Act-style; RGX: RetrainGuard-X.}
\label{tab:strat}
\setlength{\tabcolsep}{2.5pt}\footnotesize
\begin{tabular}{lcccccc}
\toprule
Category & $n$ & Slid. & Phys. & Valid. & D2A & RGX \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
rows = [f"{NM[s]} & {res['event'][s]['recall']:.2f} & {res['event'][s]['prec']:.2f} & {res['event'][s]['auprc']:.2f} & {res['event'][s]['delay']:.0f} \\\\" for s in S]
open('paper/tab_event.tex', 'w').write(r"""\begin{table}[!t]
\centering
\caption{Event-level metrics of the deployed models on the real held-out test files (HAI 21.03, HAI 22.04 and SWaT, both scenarios): event recall, event precision (share of alarm events that overlap an attack), point-wise AUPRC and median detection delay of detected episodes.}
\label{tab:event}
\setlength{\tabcolsep}{4pt}\footnotesize
\begin{tabular}{lcccc}
\toprule
Strategy & Recall & Precision & AUPRC & Delay (s) \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print(json.dumps(res['clear']), json.dumps(res['ncat']))
