"""Revision experiments: mass-balance baseline on SWaT (M9), 2,000-draw ground truth (M5), training budget (M8)."""
import json, glob, numpy as np
from collections import defaultdict
from scipy.stats import beta
EPS = 0.05
ld = lambda pat: [json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f)]
def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1); hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k); return lo, hi
key = lambda r: (r['ds'], r['det'], r['seed'], r['scen'], r['t'])
MAIN = {key(r): r for r in ld('logs/main/*.jsonl')}
out = {}

# ---- M9 mass balance (SWaT)
MB = ld('logs/mb/*.jsonl')
if MB:
    same = np.mean([MB_r['dec']['rgx'] == MAIN[key(MB_r)]['dec']['rgx'] for MB_r in MB if key(MB_r) in MAIN])
    d = {}
    for s in ['sliding', 'gfilter', 'gfilter_mb', 'valgate', 'd2a', 'rgx', 'frozen']:
        for sc in ['clean', 'contam']:
            rr = [r for r in MB if r['scen'] == sc]
            d[f'{s}|{sc}'] = dict(viol=float(np.mean([r['dep'][s]['rloss'] > EPS for r in rr])), rloss=float(np.mean([r['dep'][s]['rloss'] for r in rr])),
                                  recall=float(np.mean([r['dep'][s]['recall_final'] for r in rr])), fa=float(np.mean([r['dep'][s]['fa'] for r in rr])))
    kept = float(np.mean([1.0] if False else [r['gt']['gfilter_mb']['rloss'] <= EPS for r in MB]))
    out['mb'] = dict(n=len(MB), same_rgx_decisions=float(same), strat=d, mb_cand_safe=kept)

# ---- M5 2,000 evaluation draws
G2 = ld('logs/gt2000/*.jsonl')
if G2:
    def lab(r, c, n):
        k = int(round(r['gt'][c]['rloss'] * n)); lo, hi = cp(k, n); return 'safe' if hi <= EPS else 'unsafe' if lo > EPS else 'inconclusive'
    pairs = [(r, MAIN[key(r)]) for r in G2 if key(r) in MAIN]
    same_cand = float(np.mean([abs(a['gt']['gated']['rloss'] - b['gt']['gated']['rloss']) < 0.03 for a, b in pairs]))
    agree_bin = float(np.mean([(a['gt']['gated']['rloss'] > EPS) == (b['gt']['gated']['rloss'] > EPS) for a, b in pairs]))
    flip = sum((a['gt']['gated']['rloss'] > EPS) != (b['gt']['gated']['rloss'] > EPS) for a, b in pairs)
    tw2 = defaultdict(int); tw3 = defaultdict(int)
    for a, b in pairs: tw2[lab(a, 'gated', 2000)] += 1; tw3[lab(b, 'gated', 300)] += 1
    ua2 = [a['dec']['rgx'] == 'approve' for a, _ in pairs if a['gt']['gated']['rloss'] > EPS]
    ua2s = sum(a['dec']['rgx'] == 'approve' and lab(a, 'gated', 2000) == 'unsafe' for a, _ in pairs)
    ua3 = [b['dec']['rgx'] == 'approve' for _, b in pairs if b['gt']['gated']['rloss'] > EPS]
    sa2 = [a['dec']['rgx'] == 'approve' for a, _ in pairs if a['gt']['gated']['rloss'] <= EPS]
    dv2 = float(np.mean([a['dep']['rgx']['rloss'] > EPS for a, _ in pairs])); dv3 = float(np.mean([b['dep']['rgx']['rloss'] > EPS for _, b in pairs]))
    out['gt2000'] = dict(n=len(pairs), same_decisions=float(np.mean([a['dec']['rgx'] == b['dec']['rgx'] for a, b in pairs])), agree_binary=agree_bin, flips=int(flip),
                         three2000=dict(tw2), three300=dict(tw3), ua2000=float(np.mean(ua2)), n_unsafe2000=len(ua2), ua300=float(np.mean(ua3)), n_unsafe300=len(ua3),
                         ua_supported2000=int(ua2s), sa2000=float(np.mean(sa2)), dv2000=dv2, dv300=dv3)

# ---- M8 training budget (LSTM, HAI 21.03 and SWaT, seeds 0-2)
bud = {}
for tag, lab_ in [('main', '3'), ('ep10', '10'), ('ep20', '20'), ('ep30', '30'), ('epearly', 'early')]:
    rr = [r for r in MAIN.values() if r['det'] == 'LSTM' and r['ds'] in ('hai2103', 'swat') and r['seed'] < 3] if tag == 'main' else ld(f'logs/{tag}/*.jsonl')
    if not rr: continue
    for ds in ['hai2103', 'swat']:
        x = [r for r in rr if r['ds'] == ds]
        if not x: continue
        u = [r for r in x if r['gt']['gated']['rloss'] > EPS]; sf = [r for r in x if r['gt']['gated']['rloss'] <= EPS]
        bud[f'{ds}|{lab_}'] = dict(n=len(x), ep0=float(np.mean([r.get('ep0', 3) for r in x])),
            m0_real=float(np.mean([r['m0_real'] for r in x])), m0_final=float(np.mean([r['m0_final'] for r in x])),
            fa_frozen=float(np.mean([r['dep']['frozen']['fa'] for r in x])),
            unsafe_plain=float(np.mean([r['gt']['plain']['rloss'] > EPS for r in x])),
            ua=float(np.mean([r['dec']['rgx'] == 'approve' for r in u])) if u else None, n_unsafe=len(u),
            sa=float(np.mean([r['dec']['rgx'] == 'approve' for r in sf])) if sf else None, n_safe=len(sf),
            dv_rgx=float(np.mean([r['dep']['rgx']['rloss'] > EPS for r in x])), dv_sl=float(np.mean([r['dep']['sliding']['rloss'] > EPS for r in x])),
            dv_vg=float(np.mean([r['dep']['valgate']['rloss'] > EPS for r in x])),
            rec_rgx=float(np.mean([r['dep']['rgx']['recall_final'] for r in x])), rec_fr=float(np.mean([r['dep']['frozen']['recall_final'] for r in x])))
out['budget'] = bud
json.dump(out, open('results/results5.json', 'w'), indent=1)

# ---- tables
DSN = {'hai2103': 'HAI 21.03', 'swat': 'SWaT'}
if bud:
    rows = []
    for ds in ['hai2103', 'swat']:
        for lab_ in ['3', '10', '20', '30', 'early']:
            v = bud.get(f'{ds}|{lab_}')
            if not v: continue
            e = f"early ({v['ep0']:.0f})" if lab_ == 'early' else lab_
            pct = lambda z: '--' if z is None else f'{100*z:.1f}'
            rows.append(f"{DSN[ds]} & {e} & {v['m0_real']:.2f} & {v['m0_final']:.2f} & {pct(v['unsafe_plain'])} & {pct(v['ua'])} & {pct(v['sa'])} & {pct(v['dv_rgx'])} & {pct(v['dv_sl'])} & {pct(v['dv_vg'])} \\\\")
        rows.append('\\midrule')
    open('paper/tab_budget.tex', 'w').write(r"""\begin{table*}[!t]
\centering
\caption{Training-budget sensitivity (LSTM, seeds 0--2, both scenarios). Anchor detection on $S_{\mathrm{real}}$ and $S_{\mathrm{final}}$; share of sliding-window candidates that are truly unsafe; RetrainGuard-X approval of truly unsafe and truly safe candidates; share of updates after which the deployed model is truly unsafe for RetrainGuard-X (RGX), sliding-window retraining and the validation gate. ``Early'': early stopping on a chronological validation split (mean epochs of the anchor in parentheses).}
\label{tab:budget}
\setlength{\tabcolsep}{4pt}\footnotesize
\begin{tabular}{llcccccccc}
\toprule
 & & \multicolumn{2}{c}{Anchor detection} & Unsafe & \multicolumn{2}{c}{RGX approval (\%)} & \multicolumn{3}{c}{Deployed unsafe (\%)} \\
Dataset & Epochs & $S_{\mathrm{real}}$ & $S_{\mathrm{final}}$ & cand.\ (\%) & unsafe & safe & RGX & Sliding & Valid.\ gate \\
\midrule
""" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
print(json.dumps({k: v for k, v in out.items() if k != 'budget'}, indent=0)[:3000]); print(json.dumps(bud, indent=0)[:3000])

if 'mb' in out:
    S = out['mb']['strat']; rows = []
    for s, n in [('sliding', 'Sliding window'), ('gfilter', 'Phys.\\ filter, adapted'), ('gfilter_mb', 'Phys.\\ filter, mass bal.\\ \\cite{grossmann2026physics}'),
                 ('valgate', 'Validation gate'), ('d2a', 'Drift2Act-style'), ('rgx', '\\textbf{RetrainGuard-X}')]:
        rows.append(f"{n} & " + " & ".join(f"{100*S[f'{s}|{sc}']['viol']:.1f} & {S[f'{s}|{sc}']['recall']:.2f}" for sc in ['clean', 'contam']) + " \\\\")
    open('paper/tab_mb.tex', 'w').write(r"""\begin{table}[!t]
\centering
\caption{SWaT with the reproduced mass-balance filter of \cite{grossmann2026physics} (LSTM and Isolation Forest, ten seeds). Share of updates after which the deployed model is truly unsafe, and recall on real held-out attacks.}
\label{tab:mb}
\setlength{\tabcolsep}{3pt}\footnotesize
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{Clean} & \multicolumn{2}{c}{Contaminated} \\
Strategy & Unsafe (\%) & Recall & Unsafe (\%) & Recall \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
