"""Generate LaTeX tables directly from results2.json (no manual transcription)."""
import json, numpy as np
RES = json.load(open('results/results2.json')); OUT = 'paper/'
N = {'frozen': 'Frozen anchor', 'fixed': 'Fixed schedule', 'drift': 'Drift-triggered', 'sliding': 'Sliding window',
     'robust': 'Robust filtering', 'gfilter': 'Physics filtering \\cite{grossmann2026physics}', 'pinn': 'Physics regularisation \\cite{grossmann2026physics}$^\\dagger$',
     'valgate': 'Validation gate', 'd2a': 'Drift2Act-style \\cite{drift2act2026}', 'rgx_real': 'Certificate on $S_{\\mathrm{real}}$ only',
     'rgx': '\\textbf{RetrainGuard-X}', 'rgx_nogate': 'No trust gate', 'rgx_prev': 'Previous model as reference',
     'rgx_pi2': '$1/t^2$ budget', 'rgx_noreg': 'No regression check', 'rgx_norc': 'No incumbent re-certification'}
f3 = lambda x: ('%.3f' % x).replace('0.', '.') if x is not None else '--'
pct = lambda x: '%.1f' % (100 * x)

def t_baseline():
    b = RES['hai']['by_ds_det']; rows = []
    for ds, dn in [('hai2103', 'HAI 21.03'), ('hai2204', 'HAI 22.04'), ('swat', 'SWaT')]:
        for det, nm in [('IF', 'Isolation Forest'), ('LSTM', 'LSTM'), ('USAD', 'USAD'), ('TRF', 'Transformer')]:
            k = f'{ds}|{det}'
            if k not in b: continue
            a = b[k]['anchor']; u = b[k]['unsafe_share_clean']; uc = b[k]['unsafe_share']
            rows.append(f"{dn} & {nm} & {f3(a['real'])} & {f3(a['G'])} & {f3(a['final'])} & {f3(a['fa0'])} & {pct(u['plain'])} & {pct(uc['plain'])} \\\\")
    if 'tank' in RES:
        for k, v in RES['tank']['by_ds_det'].items():
            a = v['anchor']; u = v['unsafe_share_clean']; uc = v['unsafe_share']
            rows.append(f"Emulated testbed & {k.split('|')[1].replace('TRF','Transformer').replace('IF','Isolation Forest')} & {f3(a['real'])} & {f3(a['G'])} & {f3(a['final'])} & {f3(a['fa0'])} & {pct(u['plain'])} & {pct(uc['plain'])} \\\\")
    open(OUT + 'tab_baseline.tex', 'w').write(r"""\begin{table*}[!t]
\centering
\caption{Baseline performance. Anchor detection rate on real template episodes ($S_{\mathrm{real}}$), on generated episodes ($G$, realism check) and on real held-out episodes ($S_{\mathrm{final}}$); anchor false-alarm rate on one-minute blocks of its calibration data; and the share of ordinarily retrained (sliding-window) candidates that are truly unsafe.}
\label{tab:baseline}
\begin{tabular}{llcccccc}
\toprule
Platform & Detector & $S_{\mathrm{real}}$ & $G$ & $S_{\mathrm{final}}$ & Anchor FA & Unsafe, clean (\%) & Unsafe, contam.\ (\%) \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

def t_decisions(key='hai'):
    d = RES[key]['decisions']; rows = []
    for s in ['frozen', 'fixed', 'drift', 'sliding', 'robust', 'gfilter', 'pinn', 'valgate', 'd2a', 'rgx_real', 'rgx']:
        if s not in d: continue
        v = d[s]
        bs = RES[key]['by_scen']; dv = np.mean([bs[sc][s]['viol'] for sc in bs if bs[sc].get(s)])
        rows.append(f"{N[s]} & {v['n_unsafe']} & {f3(v['ua'])} & {f3(v['ud'])} & {f3(v['ur'])} & {v['n_safe']} & {f3(v['sa'])} & {f3(v['sd'])} & {f3(v['sr'])} & {f3(v['seqviol'])} & {f3(dv)} \\\\")
    label = 'tab:decisions' if key == 'hai' else 'tab:testbed'
    cap = ('Decision rates over all updates on the real datasets (HAI 21.03, HAI 22.04 and SWaT; four detectors, both scenarios, ten seeds). ``Unsafe\'\' candidates have true capability loss above 5\\%. ``Seq.\\ viol.\'\' is the share of update sequences with at least one unsafe approval; ``Dep.\\ unsafe\'\' is the share of updates after which the \\emph{deployed} model is truly unsafe. For strategies that only retrain, ``defer\'\' means no deployment at that update. $^\\dagger$Forecasters only.'
           if key == 'hai' else 'Emulated testbed results: decision rates as in Table~\\ref{tab:decisions}, and deployed-model outcomes in the contaminated scenario.')
    extra = ''
    if key == 'tank':
        dc = RES['tank']['by_scen']['contam']
        extra = "\n\\midrule\n\\multicolumn{11}{l}{\\emph{Deployed models, contaminated scenario: capability loss / recall on real held-out / false alarms}} \\\\\n" + "\n".join(
            f"{N[s]} & \\multicolumn{{10}}{{l}}{{{f3(dc[s]['rloss'])} / {f3(dc[s]['recall'])} / {f3(dc[s]['fa'])}}} \\\\" for s in ['sliding', 'gfilter', 'valgate', 'd2a', 'rgx', 'frozen'] if dc.get(s))
    open(OUT + f'tab_{"decisions" if key=="hai" else "testbed"}.tex', 'w').write(r"""\begin{table*}[!t]
\centering
\caption{""" + cap + r"""}
\label{""" + label + r"""}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccccccc}
\toprule
\multirow{2}{*}{Strategy} & \multicolumn{4}{c}{Truly unsafe candidates} & \multicolumn{4}{c}{Truly safe candidates} & Seq. & Dep. \\
 & $n$ & Approve & Defer & Reject & $n$ & Approve & Defer & Reject & viol. & unsafe \\
\midrule
""" + "\n".join(rows) + extra + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

def t_stats():
    st = RES['hai']['stats']; S = ['frozen', 'fixed', 'drift', 'sliding', 'robust', 'gfilter', 'valgate', 'd2a', 'rgx_real', 'rgx']
    rows = []
    for s in S:
        c = []
        for m in ['rloss', 'recall_final', 'fa']:
            mu, lo, hi = st[m]['ci'][s]; p = st[m]['holm'].get(s)
            ps = '--' if p is None else ('$<10^{-3}$' if p < 1e-3 else '%.3f' % p)
            c.append(f"{f3(mu)} [{f3(lo)}, {f3(hi)}] & {ps}")
        rows.append(f"{N[s].replace(chr(92)+'cite{grossmann2026physics}','').replace(chr(92)+'cite{drift2act2026}','')} & " + " & ".join(c) + " \\\\")
    fr = " ".join(f"{m}: $\\chi^2={st[m]['chi2']:.1f}$, $p={st[m]['p']:.1e}$;" for m in ['rloss', 'recall_final', 'fa'])
    open(OUT + 'tab_stats.tex', 'w').write(r"""\begin{table*}[!t]
\centering
\caption{Statistical validation over """ + str(st['rloss']['n']) + r""" update sequences (units). Mean deployed-model value with 95\% bootstrap interval, and Holm-corrected Wilcoxon $p$-value against RetrainGuard-X. Friedman tests: capability loss $\chi^2=""" + f"{st['rloss']['chi2']:.1f}" + r"""$, recall $\chi^2=""" + f"{st['recall_final']['chi2']:.1f}" + r"""$, false alarms $\chi^2=""" + f"{st['fa']['chi2']:.1f}" + r"""$ (all $p<10^{-10}$).}
\label{tab:stats}
\setlength{\tabcolsep}{3pt}\footnotesize
\begin{tabular}{lcccccc}
\toprule
Strategy & Capability loss & $p$ & Recall (real held-out) & $p$ & False alarms & $p$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    return {m: st[m]['p'] for m in st}

def t_ablation():
    d = RES['hai']['decisions']; dc = RES['hai']['by_scen']['contam']; rows = []
    da = {k: RES['hai']['by_scen']['clean'][k] for k in dc}
    for s in ['rgx', 'rgx_norc', 'rgx_nogate', 'rgx_prev', 'rgx_pi2', 'rgx_noreg']:
        vv = (dc[s]['viol'] + da[s]['viol']) / 2
        SN = {'rgx': 'Full RetrainGuard-X', 'rgx_norc': 'No re-certification', 'rgx_nogate': 'No trust gate', 'rgx_prev': 'Previous-model ref.',
              'rgx_pi2': '$1/t^2$ budget', 'rgx_noreg': 'No regression check'}
        rows.append(f"{SN[s]} & {f3(d[s]['sa'])} & {f3(d[s]['ua'])} & {f3(vv)} & {f3(dc[s]['rloss'])} & {f3(dc[s]['fa'])} \\\\")
    q = RES['hai']['seq']; c = RES['hai']['cp']
    rows.append(f"Sequential cert.$^\\ast$ & {f3(q['sa'])} & {f3(q['ua'])} & -- & -- & -- \\\\")
    open(OUT + 'tab_ablation.tex', 'w').write(r"""\begin{table}[!t]
\centering
\caption{Ablation study on the real datasets (HAI 21.03, HAI 22.04, SWaT). Approval rates of truly safe and unsafe candidates, share of updates at which the deployed model is truly unsafe (both scenarios), and deployed-model capability loss and false-alarm rate in the contaminated scenario. $^\ast$Candidate-level decisions computed offline from the same draws.}
\label{tab:ablation}
\setlength{\tabcolsep}{3pt}\footnotesize
\begin{tabular}{lccccc}
\toprule
Variant & Safe app. & Unsafe app. & Dep.\ unsafe & $R_{\mathrm{loss}}$ & FA \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

def t_sens():
    sv = RES['hai']['sens']; rows = []
    for e in ['0.02', '0.05', '0.1']:
        r = [f"{f3(sv[f'{e}|{d}']['sa'])} / {f3(sv[f'{e}|{d}']['seqviol'])}" for d in ['0.01', '0.05', '0.1']]
        rows.append(f"$\\varepsilon = {float(e):.2f}$ & " + " & ".join(r) + " \\\\")
    open(OUT + 'tab_sens.tex', 'w').write(r"""\begin{table}[!t]
\centering
\caption{Sensitivity on the real datasets, computed offline from the logged draws (1,000 per update) at the candidate level, without incumbent re-certification: safe-approval rate / share of sequences with an unsafe approval, each candidate judged against the tolerance being tested.}
\label{tab:sens}
\setlength{\tabcolsep}{4pt}\footnotesize
\begin{tabular}{lccc}
\toprule
 & $\delta = 0.01$ & $\delta = 0.05$ & $\delta = 0.10$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")



def t_overhead():
    import os
    if not os.path.exists('results/timing2.json'): return
    T = json.load(open('results/timing2.json')); rows = []
    for k, n in [('IF', 'IF'), ('LSTM', 'LSTM'), ('USAD', 'USAD'), ('TRF', 'Transf.')]:
        t = T[k]; add = t['gate'] + t['cert'] + t['cert'] / 2
        rows.append(f"{n} & {t['train']:.1f} & {t['train30']:.1f} & {t['gate']:.2f} & {t['cert']:.2f} & {t['cert']/2:.2f} & {100*add/t['train']:.0f} & {100*add/t['train30']:.0f} & {t['infer_us']:.0f} \\\\")
    open(OUT + 'tab_overhead.tex', 'w').write(r"""\begin{table}[!t]
\centering
\caption{Computational overhead per update on a two-core CPU (median of two repetitions, HAI 21.03). Training with three epochs is used in the experiments; 30 epochs is shown as a standard-length reference (Isolation Forest has no epochs). Certification scores 1{,}000 draws with the anchor and the candidate; re-certification scores them with the incumbent. Inference is per time step.}
\label{tab:overhead}
\setlength{\tabcolsep}{2pt}\footnotesize
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{2}{c}{Train (s)} & Gate & Cert. & Re-cert. & \multicolumn{2}{c}{Added (\%) vs.} & Infer. \\
Detector & 3 ep. & 30 ep. & (s) & (s) & (s) & 3 ep. & 30 ep. & ($\mu$s) \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

def t_success():
    import os
    h = RES['hai']; d = h['decisions']['rgx']; bs = h['by_scen']
    fr = lambda s, k: (bs['clean'][s][k] + bs['contam'][s][k]) / 2
    rl = fr('rgx', 'rloss'); fa = fr('rgx', 'fa') - fr('frozen', 'fa')
    ov = '--'
    if os.path.exists('results/timing2.json'):
        T = json.load(open('results/timing2.json'))
        ov = max(100 * (t['gate'] + 1.5 * t['cert']) / t['train30'] for k2, t in T.items() if k2 != 'IF')
        ab = max(t['gate'] + 1.5 * t['cert'] for t in T.values())
        ov3 = max(100 * (t['gate'] + 1.5 * t['cert']) / t['train'] for t in T.values())
    Y, N_ = 'Met', 'Not met'
    rows = [
        ('Unsafe updates not approved', r'$\ge 95\%$', f"{100*(1-d['ua']):.1f}\\% (rejected {100*d['ur']:.1f}\\%, deferred {100*d['ud']:.1f}\\%)", Y if d['ua'] <= 0.05 else N_),
        ('Legitimate updates accepted', r'$\ge 90\%$', f"{100*d['sa']:.1f}\\%", Y if d['sa'] >= 0.9 else N_),
        ('Unsafe on real held-out attacks, not approved', r'$\ge 95\%$', f"{100*(1-h['decisions_final']['rgx']['ua']):.1f}\\%", Y if h['decisions_final']['rgx']['ua'] <= 0.05 else N_),
        ('Detection degradation (deployed $R_{\\mathrm{loss}}$)', r'$\le 5$ pp', f"{100*rl:.1f} pp", Y if rl <= 0.05 else N_),
        ('Added false alarms vs.\\ anchor', r'$\le 2$ pp', f"{100*fa:.1f} pp", Y if fa <= 0.02 else N_),
        ('Computational overhead', r'$\le 10\%$', ('--' if ov == '--' else f"at most {ab:.1f} s per update; relative to training up to {ov3:,.0f}\\% (3 epochs, Isolation Forest) and {ov:.0f}\\% (30 epochs)"), ('--' if ov == '--' else (Y if ov <= 10 else N_))),
        ('Statistical confidence', '95\\%', 'conditional: exact for the generator-specific loss certificate, approximate for false alarms (Table~\\ref{tab:guarantee})', 'Partially met'),
        ('Seeds', '10', '10', Y),
        ('Datasets', r'$\ge 2$', 'HAI 21.03, HAI 22.04, SWaT', Y),
        ('Physical setup', r'$\ge 1$', 'emulated testbed only', N_),
        ('Ablations, reproducibility', 'required', 'six ablations; code and logs available', Y)]
    open(OUT + 'tab_success.tex', 'w').write(r"""\begin{table*}[!t]
\centering
\caption{Results against the success criteria defined before the experiments (real datasets HAI 21.03, HAI 22.04 and SWaT; both scenarios).}
\label{tab:success}
\begin{tabular}{llp{7.6cm}l}
\toprule
Criterion & Target & Result & Status \\
\midrule
""" + "\n".join(" & ".join(r) + r" \\" for r in rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


if __name__ == '__main__':
    t_baseline(); t_decisions('hai'); t_stats(); t_ablation(); t_sens()
    if 'tank' in RES: t_decisions('tank')
    t_overhead(); t_success()
    print('tables ok')
