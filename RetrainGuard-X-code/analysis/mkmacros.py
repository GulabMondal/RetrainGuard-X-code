"""Write every number quoted in the text as a LaTeX macro, straight from results2.json and timing2.json."""
import json, os, numpy as np
RES = json.load(open('results/results2.json'))
TIM = json.load(open('results/timing2.json')) if os.path.exists('results/timing2.json') else {}
NM = {'frozen': 'Frozen', 'fixed': 'Fixed', 'drift': 'Drift', 'sliding': 'Sliding', 'robust': 'Robust', 'gfilter': 'Gfilter',
      'pinn': 'Pinn', 'valgate': 'Valgate', 'd2a': 'Dta', 'rgx_real': 'Rgxreal', 'rgx': 'Rgx', 'rgx_norc': 'Norc',
      'rgx_nogate': 'Nogate', 'rgx_prev': 'Prev', 'rgx_pi2': 'Pitwo', 'rgx_noreg': 'Noreg'}
L = []
def m(name, val): L.append('\\newcommand{\\%s}{%s}' % (name, val))
P = lambda x: '%.1f' % (100 * x)
F = lambda x: '%.2f' % x
for key, pre in [('hai', ''), ('tank', 'T')]:
    if key not in RES: continue
    R = RES[key]; d = R['decisions']; bs = R['by_scen']
    m(pre + 'nRec', R['n']); m(pre + 'nUnits', R['stats']['rloss']['n'] if 'stats' in R else 0)
    for s, n in NM.items():
        if s in d:
            v = d[s]
            for k in ['ua', 'ud', 'ur', 'sa', 'sd', 'sr', 'seqviol']: m(pre + k.replace('seqviol', 'sv') + n, P(v[k]))
            m(pre + 'nu' + n, v['n_unsafe']); m(pre + 'ns' + n, v['n_safe'])
        if bs['clean'].get(s):
            c, x = bs['clean'][s], bs['contam'][s]
            m(pre + 'dv' + n, P((c['viol'] + x['viol']) / 2))
            m(pre + 'rlN' + n, P(c['rloss'])); m(pre + 'rlC' + n, P(x['rloss']))
            m(pre + 'recN' + n, F(c['recall'])); m(pre + 'recC' + n, F(x['recall']))
            m(pre + 'faN' + n, P(c['fa'])); m(pre + 'faC' + n, P(x['fa'])); m(pre + 'rev' + n, P((c['revert'] + x['revert']) / 2))
    if bs['clean'].get('rgx'):
        fr = lambda s2, k: (bs['clean'][s2][k] + bs['contam'][s2][k]) / 2
        m(pre + 'faAdd', '%.1f' % (100 * (fr('rgx', 'fa') - fr('frozen', 'fa'))))
        m(pre + 'recDelta', '%+.1f' % (100 * (fr('rgx', 'recall') - fr('frozen', 'recall'))))
        m(pre + 'notApprove', P(1 - d['rgx']['ua']))
    bd = R['by_ds_det']
    m(pre + 'unsafeClean', P(np.mean([v['unsafe_share_clean']['plain'] for v in bd.values()])))
    m(pre + 'unsafeContam', P(np.mean([v['unsafe_share']['plain'] for v in bd.values()])))
    m(pre + 'anchorFA', P(np.mean([v['anchor']['fa0'] for v in bd.values()])))
    m(pre + 'TdataClean', F(np.mean([v['T_clean'] for v in bd.values()])))
    if all(v['T_contam'] is not None for v in bd.values()): m(pre + 'TdataContam', F(np.mean([v['T_contam'] for v in bd.values()])))
    if 'seq' in R:
        m(pre + 'seqSa', P(R['seq']['sa'])); m(pre + 'seqUa', P(R['seq']['ua'])); m(pre + 'seqDraws', '%.0f' % R['seq']['draws'])
        m(pre + 'cpSa', P(R['cp']['sa']))
    if 'decisions_final' in R and 'rgx' in R['decisions_final']:
        df = R['decisions_final']
        for s in ['rgx', 'valgate', 'd2a', 'sliding']: m(pre + 'fua' + NM[s], P(df[s]['ua'])); m(pre + 'fnu' + NM[s], df[s]['n_unsafe'])
for k, n in [('IF', 'If'), ('LSTM', 'Lstm'), ('USAD', 'Usad'), ('TRF', 'Trf')]:
    if k in TIM:
        t = TIM[k]; m('tTrain' + n, '%.1f' % t['train']); m('tGate' + n, '%.2f' % t['gate']); m('tCert' + n, '%.2f' % t['cert'])
        m('tOver' + n, P((t['gate'] + t['cert'] + t.get('recert', t['cert'] / 2)) / t['train']))
open('paper/numbers.tex', 'w').write('\n'.join(L) + '\n'); print(len(L), 'macros')

# ---- extra macros (v3): real-criterion ablations, blocking reasons, per-combination ranges, clearly safe, event metrics
import glob
from scipy.stats import beta as _b
L2 = []
def m2(n, v): L2.append('\\newcommand{\\%s}{%s}' % (n, v))
RR = [json.loads(l) for f in glob.glob('logs/main/*.jsonl') for l in open(f)]
REAL = [r for r in RR if r['ds'] != 'tank']
def fin_ua(s):
    u = [r for r in REAL if r['gt'][r['cand'][s]]['rloss_final'] > 0.05]
    return 100 * np.mean([r['dec'][s] == 'approve' for r in u]), len(u)
for s in ['rgx', 'rgx_noreg', 'valgate', 'd2a']:
    v, n = fin_ua(s); m2('fin' + NM[s], '%.1f' % v); m2('finN' + NM[s], n)
ucb = lambda b, n, g: 1 if b >= n else _b.ppf(1 - g, b + 1, n - b)
c = dict(loss=0, fa=0, both=0, reg=0, gate=0)
for r in REAL:
    if r['gt']['gated']['unsafe'] or r['dec']['rgx'] == 'approve': continue
    if r['T_data'] < 0.5: c['gate'] += 1; continue
    if r['raw']['reg']['gated'] > 2: c['reg'] += 1; continue
    nb = len(r['raw']['loss_gated']); b = r['raw']['loss_gated'].count('1'); fb, fn = r['raw']['fa_gated']; g = 0.05 / 32
    Lf, Ff = ucb(b, nb, g) > 0.05, ucb(fb, fn, g) > r['phi']
    c['both' if Lf and Ff else 'loss' if Lf else 'fa' if Ff else 'other'] = c.get('both' if Lf and Ff else 'loss' if Lf else 'fa' if Ff else 'other', 0) + 1
for k, v in c.items(): m2('blk' + k.capitalize(), v)
m2('blkTotal', sum(c.values())); m2('blkLossAll', c['loss'] + c['both'])
bd = RES['hai']['by_ds_det']
for s, n in [('valgate', 'Valgate'), ('d2a', 'Dta')]:
    v = [x['dep_contam'][s]['viol'] for x in bd.values()]; m2('min' + n, '%.0f' % (100 * min(v))); m2('max' + n, '%.0f' % (100 * max(v)))
sa = {k: x['dec']['rgx']['sa'] for k, x in bd.items()}
m2('saMin', '%.0f' % (100 * min(sa.values()))); m2('saMax', '%.0f' % (100 * max(sa.values())))
m2('saMaxWhich', max(sa, key=sa.get).replace('hai2103|', 'HAI 21.03 ').replace('hai2204|', 'HAI 22.04 ').replace('swat|', 'SWaT ').replace('TRF', 'Transformer'))
m2('saMinWhich', min(sa, key=sa.get).replace('hai2103|', 'HAI 21.03 ').replace('hai2204|', 'HAI 22.04 ').replace('swat|', 'SWaT ').replace('TRF', 'Transformer').replace('IF', 'Isolation Forest'))
for ds, n in [('hai2103', 'Ha'), ('hai2204', 'Hb'), ('swat', 'Sw')]:
    rr = [r for r in REAL if r['ds'] == ds]
    if rr:
        m2('dv' + n, '%.1f' % (100 * np.mean([r['dep']['rgx']['rloss'] > 0.05 for r in rr])))
        m2('dvSl' + n, '%.1f' % (100 * np.mean([r['dep']['sliding']['rloss'] > 0.05 for r in rr])))
        m2('sa' + n, '%.1f' % (100 * np.mean([r['dec']['rgx'] == 'approve' for r in rr if not r['gt']['gated']['unsafe']])))
import os
if os.path.exists('results/results3.json'):
    R3 = json.load(open('results/results3.json'))
    m2('clearN', R3['clear']['n25']); m2('clearSa', '%.1f' % (100 * R3['clear']['sa25']))
    for s, n in [('frozen', 'Frozen'), ('sliding', 'Sliding'), ('valgate', 'Valgate'), ('d2a', 'Dta'), ('rgx', 'Rgx'), ('gfilter', 'Gfilter')]:
        e = R3['event'][s]; m2('evP' + n, '%.2f' % e['prec']); m2('evA' + n, '%.2f' % e['auprc']); m2('evD' + n, '%.0f' % e['delay'])
open('paper/numbers.tex', 'a').write('\n'.join(L2) + '\n'); print(len(L2), 'extra macros')
L3 = []
bs = RES['hai']['by_scen']
for s, n in [('rgx', 'Rgx'), ('rgx_norc', 'Norc'), ('valgate', 'Valgate'), ('d2a', 'Dta'), ('sliding', 'Sliding')]:
    L3.append('\\newcommand{\\seqd%s}{%.1f}' % (n, 50 * (bs['clean'][s]['seqviol_dep'] + bs['contam'][s]['seqviol_dep'])))
nb = sum(1 for r in REAL if r['gt']['gated']['unsafe'] and r['dec']['rgx'] == 'approve')
nbs = sum(1 for r in REAL if r['gt']['gated']['unsafe'] and r['dec']['rgx'] == 'approve' and r['ds'] == 'swat' and r['t'] == 0)
L3 += ['\\newcommand{\\nBad}{%d}' % nb, '\\newcommand{\\nBadSw}{%d}' % nbs]
open('paper/numbers.tex', 'a').write('\n'.join(L3) + '\n')
L4 = []
if os.path.exists('results/results4.json'):
    R4 = json.load(open('results/results4.json'))
    def m4(n, v): L4.append('\\newcommand{\\%s}{%s}' % (n, v))
    tc = R4['threeway_counts']; m4('twSafe', tc['safe']); m4('twUnsafe', tc['unsafe']); m4('twInc', tc['inconclusive'])
    tw = R4['threeway']['rgx']
    m4('rgxAppSafe', tw.get('safe|approve', 0)); m4('rgxAppInc', tw.get('inconclusive|approve', 0)); m4('rgxAppUns', tw.get('unsafe|approve', 0))
    for s, n in [('valgate', 'Valgate'), ('d2a', 'Dta')]:
        m4('appUns' + n, R4['threeway'][s].get('unsafe|approve', 0))
    E = R4['epoch']
    for s, n in [('rgx', 'Rgx'), ('rgx_norc', 'Norc'), ('valgate', 'Valgate'), ('d2a', 'Dta'), ('sliding', 'Sliding')]:
        for k, kk in [('app_gen', 'Ag'), ('app_unsafe_sure', 'As'), ('dep_gen', 'Dg'), ('dep_real', 'Dr'), ('dep_fa', 'Df')]:
            d = E[s][k]; m4('ep' + kk + n, '%.1f' % (100 * d['p'])); m4('ep' + kk + 'Lo' + n, '%.1f' % (100 * d['lo'])); m4('ep' + kk + 'Hi' + n, '%.1f' % (100 * d['hi']))
    m4('nSeq', E['rgx']['app_gen']['n'])
    O = R4['operational']
    for s, n in [('rgx', 'Rgx'), ('valgate', 'Valgate'), ('sliding', 'Sliding')]:
        o = O[s]; m4('opSeq' + n, '%.0f' % (100 * o['seq_with_update'])); m4('opShare' + n, '%.0f' % (100 * o['share_updated']))
        m4('opAge' + n, '%.1f' % o['staleness_mean']); m4('opDfa' + n, '%.1f' % (100 * o['dfa_when_updated'])); m4('opDrec' + n, '%.1f' % (100 * o['drec_when_updated']))
        m4('opN' + n, o['n_updated'])
    m4('opAgeFrozen', '%.1f' % O['frozen']['staleness_mean'])
    F = R4['fa_criterion']
    for s, n in [('rgx', 'Rgx'), ('valgate', 'Valgate'), ('sliding', 'Sliding'), ('frozen', 'Frozen'), ('d2a', 'Dta')]:
        m4('faV' + n, '%.1f' % (100 * F[s]['fa_viol']))
    T4 = R4['transfer']
    good = [k for k, v in T4.items() if v['rho'] > 0.85]; m4('trGood', len(good))
    m4('trRhoMin', '%.2f' % min(v['rho'] for v in T4.values())); m4('trRhoMax', '%.2f' % max(v['rho'] for v in T4.values()))
    m4('trGSRUmax', '%.1f' % (100 * max(v['gen_safe_real_unsafe'] for v in T4.values())))
    m4('trCondHigher', sum(v['cond_gen'] >= v['cond_real'] for v in T4.values()))
open('paper/numbers.tex', 'a').write('\n'.join(L4) + '\n')
L5 = []
if os.path.exists('results/results5.json'):
    R5 = json.load(open('results/results5.json'))
    g = R5.get('gt2000')
    if g:
        txt = (f"Re-evaluating {g['n']} updates (LSTM on HAI 21.03 and SWaT, seeds 0--4) with 2{{,}}000 evaluation draws changed the binary label of "
               f"{g['flips']} candidate ({100*g['agree_binary']:.1f}\\% agreement) and reduced inconclusive labels from {g['three300'].get('inconclusive', 0)} to {g['three2000'].get('inconclusive', 0)}. "
               f"The {g['ua_supported2000']} unsafe approvals in this subset, all at the first SWaT update, remain supported unsafe with 2{{,}}000 draws, "
               f"so they reflect the difference between the certification and evaluation distributions and not sampling error.")
        L5.append('\\newcommand{\\GTtwoText}{%s}' % txt)
open('paper/numbers.tex', 'a').write('\n'.join(L5) + '\n')
