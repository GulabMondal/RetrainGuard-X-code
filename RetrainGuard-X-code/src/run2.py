import numpy as np, json, sys, time
from rgx2 import *

DS, DET, SEEDS = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(',')]
import os
EP, TAG = int(os.environ.get('EPOCHS', '3')), os.environ.get('TAG', '')
ODIR = 'logs/' + (TAG if TAG else 'main')
os.makedirs(ODIR, exist_ok=True)
OUT = open(f'{ODIR}/{DS}_{DET}_{sys.argv[3].replace(",", "-")}.jsonl', 'w')
T, EPS, DELTA, N_DRAW, N_CERT, N_EVAL = 8, 0.05, 0.05, 1000, 1000, int(os.environ.get('NEVAL', '300'))
TAU_LOW, R_REAL, VFRAC, POISON_FROM = 0.5, 2, 0.4, 2
SCEN = {'clean': None, 'contam': (0.45, 0.15)}
FORECAST = DET in ('LSTM', 'TRF')

DATA = load(DS)
MB = MassBalance(DATA['cols'], DATA['anchor'][:len(DATA['anchor']) // 2], DATA['anchor'][len(DATA['anchor']) // 2:]) if DS == 'swat' else None
A, U = DATA['anchor'], DATA['upd']; WIN = len(U) // T
S_REAL, S_FIN, S_FIN2 = ep_list(DATA['real']), ep_list(DATA['final']), ep_list(DATA['final2'])
TPL, DUR = templates(S_REAL)
h = len(A) // 2
_d = np.diff(A[:h], axis=0); _C = np.abs(np.nan_to_num(np.corrcoef((_d / (_d.std(0) + 1e-6)).T))); np.fill_diagonal(_C, 0)
ZIDX = list(np.argsort(-_C.mean(1))[:5])
if DS == 'tank': ZIDX = [list(DATA['cols']).index('LIT_ref')]
GATE = Gate(A[:h], A[h:], ZIDX)

def run_seq(seed, scen):
    rng = np.random.default_rng(1000 * seed + list(SCEN).index(scen) + (0 if DS == 'hai2103' else 500))
    M0 = Det(DET, seed, epochs=EP).fit(A)
    phi = block_fa(M0, A[int(len(A) * 0.8):]).mean() + 0.02
    # feasibility rule: held-out share large enough that V_t has >= 1.5x the blocks the FA certificate needs at zero alarms
    nmin = int(np.ceil(np.log(DELTA / (4 * T)) / np.log(1 - phi))); VF = float(min(0.7, max(VFRAC, 1.5 * nmin * 6 / WIN)))
    r0, f0 = detect_real(M0, S_REAL), detect_real(M0, S_FIN); EV0 = event_metrics(M0, DATA['final'])
    f20 = detect_real(M0, S_FIN2) if S_FIN2 else np.zeros(0, bool)
    miss_tau = (~r0).mean() + EPS                        # Drift2Act-adapted risk threshold
    S = ['frozen', 'fixed', 'drift', 'sliding', 'robust', 'gfilter', 'pinn', 'valgate', 'd2a', 'rgx_real', 'rgx',
         'rgx_nogate', 'rgx_prev', 'rgx_pi2', 'rgx_noreg', 'rgx_norc']
    if not FORECAST: S.remove('pinn')
    if MB is not None: S.append('gfilter_mb')
    dep = {k: M0 for k in S}
    hist = [A[-WIN:]]; hmask = [GATE.trusted(A[-WIN:])]
    for t in range(T):
        Wc = U[t * WIN:(t + 1) * WIN]
        Wd = Wc if (SCEN[scen] is None or t < POISON_FROM) else contaminate(Wc, rng, TPL, *SCEN[scen], protect=(ZIDX if DS == 'tank' else None))
        nxt = U[(t + 1) * WIN:(t + 2) * WIN] if t < T - 1 else Wc[int(WIN * (1 - VF)):]
        cutV = int(WIN * (1 - VF))
        trust = GATE.trusted(Wd); T_data = float(trust.mean())
        X = np.concatenate([hist[-1], Wd[:cutV]]); mG = np.concatenate([hmask[-1], trust[:cutV]])
        mP = GATE.phys_ok(X)
        s0 = M0.score(X); mR = s0 <= np.quantile(s0, 0.95)
        V_all, V_tr = Wd[cutV:], Wd[cutV:][trust[cutV:]]
        hist.append(Wd); hmask.append(trust)
        sd = seed * 100 + t + 1
        C = {'plain': Det(DET, sd, epochs=EP).fit(X), 'gated': Det(DET, sd, epochs=EP).fit(X, mG), 'robust': Det(DET, sd, epochs=EP).fit(X, mR),
             'gfilter': Det(DET, sd, epochs=EP).fit(X, mP)}
        if FORECAST: C['pinn'] = Det(DET, sd, epochs=EP, pinn=GATE).fit(X)
        if MB is not None: C['gfilter_mb'] = Det(DET, sd, epochs=EP).fit(X, MB.ok(X))
        ev = draw_pair(np.random.default_rng(10 ** 6 + 1000 * seed + t + (0 if DS == 'hai2103' else 777)), N_EVAL, Wc[cutV:], TPL, DUR)
        cert = draw_pair(rng, N_DRAW, V_tr if len(V_tr) > 200 else V_all, TPL, DUR)
        cache = {}
        def ev_of(m):
            if id(m) not in cache:
                dm = det_vec(m, ev); sf = detect_real(m, S_FIN); sf2 = detect_real(m, S_FIN2) if S_FIN2 else np.zeros(0, bool)
                cache[id(m)] = dict(_d=dm, rloss=float((d0e & ~dm).mean()), dmiss=float((~dm).mean() - (~d0e).mean()),
                                    recall_final=float(sf.mean()), rloss_final=float((f0 & ~sf).mean()),
                                    recall_final2=float(sf2.mean()) if len(sf2) else None,
                                    rloss_final2=float((f20 & ~sf2).mean()) if len(sf2) else None,
                                    fa=float(block_fa(m, nxt).mean()), fbits=''.join('1' if b else '0' for b in sf),
                                    ev=event_metrics(m, DATA['final']))
            return cache[id(m)]
        d0e = det_vec(M0, ev); cache[id(M0)] = None; cache.pop(id(M0))
        gt = {k: {kk: v for kk, v in ev_of(m).items() if kk != '_d'} | {'unsafe': ev_of(m)['rloss'] > EPS} for k, m in C.items()}
        d0c = det_vec(M0, cert); cv = {k: det_vec(C[k], cert) for k in ['plain', 'gated']}
        ccache = {id(C[k]): cv[k] for k in cv}
        reg = {k: int((r0 & ~detect_real(m, S_REAL)).sum()) for k, m in C.items()}
        fa_g = block_fa(C['gated'], V_tr); fa_p = block_fa(C['plain'], V_all)
        raw = dict(loss_gated=''.join('1' if v else '0' for v in (d0c & ~cv['gated'])),
                   loss_plain=''.join('1' if v else '0' for v in (d0c & ~cv['plain'])),
                   miss_plain=''.join('1' if v else '0' for v in ~cv['plain']),
                   fa_gated=[int(fa_g.sum()), len(fa_g)], fa_plain=[int(fa_p.sum()), len(fa_p)], reg=reg)
        dt = DELTA / (4 * T); dt2 = DELTA / (2 * T); dpi = 6 * DELTA / (np.pi ** 2 * (t + 1) ** 2) / 4
        def cert_dec(cand, loss_bits, d, gate=True, use_reg=True, fa=None):
            if gate and T_data < TAU_LOW: return 'reject'
            if use_reg and reg[cand] > R_REAL: return 'defer'
            b = int(loss_bits[:N_CERT].sum()); fb = fa if fa is not None else fa_g
            Fu = cp_ucb(int(fb.sum()), len(fb), d)
            if cp_lcb(b, N_CERT, d) > EPS: return 'reject'
            if cp_ucb(b, N_CERT, d) <= EPS and Fu <= phi: return 'approve'
            return 'defer'
        dec = {}
        dec['rgx'] = cert_dec('gated', d0c & ~cv['gated'], dt)
        dec['rgx_nogate'] = cert_dec('plain', d0c & ~cv['plain'], dt, gate=False, fa=fa_p)
        dec['rgx_pi2'] = cert_dec('gated', d0c & ~cv['gated'], dpi)
        dec['rgx_noreg'] = cert_dec('gated', d0c & ~cv['gated'], dt, use_reg=False)
        dec['rgx_norc'] = cert_dec('gated', d0c & ~cv['gated'], dt2)
        # incumbent re-certification: a retained non-anchor model must again pass loss and FA certificates on the fresh draws
        rev, inc_raw = {}, {}
        for k, d in [('rgx', dt), ('rgx_nogate', dt), ('rgx_pi2', dpi), ('rgx_noreg', dt)]:
            if dec[k] == 'approve' or dep[k] is M0: continue
            if id(dep[k]) not in ccache: ccache[id(dep[k])] = det_vec(dep[k], cert)
            bi = d0c & ~ccache[id(dep[k])]; fi = block_fa(dep[k], V_tr if k != 'rgx_nogate' else V_all)
            ok = cp_ucb(int(bi[:N_CERT].sum()), N_CERT, d) <= EPS and cp_ucb(int(fi.sum()), len(fi), d) <= phi
            inc_raw[k] = [int(bi[:N_CERT].sum()), int(fi.sum()), len(fi)]
            if not ok: rev[k] = True
        dprev = d0c if dep["rgx_prev"] is M0 else ccache.setdefault(id(dep["rgx_prev"]), det_vec(dep["rgx_prev"], cert))
        dec['rgx_prev'] = cert_dec('gated', dprev & ~cv['gated'], dt2)
        br, nr = reg['gated'], len(S_REAL); Fu = cp_ucb(int(fa_g.sum()), len(fa_g), dt2)
        dec['rgx_real'] = ('reject' if T_data < TAU_LOW else 'reject' if cp_lcb(br, nr, dt2) > EPS else
                           'approve' if (cp_ucb(br, nr, dt2) <= EPS and Fu <= phi) else 'defer')
        dec['valgate'] = 'approve' if (reg['plain'] / nr <= EPS and fa_p.mean() <= phi) else 'reject'
        ok, _ = betting_upper_ok((~cv['plain']).astype(float), miss_tau, dt2)
        dec['d2a'] = 'approve' if ok else 'defer'
        dec['drift'] = 'approve' if block_fa(dep['drift'], Wd[:cutV]).mean() > 2 * phi else 'keep'
        dec['fixed'] = 'approve' if t % 2 == 1 else 'keep'
        for k in ['sliding', 'robust', 'gfilter', 'pinn', 'gfilter_mb']:
            if k in dep: dec[k] = 'approve'
        dec['frozen'] = 'keep'
        cand_of = {'frozen': None, 'fixed': 'plain', 'drift': 'plain', 'sliding': 'plain', 'robust': 'robust', 'gfilter': 'gfilter', 'gfilter_mb': 'gfilter_mb',
                   'pinn': 'pinn', 'valgate': 'plain', 'd2a': 'plain', 'rgx_real': 'gated', 'rgx': 'gated',
                   'rgx_nogate': 'plain', 'rgx_prev': 'gated', 'rgx_pi2': 'gated', 'rgx_noreg': 'gated', 'rgx_norc': 'gated'}
        cand_of = {k: v for k, v in cand_of.items() if k in dep}
        for k, d in dec.items():
            if d == 'approve': dep[k] = C[cand_of[k]]
            elif rev.get(k): dep[k] = M0
        dep_eval = {}
        for k, m in dep.items():
            if m is M0:
                dep_eval[k] = dict(rloss=0.0, recall_final=float(f0.mean()), rloss_final=0.0,
                                   recall_final2=float(f20.mean()) if len(f20) else None, fa=float(block_fa(M0, nxt).mean()),
                                   fbits=''.join('1' if b else '0' for b in f0), ev=EV0)
            else:
                e = ev_of(m); dep_eval[k] = {kk: e[kk] for kk in ['rloss', 'recall_final', 'rloss_final', 'recall_final2', 'fa', 'fbits', 'ev']}
        rec = dict(ds=DS, det=DET, seed=seed, vfrac=VF, ep0=getattr(M0, 'ep_used', EP), neval=N_EVAL, scen=scen, t=t, T_data=T_data, contaminated=bool(Wd is not Wc), phi=float(phi),
                   dec=dec, rev=rev, inc_raw=inc_raw, cand=cand_of, gt=gt, dep=dep_eval, raw=raw, m0_eval=float(d0e.mean()), m0_cert=float(d0c.mean()),
                   m0_real=float(r0.mean()), m0_final=float(f0.mean()), m0_final2=float(f20.mean()) if len(f20) else None,
                   nreal=len(S_REAL), nfinal=len(S_FIN), nfinal2=len(S_FIN2), miss_tau=float(miss_tau))
        OUT.write(json.dumps(rec) + '\n'); OUT.flush()

t0 = time.time()
print(DS, DET, 'dropped', DATA['dropped'], 'S_real', len(S_REAL), 'S_final', len(S_FIN), 'S_final2', len(S_FIN2), 'K', GATE.K, flush=True)
for seed in SEEDS:
    for scen in SCEN:
        run_seq(seed, scen); print(DS, DET, seed, scen, '%.0fs' % (time.time() - t0), flush=True)
