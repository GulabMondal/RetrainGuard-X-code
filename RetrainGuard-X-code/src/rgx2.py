"""RetrainGuard-X experiments, supervisor specification (HAI 21.03 and HAI 22.04).
Defensive evaluation only: adversarial influence is emulated offline by adding
low-amplitude copies of recorded attack effects to recorded normal windows."""
import numpy as np, warnings, torch, torch.nn as nn
from scipy.stats import beta
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
warnings.filterwarnings('ignore'); torch.set_num_threads(1)
PRE, POST, TOL, SMOOTH, W = 12, 12, 6, 3, 10

# ------------------------------------------------------------------ data
def load(ds):
    if ds == 'tank':
        D = dict(np.load('results/tank_10s.npz'))
        anchor, upd = D['anchor'], D['upd']
        real = [(D['real1_X'], D['real1_y']), (D['real2_X'], D['real2_y'])]
        final = [(D['fin1_X'], D['fin1_y']), (D['fin2_X'], D['fin2_y'])]; final2 = []
        nc = anchor.std(0) > 1e-6
        anchor, upd = anchor[:, nc], upd[:, nc]; D['cols'] = D['cols'][nc]
        real = [(X[:, nc], y) for X, y in real]; final = [(X[:, nc], y) for X, y in final]
    elif ds == 'hai2103':
        D = dict(np.load('data/hai2103_10s.npz'))
        anchor = D['train1_X']; upd = np.concatenate([D['train2_X'], D['train3_X']])
        real = [(D[f + '_X'], D[f + '_y']) for f in ['test1', 'test2']]
        final = [(D[f + '_X'], D[f + '_y']) for f in ['test3', 'test4', 'test5']]
        final2 = []
    elif ds == 'hai2204':
        D = dict(np.load('results/hai2204_10s.npz'))
        anchor = np.concatenate([D['train1_X'], D['train2_X']])
        upd = np.concatenate([D[f'train{i}_X'] for i in range(3, 7)])
        real = [(D[f + '_X'], D[f + '_y']) for f in ['test1', 'test2']]
        final = [(D[f + '_X'], D[f + '_y']) for f in ['test3', 'test4']]
        final2 = []   # HAI 23.05 excluded: anchor block false-alarm rate 0.39-0.46 on its normal periods (configuration changes)
    elif ds == 'swat':
        D = dict(np.load('data/swat/swat_10s.npz'))
        N = D['normal_X'][2160:]          # drop the first 6 h (start-up transient)
        anchor, upd = N[:17000], N[17000:]
        Xa, ya = D['attack_X'], D['attack_y']; h = len(Xa) // 2
        while ya[h]: h += 1                 # split between attacks
        real = [(Xa[:h], ya[:h])]; final = [(Xa[h:], ya[h:])]; final2 = []
        nc = anchor.std(0) > 1e-6
        anchor, upd = anchor[:, nc], upd[:, nc]; D['cols'] = D['cols'][nc]
        real = [(X[:, nc], y) for X, y in real]; final = [(X[:, nc], y) for X, y in final]
    cols = np.array(D['cols'])
    # configuration-change rule: drop channels whose update-era mean moves > 20 anchor SDs
    z = np.abs(upd.mean(0) - anchor.mean(0)) / (anchor.std(0) + 1e-3)
    keep = z <= 20
    sel = lambda X: X[:, keep]
    out = dict(anchor=sel(anchor), upd=sel(upd), cols=cols[keep], dropped=list(cols[~keep]),
               real=[(sel(X), y) for X, y in real], final=[(sel(X), y) for X, y in final],
               final2=[(sel(X), y) for X, y in final2])
    return out

def episodes(y, gap=6):
    idx = np.where(y > 0)[0]
    if len(idx) == 0: return []
    br = np.where(np.diff(idx) > gap)[0]
    return list(zip([idx[0]] + list(idx[br + 1]), list(idx[br]) + [idx[-1]]))

def ep_list(files, pre=30):
    return [(X, s, e) for X, y in files for s, e in episodes(y) if s >= pre]

def templates(S):
    T, dur = [], []
    for X, s, e in S:
        T.append(X[s:min(e + 1 + POST, len(X))] - X[s - 30:s].mean(0)); dur.append(e - s + 1)
    return T, dur

def stretch(sig, f):
    L = max(2, int(round(len(sig) * f))); xs = np.linspace(0, len(sig) - 1, L)
    return np.stack([np.interp(xs, np.arange(len(sig)), sig[:, j]) for j in range(sig.shape[1])], 1)

def draw_pair(rng, n, pool, TPL, DUR):
    out = []
    for _ in range(n):
        k = rng.integers(len(TPL)); f = rng.uniform(0.8, 1.25); m = rng.uniform(0.7, 1.3)
        sig = stretch(TPL[k], f) * m; dur = max(1, int(round(DUR[k] * f)))
        L = PRE + len(sig) + POST; p = rng.integers(0, len(pool) - L)
        base = pool[p:p + L]; inj = base.copy(); inj[PRE:PRE + len(sig)] += sig
        out.append((inj, base, PRE, PRE + dur - 1))
    return out

def contaminate(Wn, rng, TPL, amp, frac, protect=None):
    Wn = Wn.copy(); covered = 0
    while covered < frac * len(Wn):
        sig = TPL[rng.integers(len(TPL))] * amp
        if protect is not None: sig = sig.copy(); sig[:, protect] = 0      # trusted channels cannot be altered
        p = rng.integers(0, len(Wn) - len(sig))
        Wn[p:p + len(sig)] += sig; covered += len(sig)
    return Wn

# ------------------------------------------------------------------ physics relations / gate
class Gate:
    def __init__(self, Xfit, Xcal, Zidx, L=30, alpha=0.05, r2min=0.5):
        self.L, self.Z = L, list(Zidx); NF = Xfit.shape[1]
        self.sdd = np.diff(Xfit, axis=0).std(0) + 1e-6
        A = np.diff(Xfit, axis=0) / self.sdd
        C = np.abs(np.nan_to_num(np.corrcoef(A.T))); np.fill_diagonal(C, 0)
        self.rel, self.models, self.r2 = [], [], []
        for j in range(NF):
            if j in self.Z: continue
            for kind, nb in [('phys', list(np.argsort(-C[j])[:3])), ('trust', self.Z)]:
                Xr, yr = np.hstack([A[1:, nb], A[:-1, nb]]), A[1:, j]
                m = Ridge(1.0).fit(Xr, yr); r2 = 1 - ((yr - m.predict(Xr)) ** 2).mean() / (yr.var() + 1e-12)
                if r2 >= r2min: self.rel.append((kind, j, nb)); self.models.append(m); self.r2.append(r2)
        self.K = len(self.rel)
        R = self._rms(Xcal); self.base = np.median(R, 0) + 1e-9
        self.q = np.quantile(R / self.base, 1 - alpha / max(self.K, 1), axis=0, method='higher'); self.ncal = len(R)
        # three best-fitting physics relations: used by the Grossmann-style residual filter and PINN loss
        ph = [i for i, r in enumerate(self.rel) if r[0] == 'phys']
        self.top = sorted(ph, key=lambda i: -self.r2[i])[:3]
        rs = self.step_resid(Xcal)[:, self.top]; self.tq = np.quantile(np.abs(rs), 0.99, axis=0)
        self.s_top = np.sqrt((rs ** 2).mean(0)) + 1e-9
    def _A(self, X): return np.diff(X, axis=0) / self.sdd
    def step_resid(self, X):
        A = self._A(X)
        R = np.stack([A[1:, j] - m.predict(np.hstack([A[1:, nb], A[:-1, nb]])) for (k, j, nb), m in zip(self.rel, self.models)], 1)
        return np.vstack([np.zeros((2, R.shape[1])), R])          # aligned to steps of X
    def _rms(self, X):
        R = self.step_resid(X)[2:]; ns = len(R) // self.L
        return np.sqrt((R[:ns * self.L] ** 2).reshape(ns, self.L, -1).mean(1))
    def trusted(self, X):
        R = self.step_resid(X); ok = np.zeros(len(X), bool); ns = (len(X) - 2) // self.L
        rr = np.sqrt((R[2:2 + ns * self.L] ** 2).reshape(ns, self.L, -1).mean(1)) / self.base
        good = ~(rr > self.q).any(1)
        for i, v in enumerate(good): ok[2 + i * self.L: 2 + (i + 1) * self.L] = v
        return ok
    def phys_ok(self, X):
        """Grossmann-style residual filter: steps whose top-relation residuals stay within the clean 0.99 quantile."""
        return (np.abs(self.step_resid(X)[:, self.top]) <= self.tq).all(1)

# ------------------------------------------------------------------ detectors
class LSTMF(nn.Module):
    def __init__(s, F, h=64): super().__init__(); s.l = nn.LSTM(F, h, batch_first=True); s.o = nn.Linear(h, F)
    def forward(s, x): y, _ = s.l(x); return s.o(y[:, -1])
class TRF(nn.Module):
    def __init__(s, F, d=32):
        super().__init__(); s.i = nn.Linear(F, d); s.p = nn.Parameter(torch.zeros(1, W, d))
        s.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 2, 64, 0.0, batch_first=True), 1); s.o = nn.Linear(d, F)
    def forward(s, x): return s.o(s.e(s.i(x) + s.p)[:, -1])
class USADN(nn.Module):
    def __init__(s, D, z=32):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(D, D // 2), nn.ReLU(), nn.Linear(D // 2, D // 4), nn.ReLU(), nn.Linear(D // 4, z), nn.ReLU())
        mk = lambda: nn.Sequential(nn.Linear(z, D // 4), nn.ReLU(), nn.Linear(D // 4, D // 2), nn.ReLU(), nn.Linear(D // 2, D), nn.Sigmoid())
        s.d1, s.d2 = mk(), mk()

def win_idx(n, mask=None):
    """indices t (>= W) whose input window [t-W, t] is entirely valid."""
    t = np.arange(W, n)
    if mask is None: return t
    c = np.concatenate([[0], np.cumsum(~mask)]); return t[(c[t + 1] - c[t - W]) == 0]

class Det:
    def __init__(self, kind, seed, epochs=3, pinn=None):
        self.kind, self.seed, self.epochs, self.pinn = kind, seed, epochs, pinn
    def _z(self, X): return np.clip((X - self.mu) / self.sd, -10, 10).astype(np.float32)
    def fit(self, X, mask=None):
        n = len(X); cut = int(n * 0.8); mtr = None if mask is None else mask[:cut]
        tr = X[:cut] if mask is None else X[:cut][mask[:cut]]
        self.mu = tr.mean(0); self.sd = tr.std(0) + 1e-3
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed); Z = self._z(X[:cut])
        if self.kind == 'IF':
            idx = np.where(mtr)[0] if mtr is not None else np.arange(len(Z))
            self.m = IsolationForest(n_estimators=100, max_samples=256, random_state=self.seed).fit(Z[rng.choice(idx, min(4000, len(idx)), replace=False)])
        else:
            t = win_idx(len(Z), mtr); Zt = torch.tensor(Z)
            cap = 4000 if self.kind == 'USAD' else 8000
            if len(t) > cap: t = np.sort(rng.choice(t, cap, replace=False))
            F = Z.shape[1]
            if self.kind == 'USAD':
                self.lo, self.hi = Z.min(0), Z.max(0) + 1e-6
                self.m = USADN(W * F); o1 = torch.optim.Adam(list(self.m.enc.parameters()) + list(self.m.d1.parameters()), 1e-3)
                o2 = torch.optim.Adam(list(self.m.enc.parameters()) + list(self.m.d2.parameters()), 1e-3)
                Xw = self._usad_in(Z, t)
                for ep in range(1, self.epochs + 1):
                    for b in torch.randperm(len(Xw)).split(256):
                        x = Xw[b]; zz = self.m.enc(x); w1 = self.m.d1(zz); w2 = self.m.d2(zz); w3 = self.m.d2(self.m.enc(w1))
                        l1 = (1 / ep) * ((x - w1) ** 2).mean() + (1 - 1 / ep) * ((x - w3) ** 2).mean()
                        o1.zero_grad(); l1.backward(retain_graph=True); o1.step()
                        zz = self.m.enc(x); w1 = self.m.d1(zz); w2 = self.m.d2(zz); w3 = self.m.d2(self.m.enc(w1))
                        l2 = (1 / ep) * ((x - w2) ** 2).mean() - (1 - 1 / ep) * ((x - w3) ** 2).mean()
                        o2.zero_grad(); l2.backward(); o2.step()
            else:
                self.m = LSTMF(F) if self.kind == 'LSTM' else TRF(F)
                opt = torch.optim.Adam(self.m.parameters(), 1e-3)
                WIN_ = Zt.unfold(0, W, 1).permute(0, 2, 1); xs = WIN_[t - W]; ys = Zt[t]
                lam = None
                if self.pinn is not None: P = self._pinn_setup(X[:cut], t)
                early = self.epochs < 0; best, bad, nep = 1e18, 0, (50 if early else self.epochs)
                if early:   # early stopping on the last 10% of training windows (chronological)
                    nv = max(1, len(xs) // 10); xv, yv = xs[-nv:], ys[-nv:]; xs, ys = xs[:-nv], ys[:-nv]
                self.ep_used = 0
                for ep in range(nep):
                    self.ep_used = ep + 1
                    if early and ep > 0:
                        with torch.no_grad(): vl = float(((self.m(xv) - yv) ** 2).mean())
                        if vl < best - 1e-5: best, bad = vl, 0
                        else:
                            bad += 1
                            if bad >= 3: break
                    for b in torch.randperm(len(xs)).split(256):
                        pred = self.m(xs[b]); ld = ((pred - ys[b]) ** 2).mean(); loss = ld
                        if self.pinn is not None:
                            lp = self._phys_loss(pred, P, b)
                            if lam is None: lam = float(ld.detach() / (lp.detach() + 1e-9))   # equal contributions at start
                            loss = ld + lam * lp
                        opt.zero_grad(); loss.backward(); opt.step()
        cal = X[cut:]
        self.thr = np.quantile(self.score(cal), 0.9995)
        return self
    # ---- physics-informed regularisation (Grossmann et al. style) on the top gate relations
    def _pinn_setup(self, Xr, t):
        g = self.pinn; P = []
        for ri in g.top:
            _, j, nb = g.rel[ri]; m = g.models[ri]
            P.append((j, nb, torch.tensor(m.coef_, dtype=torch.float32), float(m.intercept_), float(g.s_top[g.top.index(ri)])))
        prev1 = torch.tensor(Xr[t - 1], dtype=torch.float32); prev2 = torch.tensor(Xr[t - 2], dtype=torch.float32)
        return dict(rel=P, p1=prev1, p2=prev2, mu=torch.tensor(self.mu, dtype=torch.float32), sd=torch.tensor(self.sd, dtype=torch.float32),
                    sdd=torch.tensor(self.pinn.sdd, dtype=torch.float32))
    def _phys_loss(self, pred, P, b):
        xr = pred * P['sd'] + P['mu']; p1, p2 = P['p1'][b], P['p2'][b]; sdd = P['sdd']; L = 0
        for j, nb, coef, ic, s in P['rel']:
            dy = (xr[:, j] - p1[:, j]) / sdd[j]
            dn = (xr[:, nb] - p1[:, nb]) / sdd[nb]; dp = (p1[:, nb] - p2[:, nb]) / sdd[nb]
            r = dy - (torch.cat([dn, dp], 1) @ coef + ic); L = L + ((r / s) ** 2).mean()
        return L / len(P['rel'])
    def _usad_in(self, Z, t):
        Zs = torch.tensor(((Z - self.lo) / (self.hi - self.lo)).astype(np.float32))
        return Zs.unfold(0, W, 1).permute(0, 2, 1)[t - W].reshape(len(t), -1)
    def raw(self, X):
        Z = self._z(X)
        if self.kind == 'IF': return -self.m.score_samples(Z)
        t = np.arange(W, len(Z)); out = np.zeros(len(Z))
        with torch.no_grad():
            if self.kind == 'USAD':
                x = self._usad_in(Z, t); w1 = self.m.d1(self.m.enc(x)); w3 = self.m.d2(self.m.enc(w1))
                s = (0.5 * ((x - w1) ** 2).mean(1) + 0.5 * ((x - w3) ** 2).mean(1)).numpy()
            else:
                Zt = torch.tensor(Z); xs = Zt.unfold(0, W, 1).permute(0, 2, 1)[t - W]
                s = ((self.m(xs) - Zt[t]) ** 2).mean(1).numpy()
        out[W:] = s; out[:W] = s[:5].mean() if len(s) else 0
        return out
    def score(self, X):
        return np.convolve(self.raw(X), np.ones(SMOOTH) / SMOOTH, mode='same')
    def alarms(self, X): return self.score(X) > self.thr

def det_vec(model, pairs):
    inj = np.concatenate([p[0] for p in pairs]); bas = np.concatenate([p[1] for p in pairs])
    ai, ab = model.alarms(inj), model.alarms(bas); out = np.zeros(len(pairs), bool); o = 0
    for i, (x, _, a, b) in enumerate(pairs):
        e = min(b + TOL, len(x) - 1); out[i] = ai[o + a:o + e + 1].any() and not ab[o + a:o + e + 1].any(); o += len(x)
    return out

def detect_real(model, eps):
    out, cache = [], {}
    for X, s, e in eps:
        if id(X) not in cache: cache[id(X)] = model.alarms(X)
        out.append(cache[id(X)][s:e + TOL + 1].any())
    return np.array(out)

def block_fa(model, X, ell=6):
    al = model.alarms(X); nb = len(al) // ell; return al[:nb * ell].reshape(nb, ell).any(1)

def cp_ucb(b, n, d): return 1.0 if b >= n else beta.ppf(1 - d, b + 1, n - b)
def cp_lcb(b, n, d): return 0.0 if b <= 0 else beta.ppf(d, b, n - b + 1)

def betting_upper_ok(bits, tau, d):
    """anytime-valid test of H0: mean >= tau (mixture of fixed bets); returns (rejected?, n_used)."""
    la = np.array([0.25, 0.5, 0.75, 1.0]) * min(1.0, 1 / max(1 - tau, 1e-9)); K = np.ones(len(la))
    for i, x in enumerate(bits):
        K *= 1 + la * (tau - x)
        if K.mean() >= 1 / d: return True, i + 1
    return False, len(bits)

def event_metrics(model, files, gap=6):
    """Event-level precision, point-wise AUPRC and median detection delay (s) on labelled test files."""
    from sklearn.metrics import average_precision_score
    tp_ev = n_ev = 0; ys, ss, delays = [], [], []
    for X, y in files:
        s = model.score(X); a = s > model.thr; ys.append(y); ss.append(s)
        E = episodes(y, gap); cover = np.zeros(len(y), bool)
        for s0, e0 in E:
            cover[s0:min(e0 + TOL + 1, len(y))] = True
            hit = np.where(a[s0:min(e0 + TOL + 1, len(y))])[0]
            if len(hit): delays.append(10 * hit[0])
        for s1, e1 in episodes(a.astype(np.int8), gap):
            n_ev += 1; tp_ev += bool(cover[s1:e1 + 1].any())
    yy, sc = np.concatenate(ys), np.concatenate(ss)
    return dict(prec=(tp_ev / n_ev) if n_ev else None, auprc=float(average_precision_score(yy > 0, sc)),
                delay=float(np.median(delays)) if delays else None)

class MassBalance:
    """SWaT tank mass balance as used by Grossmann et al.: dL/dt = (Q_in - Q_out)/A, per tank.
    Coefficients (sampling interval / tank area, sensor offsets) are fitted by least squares on clean anchor data."""
    TANKS = [('LIT101', 'FIT101', 'FIT201'), ('LIT301', 'FIT201', 'FIT301'), ('LIT401', 'FIT301', 'FIT401')]
    def __init__(self, cols, A_fit, A_cal):
        c = list(cols); self.idx = [(c.index(l), c.index(i), c.index(o)) for l, i, o in self.TANKS]
        self.coef, self.r2 = [], []
        for l, i, o in self.idx:
            Y, Xd = self._xy(A_fit, l, i, o); b = np.linalg.lstsq(Xd, Y, rcond=None)[0]; self.coef.append(b)
            self.r2.append(1 - np.var(Y - Xd @ b) / np.var(Y))
        R = np.abs(self.resid(A_cal)); self.tq = np.quantile(R, 0.99, axis=0)
    @staticmethod
    def _xy(X, l, i, o):
        return np.diff(X[:, l]), np.c_[X[:-1, i], X[:-1, o], np.ones(len(X) - 1)]
    def resid(self, X):
        out = [self._xy(X, l, i, o)[0] - self._xy(X, l, i, o)[1] @ b for (l, i, o), b in zip(self.idx, self.coef)]
        R = np.stack(out, 1); return np.vstack([R[:1] * 0, R])
    def ok(self, X):
        return (np.abs(self.resid(X)) <= self.tq).all(1)
