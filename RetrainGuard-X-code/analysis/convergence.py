"""Convergence of the anchor detectors (review M8): training and validation loss per epoch over 30 epochs,
and the anchor's real-episode detection after 3, 10, 20 and 30 epochs (seed 0). Also serves as the detector training log."""
import json, sys, numpy as np, torch
sys.path.insert(0, 'src'); from rgx2 import *
torch.set_num_threads(1)
res = {}
for ds in ['hai2103', 'hai2204', 'swat']:
    D = load(ds); A = D['anchor']; S = ep_list(D['real']); F = ep_list(D['final'])
    n = len(A); cut = int(n * 0.8)
    for kind in ['LSTM', 'TRF']:
        d = Det(kind, 0); d.mu = A[:cut].mean(0); d.sd = A[:cut].std(0) + 1e-3
        torch.manual_seed(0); rng = np.random.default_rng(0)
        Z = d._z(A[:cut]); Zt = torch.tensor(Z); t = win_idx(len(Z), None)
        if len(t) > 8000: t = np.sort(rng.choice(t, 8000, replace=False))
        Zv = torch.tensor(d._z(A[cut:])); tv = np.arange(W, len(Zv))
        xv = Zv.unfold(0, W, 1).permute(0, 2, 1)[tv - W]; yv = Zv[tv]
        d.m = LSTMF(Z.shape[1]) if kind == 'LSTM' else TRF(Z.shape[1]); opt = torch.optim.Adam(d.m.parameters(), 1e-3)
        xs = Zt.unfold(0, W, 1).permute(0, 2, 1)[t - W]; ys = Zt[t]; hist = []; snap = {}
        for ep in range(1, 31):
            tl = []
            for b in torch.randperm(len(xs)).split(256):
                l = ((d.m(xs[b]) - ys[b]) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step(); tl.append(float(l))
            with torch.no_grad(): vl = float(((d.m(xv) - yv) ** 2).mean())
            hist.append(dict(epoch=ep, train=float(np.mean(tl)), val=vl))
            if ep in (3, 10, 20, 30):
                d.thr = np.quantile(d.score(A[cut:]), 0.9995)
                snap[ep] = dict(real=float(np.mean(detect_real(d, S))), final=float(np.mean(detect_real(d, F))), fa=float(block_fa(d, A[cut:]).mean()))
        res[f'{ds}|{kind}'] = dict(hist=hist, snap=snap)
        print(ds, kind, 'val@3/10/30', round(hist[2]['val'], 4), round(hist[9]['val'], 4), round(hist[29]['val'], 4), snap, flush=True)
json.dump(res, open('results/convergence.json', 'w'), indent=1)
