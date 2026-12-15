import time, json, numpy as np, sys
sys.path.insert(0, 'src'); from rgx2 import *
D = load('hai2103'); A, U = D['anchor'], D['upd']; WIN = len(U) // 8
S = ep_list(D['real']); TPL, DUR = templates(S)
h = len(A) // 2; _d = np.diff(A[:h], axis=0); _C = np.abs(np.nan_to_num(np.corrcoef((_d / (_d.std(0) + 1e-6)).T))); np.fill_diagonal(_C, 0)
G = Gate(A[:h], A[h:], list(np.argsort(-_C.mean(1))[:5]))
X = np.concatenate([U[:WIN], U[WIN:WIN + int(WIN * 0.6)]]); V = U[WIN + int(WIN * 0.6):2 * WIN]
res = {}
for k in ['IF', 'LSTM', 'USAD', 'TRF']:
    M0 = Det(k, 0).fit(A); r = {'gate': [], 'train': [], 'train30': [], 'cert': [], 'infer_us': []}
    for rep in range(2):
        t = time.time(); m = G.trusted(X); r['gate'].append(time.time() - t)
        t = time.time(); c = Det(k, rep + 1).fit(X, m); r['train'].append(time.time() - t)
        if k != 'IF':
            t = time.time(); Det(k, rep + 1, epochs=30).fit(X, m); r['train30'].append(time.time() - t)
        else: r['train30'].append(r['train'][-1])
        P = draw_pair(np.random.default_rng(rep), 1000, V, TPL, DUR)
        t = time.time(); det_vec(M0, P); det_vec(c, P); r['cert'].append(time.time() - t)
        t = time.time(); c.alarms(V); r['infer_us'].append((time.time() - t) / len(V) * 1e6)
    res[k] = {a: float(np.median(b)) for a, b in r.items()}; print(k, res[k], flush=True)
json.dump(res, open('results/timing2.json', 'w'), indent=1)
