"""Convert SWaT 2015 (Normal v1, Attack v0) to 10-s averages, same procedure as HAI."""
import openpyxl, numpy as np, sys
R = 10
def read(f):
    ws = openpyxl.load_workbook(f, read_only=True).worksheets[0]; it = ws.iter_rows(values_only=True); next(it)
    hdr = [str(h).strip() for h in next(it)]; X, y = [], []
    for r in it:
        if r[1] is None: continue
        X.append(r[1:-1]); y.append(0 if str(r[-1]).strip() == 'Normal' else 1)
    return hdr[1:-1], np.asarray(X, np.float32), np.asarray(y, np.int8)
c1, Xn, yn = read('data/swat/raw/SWaT_Dataset_Normal_v1.xlsx'); print('normal', Xn.shape, yn.sum(), flush=True)
c2, Xa, ya = read('data/swat/raw/SWaT_Dataset_Attack_v0.xlsx'); print('attack', Xa.shape, ya.sum(), flush=True)
assert c1 == c2, (c1, c2)
def ds(X, y):
    n = len(X) // R * R
    return X[:n].reshape(-1, R, X.shape[1]).mean(1), y[:n].reshape(-1, R).max(1)
Xn, yn = ds(Xn, yn); Xa, ya = ds(Xa, ya)
np.savez_compressed('data/swat/swat_10s.npz', cols=np.array(c1), normal_X=Xn, normal_y=yn, attack_X=Xa, attack_y=ya)
print(Xn.shape, Xa.shape, int(ya.sum()))
