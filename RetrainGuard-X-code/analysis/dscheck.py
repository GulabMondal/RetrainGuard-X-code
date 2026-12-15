"""Downsampling check: attack episodes at 1 s vs after 10-s aggregation (label = max over the 10 s)."""
import numpy as np, pandas as pd, json
def eps(y, gap):
    i = np.where(y > 0)[0]
    if not len(i): return []
    b = np.where(np.diff(i) > gap)[0]
    return list(zip([i[0]] + list(i[b + 1]), list(i[b]) + [i[-1]]))
out = {}
def chk(name, ys):
    n1 = n10 = 0; d1 = []
    for y in ys:
        e1 = eps(y, 60); n1 += len(e1); d1 += [e - s + 1 for s, e in e1]
        y10 = y[:len(y) // 10 * 10].reshape(-1, 10).max(1); n10 += len(eps(y10, 6))
    out[name] = dict(ep_1s=n1, ep_10s=n10, min_dur_s=int(min(d1)), median_dur_s=float(np.median(d1)), short_lt_60s=int(sum(d < 60 for d in d1)))
    print(name, out[name], flush=True)
chk('HAI 21.03', [pd.read_csv(f'data/raw/hai-21.03/test{i}.csv.gz', usecols=['attack'])['attack'].values for i in range(1, 6)])
chk('HAI 22.04', [pd.read_csv(f'data/hai-22.04/test{i}.csv', usecols=['Attack'])['Attack'].values for i in range(1, 5)])
import openpyxl
ws = openpyxl.load_workbook('data/swat/raw/SWaT_Dataset_Attack_v0.xlsx', read_only=True).worksheets[0]
y = np.array([0 if str(r[-1]).strip() == 'Normal' else 1 for k, r in enumerate(ws.iter_rows(values_only=True)) if k >= 2 and r[1] is not None], np.int8)
chk('SWaT', [y])
json.dump(out, open('results/dscheck.json', 'w'), indent=1)
