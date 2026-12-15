import pandas as pd, numpy as np
src='data/'
tr=[f'hai-22.04/train{i}.csv' for i in range(1,7)]; te=[f'hai-22.04/test{i}.csv' for i in range(1,5)]
c23=list(pd.read_csv(src+'hai-23.05/hai-test1.csv',nrows=2).columns)
d={f:pd.read_csv(src+f) for f in tr+te}
cols=[c for c in d[tr[0]].columns if c in c23 and c!='timestamp']
T=pd.concat([d[f][cols] for f in tr]); keep=[c for c in cols if T[c].std()>1e-6]
print('common',len(cols),'non-constant',len(keep))
R=10; out={}
def ds(X,a=None):
    n=len(X)//R*R; Xd=X[:n].reshape(-1,R,X.shape[1]).mean(1)
    y=np.zeros(len(Xd),np.int8) if a is None else a[:n].reshape(-1,R).max(1).astype(np.int8)
    return Xd.astype(np.float32),y
for f in tr+te:
    a=d[f]['Attack'].values if 'Attack' in d[f].columns else None
    X,y=ds(d[f][keep].values.astype(np.float32),a); k=f.split('/')[-1][:-4]; out[k+'_X']=X; out[k+'_y']=y; print(f,X.shape,int(y.sum()))
for i in (1,2):
    x=pd.read_csv(src+f'hai-23.05/hai-test{i}.csv'); l=pd.read_csv(src+f'hai-23.05/label-test{i}.csv')
    X,y=ds(x[keep].values.astype(np.float32),l['label'].values); out[f'h23test{i}_X']=X; out[f'h23test{i}_y']=y; print('23.05 test',i,X.shape,int(y.sum()))
np.savez_compressed('results/hai2204_10s.npz',cols=np.array(keep),**out)
