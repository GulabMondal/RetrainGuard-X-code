import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 7})
C = json.load(open('results/convergence.json'))
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.7))
col = {'hai2103': '#1f77b4', 'hai2204': '#6baed6', 'swat': '#08306b'}; DSN = {'hai2103': 'HAI 21.03', 'hai2204': 'HAI 22.04', 'swat': 'SWaT'}
for k, v in C.items():
    ds, det = k.split('|'); h = v['hist']
    ax[0].plot([x['epoch'] for x in h], [x['val'] / h[0]['val'] for x in h], color=col[ds], ls='-' if det == 'LSTM' else '--', lw=0.9, label=f"{DSN[ds]} {'LSTM' if det == 'LSTM' else 'Transf.'}")
    ax[1].plot([3, 10, 20, 30], [v['snap'][str(e)]['real'] for e in (3, 10, 20, 30)], marker='o', ms=2.5, color=col[ds], ls='-' if det == 'LSTM' else '--', lw=0.9)
for a in ax: a.axvline(3, color='0.6', lw=0.6, ls=':'); a.grid(alpha=.3, lw=.4); a.set_xlabel('Epochs')
ax[0].set_ylabel('Validation loss\n(relative to epoch 1)'); ax[1].set_ylabel(r'Anchor detection, $S_{\rm real}$'); ax[1].set_ylim(0, 1.05)
fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=5.3, frameon=False)
fig.tight_layout(rect=(0, 0.17, 1, 1)); fig.savefig('paper/fig_convergence.pdf'); fig.savefig('/tmp/conv.png', dpi=200)
