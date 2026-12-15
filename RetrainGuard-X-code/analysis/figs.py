import json, glob, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 7.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5})
OUT = 'paper/'
R = [json.loads(l) for f in sorted(glob.glob('logs/main/*.jsonl')) for l in open(f)]
HAI = [r for r in R if r['ds'] != 'tank']; TANK = [r for r in R if r['ds'] == 'tank']
RES = json.load(open('results/results2.json'))
NAMES = {'frozen': 'Frozen', 'fixed': 'Fixed sched.', 'drift': 'Drift-trig.', 'sliding': 'Sliding', 'robust': 'Robust filt.',
         'gfilter': 'Phys. filter [6]', 'pinn': 'Phys. reg. [6]', 'valgate': 'Valid. gate', 'd2a': 'Drift2Act-style',
         'rgx_real': r'RGX ($S_{\rm real}$)', 'rgx': 'RetrainGuard-X'}
COL = {'frozen': '#7f7f7f', 'fixed': '#bcbd22', 'drift': '#17becf', 'sliding': '#d62728', 'robust': '#ff7f0e', 'gfilter': '#9467bd',
       'pinn': '#e377c2', 'valgate': '#8c564b', 'd2a': '#2ca02c', 'rgx_real': '#aec7e8', 'rgx': '#1f77b4'}
EDGE = '#4d4d4d'

def box(ax, x, y, w, h, title, lines=(), fc='white', ec=EDGE, lw=0.8, ts=6.6, ls=5.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.5', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h - 2.4, title, ha='center', va='top', fontsize=ts, fontweight='bold')
    for i, l in enumerate(lines): ax.text(x + w / 2, y + h - 7.0 - 3.8 * i, l, ha='center', va='top', fontsize=ls)
def arrow(ax, x1, y1, x2, y2, c=EDGE, lw=0.6):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', lw=lw, color=c, mutation_scale=6, shrinkA=0, shrinkB=0))

# ---------------- Fig. 1: problem and motivation (measured erosion of validated detection)
def fig1():
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.65))
    for k, sc in enumerate(['clean', 'contam']):
        for s in ['sliding', 'rgx', 'frozen']:
            m = [np.mean([r['dep'][s]['recall_final'] for r in HAI if r['scen'] == sc and r['t'] == t]) for t in range(8)]
            ax[k].plot(range(1, 9), m, '--' if s == 'frozen' else '-', color=COL[s], lw=1.1, label=NAMES[s])
        ax[k].set_title('Clean windows' if sc == 'clean' else 'Contaminated windows', fontsize=7)
        ax[k].set_xlabel('Update', fontsize=7); ax[k].grid(alpha=.3, lw=.4); ax[k].tick_params(labelsize=6)
        if sc == 'contam': ax[k].axvspan(2.5, 8.5, color='0.93', zorder=0)
        ax[k].set_xticks(range(1, 9)); ax[k].set_xlim(0.7, 8.3)
    ax[0].set_ylabel('Recall on real\nheld-out attacks', fontsize=7)
    lo = min(a.get_ylim()[0] for a in ax); [a.set_ylim(lo, 1.0) for a in ax]
    fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=6, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(OUT + 'fig1_motivation.pdf'); plt.close(fig)

# ---------------- Fig. 3: secure model-update lifecycle
def fig3():
    fig, ax = plt.subplots(figsize=(3.5, 2.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis('off')
    ax.text(50, 57, 'A = approve, D = defer, R = reject; each candidate is certified against its epoch anchor', ha='center', fontsize=5.6)
    ax.add_patch(Rectangle((1, 28), 61, 22, fc='#eef3fb', ec='#1f5fbf', lw=0.8))
    ax.text(31.5, 46.5, r'Epoch $j$: anchor $M_0$, budget $\delta_j$, $t \leq T$', ha='center', fontsize=6.2)
    ax.add_patch(Rectangle((68, 28), 31, 22, fc='#f3eefb', ec='#7b3fbf', lw=0.8))
    ax.text(83.5, 46.5, r"Epoch $j{+}1$: anchor $M_0'$", ha='center', fontsize=6.2)
    marks = [('A', '#2e7d32'), ('D', '#b8860b'), ('A', '#2e7d32'), ('R', '#b23b3b'), ('D', '#b8860b'), ('A', '#2e7d32')]
    for i, (m, c) in enumerate(marks):
        x = 7 + i * 9.6; ax.add_patch(Circle((x, 37), 3.2, fc='white', ec=c, lw=1.0)); ax.text(x, 37, m, ha='center', va='center', fontsize=6.5, color=c, fontweight='bold')
        ax.text(x, 30.2, f'$t{{=}}{i+1}$', ha='center', fontsize=5.4)
    for i in range(3): x = 74 + i * 9.5; ax.add_patch(Circle((x, 37), 3.2, fc='white', ec='#7f7f7f', lw=0.8))
    arrow(ax, 62, 39, 68, 39)
    box(ax, 20, 0, 56, 23, 'Anchor re-certification', ['trigger: plant change or repeated deferrals',
        r"continuity check of $M_0'$ vs. $M_0$; sign-off", r'new budget $\delta_{j+1}$ from lifetime budget'],
        fc='#fff8e6', ec='#b8860b', ts=6.2, ls=5.3)
    arrow(ax, 55, 28, 55, 23); arrow(ax, 76, 11.5, 83.5, 28)
    fig.savefig(OUT + 'fig3_lifecycle.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(fig)

# ---------------- Fig. 4: drift identifiability (trust evidence, genuine vs contaminated)
def fig4():
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.85))
    for k, (recs, ttl) in enumerate([(HAI, 'HAI and SWaT (trusted channels\nalso affected by replayed effects)'), (TANK, 'Emulated testbed (trusted\nsensor not alterable)')]):
        g = [r['T_data'] for r in recs if not r['contaminated'] and r['det'] in ('IF', 'LSTM')]
        c = [r['T_data'] for r in recs if r['contaminated'] and r['det'] in ('IF', 'LSTM')]
        bins = np.linspace(0, 1, 26)
        ax[k].hist(g, bins, color='#2e7d32', alpha=.6, label='genuine drift'); ax[k].hist(c, bins, color='#b23b3b', alpha=.6, label='contaminated')
        ax[k].axvline(0.5, color='k', ls='--', lw=0.6); ax[k].set_title(ttl, fontsize=6.3); ax[k].set_xlabel(r'$T_{\rm data}$', fontsize=7)
        ax[k].tick_params(labelsize=6); ax[k].grid(alpha=.3, lw=.4)
    ax[0].set_ylabel('Windows', fontsize=7)
    fig.legend(*ax[1].get_legend_handles_labels(), loc='lower center', ncol=2, fontsize=6, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(OUT + 'fig4_identifiability.pdf'); plt.close(fig)

# ---------------- Fig. 5: security comparison (contaminated scenario, deployed models)
def fig5():
    S = ['fixed', 'drift', 'sliding', 'robust', 'gfilter', 'pinn', 'valgate', 'd2a', 'rgx', 'frozen']
    d = RES['hai']['by_scen']['contam']; S = [s for s in S if d.get(s)]
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    y = np.arange(len(S))
    ax[0].barh(y, [d[s]['rloss'] for s in S], color=[COL[s] for s in S]); ax[0].set_xlabel(r'Capability loss $R_{\rm loss}$', fontsize=7)
    ax[1].barh(y, [d[s]['recall'] for s in S], color=[COL[s] for s in S]); ax[1].set_xlabel('Recall, real held-out', fontsize=7)
    ax[0].set_yticks(y); ax[0].set_yticklabels([NAMES[s] for s in S], fontsize=6)
    for a in ax: a.tick_params(labelsize=6); a.grid(axis='x', alpha=.3, lw=.4); a.invert_yaxis()
    fig.tight_layout(); fig.savefig(OUT + 'fig5_security.pdf'); plt.close(fig)

# ---------------- Fig. 6: successive updates per dataset (contaminated)
def fig6():
    S = ['sliding', 'gfilter', 'valgate', 'd2a', 'rgx', 'frozen']
    DSS = [d for d in ['hai2103', 'hai2204', 'swat'] if any(r['ds'] == d for r in HAI)]
    fig, ax = plt.subplots(2, len(DSS), figsize=(3.5, 2.7), sharex=True, squeeze=False)
    for j, ds in enumerate(DSS):
        rr = [r for r in HAI if r['ds'] == ds and r['scen'] == 'contam']
        for s in S:
            for i, m in enumerate(['rloss', 'recall_final']):
                v = [np.mean([r['dep'][s][m] for r in rr if r['t'] == t]) for t in range(8)]
                ax[i, j].plot(range(1, 9), v, '--' if s == 'frozen' else '-', color=COL[s], lw=1.0, label=NAMES[s])
        ax[0, j].set_title({'hai2103': 'HAI 21.03', 'hai2204': 'HAI 22.04', 'swat': 'SWaT'}[ds], fontsize=7)
        for i in range(2): ax[i, j].axvspan(2.5, 8.5, color='0.93', zorder=0); ax[i, j].grid(alpha=.3, lw=.4); ax[i, j].tick_params(labelsize=6)
        ax[1, j].set_xlabel('Update', fontsize=7)
    ax[0, 0].set_ylabel(r'$R_{\rm loss}$', fontsize=7); ax[1, 0].set_ylabel('Recall (real)', fontsize=7)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=5.8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(OUT + 'fig6_successive.pdf'); plt.close(fig)

# ---------------- Fig. 7: security-adaptability trade-off
def fig7():
    d = RES['hai']['decisions']; fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for s in ['fixed', 'drift', 'sliding', 'robust', 'gfilter', 'pinn', 'valgate', 'd2a', 'rgx_real', 'rgx']:
        if s in d:
            ax.scatter(d[s]['ua'], d[s]['sa'], s=22, color=COL[s], edgecolor='k', lw=0.3, zorder=3)
            if s in ('robust', 'gfilter', 'pinn'): continue
            lab = 'Sliding, robust filt.,\nphys. filter/reg. [6]' if s == 'sliding' else NAMES[s]
            off = (-4, -12) if s == 'sliding' else (3, 2)
            ax.annotate(lab, (d[s]['ua'], d[s]['sa']), fontsize=5.3, xytext=off, textcoords='offset points', ha='right' if s == 'sliding' else 'left')
    sens = RES['hai']['sens']
    for k, v in sens.items():
        ax.scatter(v['ua'], v['sa'], s=8, marker='x', color='#1f77b4', lw=0.6, zorder=2)
    ax.set_xlabel('Approval rate of truly unsafe candidates', fontsize=7); ax.set_ylabel('Approval rate of\ntruly safe candidates', fontsize=7)
    ax.grid(alpha=.3, lw=.4); ax.tick_params(labelsize=6); ax.set_xlim(-0.03, 1.08); ax.set_ylim(-0.03, 1.08)
    ax.text(0.98, 0.02, r'$\times$: RetrainGuard-X, $\varepsilon\in\{.02,.05,.10\}$, $\delta\in\{.01,.05,.10\}$', fontsize=5.3, ha='right', transform=ax.transAxes)
    fig.tight_layout(); fig.savefig(OUT + 'fig7_tradeoff.pdf'); plt.close(fig)

# ---------------- Fig. 8: ablation
def fig8():
    d = RES['hai']['decisions']; dc = RES['hai']['by_scen']['contam']
    V = [('rgx', 'Full'), ('rgx_norc', 'No re-certification'), ('rgx_nogate', 'No trust gate'), ('rgx_prev', 'Prev.-model ref.'), ('rgx_pi2', r'$1/t^2$ budget'), ('rgx_noreg', 'No regression chk.')]
    V = [(k, n) for k, n in V if k in d]
    fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.6), sharey=True); y = np.arange(len(V))
    for a, (vals, lab) in zip(ax, [([d[k]['sa'] for k, _ in V], 'Safe approve'), ([d[k]['ua'] for k, _ in V], 'Unsafe approve'),
                                   ([dc[k]['viol'] for k, _ in V], 'Deployed unsafe')]):
        a.barh(y, vals, color='#1f77b4'); a.set_xlabel(lab, fontsize=6.5); a.tick_params(labelsize=5.8); a.grid(axis='x', alpha=.3, lw=.4); a.invert_yaxis()
    ax[0].set_yticks(y); ax[0].set_yticklabels([n for _, n in V], fontsize=6)
    fig.tight_layout(); fig.savefig(OUT + 'fig8_ablation.pdf'); plt.close(fig)

# ---------------- Fig. 9: emulated testbed
def fig9():
    fig, ax = plt.subplots(figsize=(3.5, 2.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis('off')
    ax.text(50, 59, 'Emulated testbed: process, controller and sensors are simulated in software', ha='center', fontsize=5.6, style='italic')
    ax.add_patch(Rectangle((3, 10), 17, 30, fc='#f4f9fd', ec=EDGE, lw=0.8)); ax.add_patch(Rectangle((3, 10), 17, 16, fc='#9ecae1', ec='none'))
    ax.text(11.5, 43, 'Tank', ha='center', fontsize=6.4, fontweight='bold'); ax.text(11.5, 5, r'pump $\rightarrow$ tank $\rightarrow$ valve', ha='center', fontsize=5.3)
    box(ax, 26, 30, 21, 14, 'Sensors', ['level, flows,', 'pump, valve'], ts=6.1, ls=5.3)
    box(ax, 26, 8, 21, 14, r'Trusted $Z$', ['independent', 'level sensor'], fc='#e5f4e3', ec='#2e7d32', ts=6.1, ls=5.3)
    box(ax, 53, 30, 19, 14, 'PLC logic', ['hysteresis', 'set-points'], ts=6.1, ls=5.3)
    box(ax, 53, 8, 19, 14, 'Historian', ['10 s records'], ts=6.1, ls=5.3)
    box(ax, 77, 14, 22, 22, 'RetrainGuard-X', ['trust gate,', 'certificates,', 'approve / defer', '/ reject'], fc='#e8f0fb', ec='#1f5fbf', ts=6.0, ls=5.3)
    arrow(ax, 20, 37, 26, 37); arrow(ax, 20, 15, 26, 15); arrow(ax, 47, 37, 53, 37); arrow(ax, 47, 15, 53, 15)
    arrow(ax, 62.5, 30, 62.5, 22); arrow(ax, 72, 15, 77, 20)
    ax.plot([62.5, 62.5, 11.5], [44, 50, 50], color='#b23b3b', lw=0.6); arrow(ax, 11.5, 50, 11.5, 40, c='#b23b3b')
    ax.text(37, 51.3, 'pump command', fontsize=5.3, color='#b23b3b', ha='center')
    fig.savefig(OUT + 'fig9_testbed.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(fig)

# ---------------- Fig. 10: cross-dataset and cross-detector generalisation
def fig10():
    b = RES['hai']['by_ds_det']; keys = [k for k in ['hai2103|IF', 'hai2103|LSTM', 'hai2103|USAD', 'hai2103|TRF', 'hai2204|IF', 'hai2204|LSTM', 'hai2204|USAD', 'hai2204|TRF', 'swat|IF', 'swat|LSTM', 'swat|USAD', 'swat|TRF'] if k in b]
    lab = [k.replace('hai2103|', '21.03 ').replace('hai2204|', '22.04 ').replace('swat|', 'SWaT ').replace('TRF', 'Transf.') for k in keys]
    fig, ax = plt.subplots(1, 3, figsize=(3.5, 2.6), sharey=True); y = np.arange(len(keys))
    h = 0.26
    for i, s2 in enumerate(['valgate', 'd2a', 'rgx']):
        ax[0].barh(y + (i - 1) * h, [b[k]['dep_contam'][s2]['viol'] for k in keys], h, color=COL[s2], label=NAMES[s2])
    ax[0].set_xlabel('Deployed model\ntruly unsafe (contam.)', fontsize=6.3)
    for a, (f, t) in zip(ax[1:], [(lambda k: b[k]['dec']['rgx']['sa'], 'Safe candidates\napproved'),
                              (lambda k: b[k]['dep_contam']['rgx']['recall'] - b[k]['dep_contam']['sliding']['recall'], 'Recall gain vs.\nsliding (contam.)')]):
        a.barh(y, [f(k) for k in keys], color=['#1f77b4' if '21.03' in l else '#6baed6' if '22.04' in l else '#08306b' for l in lab]); a.set_xlabel(t, fontsize=6.3)
    for a in ax: a.tick_params(labelsize=5.8); a.grid(axis='x', alpha=.3, lw=.4)
    ax[0].invert_yaxis()
    ax[0].set_yticks(y); ax[0].set_yticklabels(lab, fontsize=6)
    fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=5.8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT + 'fig10_crossdataset.pdf'); plt.close(fig)

if __name__ == '__main__':
    import os; os.makedirs(OUT, exist_ok=True)
    for f in [fig1, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10]:
        try: f(); print('ok', f.__name__)
        except Exception as e: print('FAIL', f.__name__, e)
