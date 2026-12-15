"""Fig. 1: RetrainGuard-X pipeline (vector, STIX fonts). Matches Algorithm 1: four tests at delta/(4T) per update,
evidence prepared on every path, incumbent re-certification on reject/defer with anchor restoration."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix'})
fig, ax = plt.subplots(figsize=(3.5, 6.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 178); ax.axis('off')
def box(x, y, w, h, title, body, fc='white', ec='0.25', lw=0.8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.4,rounding_size=1.5', fc=fc, ec=ec, lw=lw))
    ax.text(x, y + h / 2 - 3.2, title, ha='center', va='top', fontsize=6.6, weight='bold')
    ax.text(x, y + h / 2 - 7.4, body, ha='center', va='top', fontsize=5.1, linespacing=1.12)
def arr(x1, y1, x2, y2, lab=None, lx=0, ly=0):
    ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='-|>', lw=0.6, color='0.3', mutation_scale=6))
    if lab: ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, lab, fontsize=5.2, ha='center', color='0.2')
box(50, 170, 46, 13, r'Training window $D_t$', 'recent historian data from\nobserved channels')
box(12, 147, 22, 16, r'Trusted $Z$', 'reference\nsensor (assumed\nunalterable)')
box(50, 147, 46, 16, 'Data-trust gate (C1, C2)', r'physics and trusted-channel checks' '\n' r'$\rightarrow$ trusted segments, $T_{\rm data}$')
box(88, 147, 22, 16, 'Low trust', r'$T_{\rm data}<\tau_{\rm low}$:' '\nno candidate,\nreject')
box(50, 124, 46, 14, 'Candidate training', r'$\hat M_t$ trained on trusted segments' '\n' r'outside held-out $V_t$')
box(12, 98, 22, 21, 'Error budget', r'$\delta/(4T)$ per test;' '\nfour tests per\nupdate (Thm. 3)')
box(50, 98, 46, 21, 'Certification (C3)', r'exact check on $S_{\rm real}$' '\n' r'fresh draws $E_t\sim G_t$ (every path)' '\nClopper–Pearson bounds on\n' r'$R_{\rm loss}$ and false alarms', fc='#e8f0fb', ec='#2b6cb0', lw=1.0)
box(88, 98, 22, 21, r'Anchor $M_0$, $G_t$', 'fresh draws,\neach used once')
arr(50, 163.5, 50, 155); arr(23, 147, 27, 147); arr(73, 147, 77, 147); arr(50, 139, 50, 131); arr(50, 117, 50, 108.5)
arr(23, 98, 27, 98); arr(77, 98, 73, 98)
ax.add_patch(Polygon([[50, 82], [58, 75.5], [50, 69], [42, 75.5]], closed=True, fc='white', ec='0.25', lw=0.8))
ax.text(50, 75.5, r'$U_t$', ha='center', va='center', fontsize=7.5)
arr(50, 87.5, 50, 82)
# approve
box(86, 55, 24, 13, 'Approve', r'all checks pass:' '\n' r'deploy $\hat M_t$', fc='#e3f4e3', ec='#2f855a')
ax.plot([58, 86], [75.5, 75.5], color='0.3', lw=0.6); arr(86, 75.5, 86, 62)
# reject / defer
box(14, 55, 24, 13, 'Reject', 'loss shown,\nor low trust', fc='#fbe5e5', ec='#c53030')
box(46, 55, 24, 13, 'Defer (C5)', 'insufficient\nevidence', fc='#fdf3df', ec='#c08400')
ax.plot([42, 14], [75.5, 75.5], color='0.3', lw=0.6); arr(14, 75.5, 14, 62); arr(50, 69, 46, 62)
ax.annotate('', (88, 121.5), (88, 121.5))
# incumbent re-certification
box(30, 30, 56, 15, r'Incumbent re-certification (C4)', r'score the same $E_t$, $V_t$ with $M_{t-1}$;' '\n' r'loss and FA tests at $\delta/(4T)$ each', fc='#eef2f7', ec='#4a5568', lw=1.0)
arr(14, 48, 20, 38); arr(46, 48, 40, 38)
box(14, 7.5, 24, 13, r'Keep $M_{t-1}$', 're-certified', fc='white')
box(48, 7.5, 30, 13, r'Restore $M_0$', 'failed, or too little\ntrusted evidence', fc='white')
arr(22, 22, 15, 13, 'pass', -4, 0); arr(38, 22, 46, 13, 'fail', 4.5, 0)
fig.savefig('paper/fig_architecture.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig('/tmp/arch_new.png', dpi=220, bbox_inches='tight')
