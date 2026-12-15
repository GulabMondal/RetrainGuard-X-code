import json
G = json.load(open('results/gencat.json')); DSN = {'hai2103': 'HAI 21.03', 'hai2204': 'HAI 22.04', 'swat': 'SWaT'}
rows = []
for ds in DSN:
    cats = [c for c in G[f'{ds}|LSTM'] if c != 'all'] + ['all']
    for c in cats:
        n = G[f'{ds}|LSTM'][c]['n_real']
        cells = " & ".join(f"{G[f'{ds}|{d}'][c]['real']:.2f} / {G[f'{ds}|{d}'][c]['gen']:.2f}" for d in ['IF', 'LSTM', 'USAD', 'TRF'])
        lab = f"{DSN[ds]} {c}" if c != 'all' else f"\\textit{{{DSN[ds]} all}}"
        rows.append(f"{lab} & {n} & {cells} \\\\")
    rows.append('\\midrule')
rows = rows[:-1]
open('paper/tab_gencat.tex', 'w').write(r"""\begin{table}[!t]
\centering
\caption{Generator validation by attack category: anchor detection rate on the real template episodes / on 2{,}000 generated episodes built from them (seed-0 anchors). $n$: real template episodes in the category.}
\label{tab:gencat}
\setlength{\tabcolsep}{2pt}\scriptsize
\begin{tabular}{lccccc}
\toprule
Category & $n$ & IF & LSTM & USAD & Transf. \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
