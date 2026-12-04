"""Figures for the v2 README. Each part is skipped if its results file is missing."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

R = 'results'
FIG = 'figures'
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'figure.dpi': 150, 'savefig.bbox': 'tight'})
GREY, BLUE, DARK, ORANGE = '#8c8c8c', '#2b7bba', '#0b3d91', '#c98a1b'
# categorical slots (validated: blue, orange, aqua); network measures stay neutral grey
C_LEARN, C_HEUR, C_TWIN, C_NET = '#257de0', '#f47230', '#00b894', '#b3b3b3'
NAMES = {
    'betweenness': 'Betweenness (directed)', 'betweenness_undirected': 'Betweenness (undirected)',
    'closeness': 'Closeness', 'eigenvector': 'Eigenvector', 'pagerank': 'PageRank',
    'pagerank_reversed': 'PageRank (reversed)', 'in_degree': 'In-degree (no. of suppliers)',
    'out_degree': 'Out-degree (no. of customers)', 'downstream_reach': 'Downstream reach',
    'upstream_reach': 'Upstream reach', 'end_use_reach': 'End-use firms reached',
    'size': 'Size (output value)', 'stage_cost': 'Stage cost (spend)', 'throughput_value': 'Throughput value',
    'end_use_value_reach': 'End-use value reached',
    'ttr_x_end_use_value': 'TTR x end-use value reached', 'ttr_x_size': 'TTR x size',
    'uncovered_ttr_x_value': 'Uncovered TTR x value at stake',
    'gradient boosting (all features)': 'Gradient boosting', 'gradient boosting (all measures)': 'Gradient boosting',
    'bidirectional GNN (ensemble of 3)': 'Two-way GNN', 'TWIN': 'Digital twin (70% of links mapped)'}
HEUR = {'size', 'ttr_x_size', 'uncovered_ttr_x_value', 'ttr_x_end_use_value', 'stage_cost', 'throughput_value',
        'end_use_value_reach'}


def colour(n):
    return C_TWIN if n == 'TWIN' else C_LEARN if n in NAMES and 'GNN' in NAMES[n] or 'boosting' in n else \
        C_HEUR if n in HEUR else C_NET


def hbar(ax, names, vals, title, xlabel, xlim=(0, 1)):
    order = np.argsort(vals)
    y = np.arange(len(order))
    ax.barh(y, np.array(vals)[order], color=[colour(names[i]) for i in order], height=0.72,
            edgecolor='white', linewidth=1)
    ax.set_yticks(y, [NAMES.get(names[i], names[i]) for i in order], fontsize=8)
    for yi, i in zip(y, order):
        v = vals[i]
        ax.text(max(v, 0) + 0.01, yi, f'{v:.2f}', va='center', fontsize=7.5, color='#333333')
    ax.set_xlim(*xlim); ax.set_xlabel(xlabel, fontsize=8.5); ax.grid(axis='y', visible=False)
    ax.set_title(title, loc='left', fontsize=9.5)


def legend_patches(ax, loc='lower right', twin=True, **kw):
    from matplotlib.patches import Patch
    h = [Patch(color=C_NET, label='Network-science measure'), Patch(color=C_HEUR, label='Practitioner heuristic'),
         Patch(color=C_LEARN, label='Learned model')] + ([Patch(color=C_TWIN, label='Digital twin')] if twin else [])
    ax.legend(handles=h, fontsize=7.5, frameon=False, loc=loc, **kw)


def fig_criticality():
    C = load(f'{R}/criticality.json')
    if not C:
        return
    seeds = list(C)
    panels = [('rei', 'Lost sales to end customers'), ('spill', 'Output lost across the network (up- and downstream)')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    for ax, (t, title) in zip(axes, panels):
        names = list(C[seeds[0]]['measures']) + list(C[seeds[0]]['learned']) + ['TWIN']
        def get(n, s):
            r = C[s]
            v = r['twin'] if n == 'TWIN' else r['learned'].get(n) or r['measures'][n]
            return (v if n == 'TWIN' else v[t])['suppliers']['impact_captured'] if n != 'TWIN' else v[t]['suppliers']['impact_captured']
        vals = [float(np.mean([get(n, s) for s in seeds])) for n in names]
        hbar(ax, names, vals, title, 'Share of the true top-5% impact captured by the method\'s top 5%')
    legend_patches(axes[0])
    fig.suptitle('Which suppliers are critical? Synthetic networks, 1,100 suppliers each, mean of 3 test networks',
                 x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout(); fig.savefig(f'{FIG}/criticality_synthetic.png'); plt.close(fig)



def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def fig_calibration():
    C = load(f'{R}/calibration.json')
    if not C:
        return
    s = np.array([0.25, 0.5, 1.0]); xs = np.linspace(0, 1, 50)
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ax.plot(xs, np.exp(1.931 * xs), color='black', lw=2, label='Arata (2019), Japanese firms: exp(1.93 s)')
    cols = {'1.0': '#d9a0a0', '2.0': '#9ecae1', '2.5': DARK, '3.0': '#6baed6', '4.0': '#c6dbef'}
    for k, c in cols.items():
        if k in C:
            hr = [C[k]['summary'][str(v)]['implied_hr'] for v in s]
            ax.plot(s, hr, marker='o', color=c, lw=2.2 if k == '2.5' else 1.2,
                    label=f'model, liquidity x{k}' + (' (chosen)' if k == '2.5' else ' (stressed scenario)' if k == '1.0' else ''))
    ax.set_yscale('log'); ax.set_xlabel("Share of a supplier's customers that go bankrupt")
    ax.set_ylabel('Hazard ratio of supplier failure')
    ax.set_title('Calibrating supplier failure to measured contagion', loc='left', fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)
    fig.savefig(f'{FIG}/calibration.png'); plt.close(fig)


def fig_strategic():
    cal = load(f'{R}/criticality.json'); st = load('results_stressed/strategic.json')
    if not (cal and st):
        return
    cfg = ['base', 'priority', 'concessions', 'pricing', 'all_strategic']
    lab = ['No strategic\nbehaviour', 'Suppliers serve\nkey customers first', 'Suppliers grant\nconcessions',
           'Suppliers raise\nprices in shortage', 'All three']
    a = [sum(cal[s]['strategic'][c]['total_failures'] for s in cal) for c in cfg]
    b = [sum(st[s][c]['total_failures'] for s in st) for c in cfg]
    x = np.arange(len(cfg)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.bar(x - w / 2 - 0.01, a, w, color=C_LEARN, label='Calibrated liquidity (matches measured contagion)')
    ax.bar(x + w / 2 + 0.01, b, w, color=C_HEUR, label='Stressed economy (liquidity cut to 40%)')
    for xi, v in zip(x, a):
        ax.text(xi - w / 2, v + 3, f'{v:.0f}', ha='center', fontsize=8)
    for xi, v in zip(x, b):
        pct = '' if xi == 0 else f'\n({(v / b[0] - 1) * 100:+.0f}%)'
        ax.text(xi + w / 2, v + 3, f'{v:.0f}{pct}', ha='center', fontsize=8)
    ax.set_xticks(x, lab, fontsize=8); ax.set_ylim(0, max(b) * 1.3); ax.grid(axis='x', visible=False)
    ax.set_ylabel('Bankruptcies caused\n(3,600 single-firm disruptions)', fontsize=8.5)
    ax.set_title('Strategic behaviour changes how many firms fail, not which firms are critical', loc='left', fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc='upper left')
    fig.savefig(f'{FIG}/strategic.png'); plt.close(fig)


def fig_willems():
    W = load(f'{R}/willems.json')
    if not W:
        return
    settings = list(W)
    keep = ['uncovered_ttr_x_value', 'bidirectional GNN (ensemble of 3)', 'gradient boosting (all measures)',
            'throughput_value', 'ttr_x_end_use_value', 'stage_cost', 'betweenness', 'pagerank', 'pagerank_reversed',
            'closeness', 'eigenvector', 'out_degree', 'downstream_reach', 'upstream_reach']
    panels = [('rei', 'Lost sales to end customers'), ('tts', 'Time to survive (shorter = more exposed)')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=False)
    for ax, (t, title) in zip(axes, panels):
        rows = []
        for n in keep:
            g = 'learned' if n in W[settings[0]]['learned'] else 'measures'
            v = [W[s][g][n][t]['upstream']['median_spearman'] for s in settings]
            rows.append((n, v))
        rows.sort(key=lambda r: np.mean(r[1]))
        for y, (n, v) in enumerate(rows):
            ax.plot([min(v), max(v)], [y, y], color='#d0d0d0', lw=3, solid_capstyle='round', zorder=1)
            ax.scatter(v, [y] * len(v), s=34, color=colour(n), edgecolor='white', linewidth=1, zorder=2)
            ax.text(1.06, y, f'{min(v):.2f} to {max(v):.2f}', va='center', fontsize=7.5, color='#333333')
        ax.set_yticks(range(len(rows)), [NAMES.get(n, n) for n, _ in rows], fontsize=8)
        ax.axvline(0, color='#999999', lw=0.8)
        ax.set_xlim(-0.7, 1.4); ax.set_xticks([-0.5, 0, 0.5, 1.0]); ax.grid(axis='y', visible=False)
        ax.spines['bottom'].set_bounds(-0.7, 1.0)
        ax.set_xlabel('Median rank correlation with the stress test, across chains', fontsize=8.5)
        ax.set_title(title, loc='left', fontsize=9.5)
    fig.suptitle('Which stages of a real supply chain are critical? 32 company chains from Willems (2008), non-demand stages\n'
                 'Each dot is one assumption setting (inventory 5, 10 or 20 days; recovery time fixed or from stage time)',
                 x=0.01, ha='left', fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.subplots_adjust(wspace=0.55)
    legend_patches(axes[0], twin=False, loc='upper left', bbox_to_anchor=(-0.35, -0.1), ncol=3)
    fig.savefig(f'{FIG}/willems.png'); plt.close(fig)


if __name__ == '__main__':
    fig_calibration()
    fig_criticality()
    fig_strategic()
    fig_willems()
    print(sorted(os.listdir(FIG)))
