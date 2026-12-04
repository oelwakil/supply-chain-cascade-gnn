"""Which nodes are critical? Stress-test labels, network-science measures, and learned models.

For every node of a network we run the stress test of Simchi-Levi et al. (2015): disrupt the node
for its time-to-recover (TTR) and record the impact, and disrupt it indefinitely to find the
time-to-survive (TTS). Targets:
  rei   : end-use sales lost over the disruption, in days of total end-use sales (performance impact;
          normalised by the maximum it becomes the risk-exposure index)
  sys   : average share of all firms' output lost (system-wide, captures upstream damage too;
          close in spirit to the ESRI of Diem et al. 2022)
  tts   : days until end-use output first falls (lower = more exposed)
  fails : number of other firms that go bankrupt

Predictors see only the observed network (a share of true links is hidden).
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import networkx as nx
import numpy as np

from networks import make_synthetic
from sim import Network, Params, simulate

CASH_SCALE = float(os.environ.get('CASH_SCALE', '2.5'))   # calibrated to Arata (2019); see calibrate.py
OUT = os.environ.get('OUT_DIR', 'results')
BATCH = 160


# ------------------------------------------------------------------ labels
def stress_labels(net, ttr, nodes, P, need_tts=True):
    rei, sysl, tts, fails = (np.zeros(len(nodes)) for _ in range(4))
    endD = net.D[net.end_use].sum()
    for b in range(0, len(nodes), BATCH):
        nb = nodes[b:b + BATCH]
        r = simulate(net, nb, ttr[nb], P)
        rei[b:b + BATCH] = r['pi_end'] / endD
        sysl[b:b + BATCH] = r['out_loss']
        fails[b:b + BATCH] = r['n_failed']
        tts[b:b + BATCH] = simulate(net, nb, np.full(len(nb), np.inf), P)['tts'] if need_tts else np.nan
    return dict(rei=rei, sys=sysl, tts=tts, fails=fails)


def params_for(config):
    base = dict(allocation='proportional', concessions=False, pricing=False)
    if config == 'priority': base['allocation'] = 'priority'
    if config == 'concessions': base['concessions'] = True
    if config == 'pricing': base['pricing'] = True
    if config == 'all_strategic': base.update(allocation='priority', concessions=True, pricing=True)
    return Params(**base)


def observed_network(net, info):
    """The 'digital twin' an analyst could build: true parameters, but only the mapped links."""
    m = info['obs_mask']
    grp_old = net.grp[m]
    used = np.unique(grp_old)
    remap = -np.ones(net.G, int); remap[used] = np.arange(len(used))
    f = net.f[m]
    # unmapped inputs disappear from the twin, and so do unmapped customers: their sales count as external
    sold_obs = np.bincount(net.src[m], weights=f, minlength=net.N)
    sold_true = np.bincount(net.src, weights=net.f, minlength=net.N)
    D = net.D + (sold_true - sold_obs)
    return Network(V=net.V, D=D, end_use=net.end_use, src=net.src[m], dst=net.dst[m], grp=remap[grp_old], f=f,
                   grp_buyer=net.grp_buyer[used], essential=net.essential[used], inv_days=net.inv_days[used],
                   replace_days=net.replace_days[used], margin=net.margin, opm=net.opm, cash0=net.cash0,
                   state=net.state, rho_max=net.rho_max, market_power=net.market_power)


def label_job(args):
    seed, role, n_label, configs = args
    net, info = make_synthetic(seed, cash_scale=CASH_SCALE)
    rng = np.random.default_rng(seed + 7)
    nodes = np.arange(net.N) if n_label >= net.N else np.sort(rng.choice(net.N, n_label, replace=False))
    out = dict(seed=seed, role=role, nodes=nodes)
    for c in configs:
        t = time.time()
        # strategic variants: impact and failures only (time-to-survive is measured in the base config)
        out[c] = stress_labels(net, info['ttr'], nodes, params_for(c), need_tts=(c == 'base'))
        print(f'   net {seed} ({role}) config {c}: {time.time()-t:.0f}s', flush=True)
    if role == 'test' and not os.environ.get('SKIP_TWIN'):
        out['twin'] = stress_labels(observed_network(net, info), info['ttr'], nodes, params_for('base'))
    return out


# ------------------------------------------------------------------ features on the observed graph
def eigenvector_undirected(N, src, dst):
    """Leading eigenvector of the undirected adjacency matrix (well defined on disconnected graphs:
    nodes outside the dominant component get scores near zero)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    A = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(N, N)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    if A.nnz == 0:
        return np.zeros(N)
    _, v = eigsh(A, k=1, which='LA')
    return np.abs(v[:, 0])

def structural(net, info):
    N = net.N; m = info['obs_mask']
    G = nx.DiGraph(); G.add_nodes_from(range(N))
    G.add_edges_from(zip(net.src[m].tolist(), net.dst[m].tolist()))
    end = net.end_use
    down = np.zeros(N); up = np.zeros(N); down_end = np.zeros(N); down_end_val = np.zeros(N)
    for j in range(N):
        d = nx.descendants(G, j); a = nx.ancestors(G, j)
        down[j] = len(d); up[j] = len(a)
        dl = [v for v in d if end[v]]
        down_end[j] = len(dl); down_end_val[j] = net.D[dl].sum() if dl else 0.0
    U = G.to_undirected()
    # practitioner heuristic in the spirit of Simchi-Levi et al. (2015): recovery time not covered by
    # the inventory held downstream, times the end-use sales at stake. cover(i) = shortest cumulative
    # inventory cover (days) on any mapped path from i to an end-use firm.
    cover = np.full(N, np.inf); cover[end] = 0.0
    ms, md, mg = net.src[m], net.dst[m], net.grp[m]
    out_e = {}
    for e in range(len(ms)):
        out_e.setdefault(ms[e], []).append(e)
    for j in reversed(list(nx.topological_sort(G))):
        if end[j]:
            continue
        c = [net.inv_days[mg[e]] + cover[md[e]] for e in out_e.get(j, [])]
        cover[j] = min(c) if c else np.inf
    at_stake = down_end_val + np.where(end, net.D, 0.0)
    gap = np.maximum(info['ttr'] - np.where(np.isfinite(cover), cover, info['ttr']), 0)
    feats = dict(
        out_degree=np.array([G.out_degree(i) for i in range(N)], float),
        in_degree=np.array([G.in_degree(i) for i in range(N)], float),
        downstream_reach=down, upstream_reach=up, end_use_reach=down_end,
        betweenness=np.array(list(nx.betweenness_centrality(G).values())),
        betweenness_undirected=np.array(list(nx.betweenness_centrality(U).values())),
        closeness=np.array(list(nx.closeness_centrality(U).values())),
        pagerank=np.array(list(nx.pagerank(G).values())),
        pagerank_reversed=np.array(list(nx.pagerank(G.reverse(copy=True)).values())),
        eigenvector=eigenvector_undirected(N, net.src[m], net.dst[m]),
        size=net.V.copy(),
        ttr_x_end_use_value=info['ttr'] * down_end_val,
        uncovered_ttr_x_value=gap * at_stake,
        ttr_x_size=info['ttr'] * net.V,
    )
    return feats


def node_table(net, info, S):
    """Tabular features: attributes plus every structural measure (for gradient boosting)."""
    N = net.N
    inv_own = np.bincount(net.grp_buyer, weights=net.inv_days, minlength=N) / np.maximum(np.bincount(net.grp_buyer, minlength=N), 1)
    cols = [np.log(net.V), np.log(info['ttr']), inv_own, info['credit'], net.state.astype(float),
            info['tiers'], info['sector'], info['region'], info['ext_share']]
    cols += [np.log1p(v) if k not in ('betweenness', 'betweenness_undirected', 'closeness', 'pagerank', 'pagerank_reversed', 'eigenvector')
             else v * 100 for k, v in S.items()]
    return np.stack(cols, 1).astype(np.float32)


def gnn_inputs(net, info):
    N = net.N; m = info['obs_mask']
    inv_own = np.bincount(net.grp_buyer, weights=net.inv_days, minlength=N) / np.maximum(np.bincount(net.grp_buyer, minlength=N), 1)
    indeg = np.bincount(net.dst[m], minlength=N); outdeg = np.bincount(net.src[m], minlength=N)
    x = np.concatenate([np.log(net.V)[:, None] / 5, np.log(info['ttr'])[:, None] / 4, inv_own[:, None] / 30,
                        np.eye(3)[info['credit']], net.state[:, None].astype(float), np.eye(5)[info['tiers']],
                        np.eye(6)[info['sector']], np.eye(8)[info['region']], info['ext_share'][:, None],
                        np.log1p(indeg)[:, None], np.log1p(outdeg)[:, None]], 1).astype(np.float32)
    return x, np.stack([net.src[m], net.dst[m]])


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'labels'
    os.makedirs(OUT, exist_ok=True)
    if stage == 'labels':
        seeds = (0, 1, 2)
        n_train = 5
        configs_test = ['base', 'priority', 'concessions', 'pricing', 'all_strategic']
        jobs = []
        for s in seeds:
            jobs += [(1000 + 10 * s + i, 'train', 600, ['base']) for i in range(n_train)]
            jobs += [(2000 + s, 'val', 600, ['base'])]
            jobs += [(3000 + s, 'test', 10 ** 9, configs_test)]
        jobs.sort(key=lambda j: j[1] != 'test')  # long test jobs first
        with Pool(2) as pool:
            for res in pool.imap_unordered(label_job, jobs):
                np.save(f"{OUT}/labels_{res['role']}_{res['seed']}.npy", res, allow_pickle=True)
                print('saved', res['role'], res['seed'], flush=True)
    if stage == 'labels_test_only':   # e.g. the stressed-economy regime: test networks only
        configs_test = ['base', 'priority', 'concessions', 'pricing', 'all_strategic']
        jobs = [(3000 + s, 'test', 10 ** 9, configs_test) for s in (0, 1, 2)]
        with Pool(2) as pool:
            for res in pool.imap_unordered(label_job, jobs):
                np.save(f"{OUT}/labels_{res['role']}_{res['seed']}.npy", res, allow_pickle=True)
                print('saved', res['role'], res['seed'], flush=True)
