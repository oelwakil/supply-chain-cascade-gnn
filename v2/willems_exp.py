"""Real-network validation on the 38 Willems (2008) supply chains.

Each chain is a company's own model of its supply chain, so the full map is known. For each stage
we run the TTR/TTS stress test with the operational layer of the simulator (one company, so no
inter-firm finance or strategy). We then ask which measures identify critical stages, and whether a
model trained on other companies' chains does better (leave-companies-out cross-validation).

Assumptions (data do not contain them): inventory cover of `inv_days` days at every input, and
either a fixed TTR or a TTR of twice the stage's processing time. Both are varied.

    python willems_exp.py labels      # stress-test labels for every setting
    python willems_exp.py evaluate    # scores, writes results/willems.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import networkx as nx
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from networks import load_willems, willems_network
from sim import Params, simulate

OUT = os.environ.get('OUT_DIR', 'results')
MAX_LABEL = {'base': 400, 'ttr_from_stage_time': 400, 'low_inventory': 150, 'high_inventory': 150}
SETTINGS = {
    'base': dict(inv_days=10.0, ttr_mode='fixed', ttr_fixed=30.0),
    'low_inventory': dict(inv_days=5.0, ttr_mode='fixed', ttr_fixed=30.0),
    'high_inventory': dict(inv_days=20.0, ttr_mode='fixed', ttr_fixed=30.0),
    'ttr_from_stage_time': dict(inv_days=10.0, ttr_mode='stage_time'),
}
COMPANY = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 7, 12: 9, 13: 3, 14: 11, 15: 12, 16: 8,
           17: 13, 18: 14, 19: 13, 20: 15, 21: 16, 22: 17, 23: 18, 24: 19, 25: 20, 26: 21, 27: 22, 28: 23, 29: 24,
           30: 25, 31: 20, 32: 16, 33: 12, 34: 26, 35: 22, 36: 27, 37: 28, 38: 29}   # Willems (2008) Table 1


def label_chain(args):
    k, setting = args
    sd, ll = load_willems()[k]
    net, info = willems_network(sd, ll, **SETTINGS[setting])
    rng = np.random.default_rng(k)
    cap = MAX_LABEL[setting]
    nodes = np.arange(net.N) if net.N <= cap else np.sort(rng.choice(net.N, cap, replace=False))
    P = Params(horizon=150, financial=False)
    endD = net.D[net.end_use].sum()
    rei = np.zeros(len(nodes)); tts = np.zeros(len(nodes))
    bs = max(8, int(200 * 3000 / max(net.E, 1)))
    for b in range(0, len(nodes), bs):
        nb = nodes[b:b + bs]
        rei[b:b + bs] = simulate(net, nb, info['ttr'][nb], P)['pi_end'] / endD
        tts[b:b + bs] = simulate(net, nb, np.full(len(nb), np.inf), P)['tts']
    return dict(chain=k, setting=setting, nodes=nodes, rei=rei, tts=tts)


def stage_features(k, setting='base'):
    sd, ll = load_willems()[k]
    net, info = willems_network(sd, ll, **SETTINGS[setting])
    N = net.N
    G = nx.DiGraph(); G.add_nodes_from(range(N)); G.add_edges_from(zip(net.src.tolist(), net.dst.tolist()))
    U = G.to_undirected()
    down = np.zeros(N); up = np.zeros(N); end_val = np.zeros(N); end_n = np.zeros(N)
    for j in range(N):
        d = nx.descendants(G, j)
        down[j] = len(d); up[j] = len(nx.ancestors(G, j))
        dl = [v for v in d if net.end_use[v]] + ([j] if net.end_use[j] else [])
        end_n[j] = len(dl); end_val[j] = net.D[dl].sum()
    from criticality import eigenvector_undirected
    # shortest cumulative inventory cover (days) from each stage to a demand stage
    cover = np.where(net.end_use, 0.0, np.inf)
    for j in reversed(list(nx.topological_sort(G))):
        if not net.end_use[j]:
            c = [net.inv_days[net.grp[e]] + cover[net.dst[e]] for e in np.where(net.src == j)[0]]
            cover[j] = min(c) if c else np.inf
    meas = dict(
        out_degree=np.array([G.out_degree(i) for i in range(N)], float),
        in_degree=np.array([G.in_degree(i) for i in range(N)], float),
        downstream_reach=down, upstream_reach=up, end_use_reach=end_n,
        end_use_value_reach=end_val,
        betweenness=np.array(list(nx.betweenness_centrality(G, k=min(N, 300), seed=0).values())),
        closeness=np.array(list(nx.closeness_centrality(U).values())) if N <= 1500 else np.zeros(N),
        pagerank=np.array(list(nx.pagerank(G).values())),
        pagerank_reversed=np.array(list(nx.pagerank(G.reverse(copy=True)).values())),
        eigenvector=eigenvector_undirected(N, net.src, net.dst),
        stage_cost=info['stage_cost'],            # 'spend' at the stage
        throughput_value=net.V,                   # value flowing through the stage
        ttr_x_end_use_value=info['ttr'] * end_val,
        uncovered_ttr_x_value=np.maximum(info['ttr'] - cover, 0) * end_val,
    )
    cls = np.array([{'Dist': 0, 'Manuf': 1, 'Part': 2, 'Retail': 3, 'Trans': 4}.get(str(c), 0) for c in info['classification']])
    x = np.stack([np.log1p(meas['out_degree']), np.log1p(meas['in_degree']), np.log1p(down), np.log1p(up),
                  np.log1p(end_n), np.log1p(end_val / max(net.D.sum(), 1e-9) * 1000), meas['betweenness'] * 100,
                  meas['closeness'], meas['pagerank'] * N, meas['pagerank_reversed'] * N, meas['eigenvector'],
                  np.log1p(info['stage_cost']), np.log1p(info['stage_time']), np.log1p(net.V / net.V.sum() * N),
                  np.log1p(info['ttr'])] + [cls == c for c in range(5)], 1).astype(np.float32)
    return net, info, meas, x


def score(s, y, top=0.1):
    k = max(1, int(round(top * len(y))))
    tt = np.argsort(-y, kind='stable')[:k]; tp = np.argsort(-s, kind='stable')[:k]
    yy = y - y.min()
    rho = spearmanr(s, y).statistic
    return dict(spearman=float(rho) if np.isfinite(rho) else np.nan,
                impact_captured=float(yy[tp].sum() / max(yy[tt].sum(), 1e-12)))


def evaluate(setting='base'):
    from evaluate import BiGNN
    import torch.nn.functional as F
    labs = {}
    for k in range(1, 39):
        p = f'{OUT}/willems_{setting}_{k}.npy'
        if os.path.exists(p):
            labs[k] = np.load(p, allow_pickle=True).item()
    feats = {k: stage_features(k, setting) for k in labs}
    targets = {'rei': lambda d: d['rei'], 'tts': lambda d: -d['tts']}   # higher = more critical
    # headline population: upstream stages (not the demand stages themselves, whose own lost sales
    # would otherwise dominate the impact). A chain is scored if it has >= 20 labelled upstream stages.
    up = {k: ~feats[k][0].end_use[labs[k]['nodes']] for k in labs}
    usable = [k for k in labs if up[k].sum() >= 20]
    res = {'measures': {}, 'learned': {}, 'chains': usable, 'zero_rei_share': {}, 'spend_vs_rei': {},
           'n_upstream_labelled': {k: int(up[k].sum()) for k in usable}}

    def chain_scores(pred_of, fy):
        out = {}
        for pop in ('upstream', 'all'):
            sc = []
            for k in usable:
                msk = up[k] if pop == 'upstream' else np.ones(len(up[k]), bool)
                y = fy(labs[k])[msk]
                sc.append(score(pred_of(k)[msk], y) if np.ptp(y) > 0 else dict(spearman=np.nan, impact_captured=np.nan))
            vals = [d['spearman'] for d in sc]; caps = [d['impact_captured'] for d in sc]
            out[pop] = dict(median_spearman=float(np.nanmedian(vals)), mean_spearman=float(np.nanmean(vals)),
                            mean_impact_captured=float(np.nanmean(caps)), n_chains=int(np.isfinite(vals).sum()),
                            per_chain=[None if not np.isfinite(v) else v for v in vals])
        return out

    for t, fy in targets.items():
        for name in feats[usable[0]][2]:
            res['measures'].setdefault(name, {})[t] = chain_scores(lambda k: feats[k][2][name][labs[k]['nodes']], fy)
    for k in usable:
        r = labs[k]['rei'][up[k]]
        res['zero_rei_share'][k] = float(np.mean(r == 0))
        res['spend_vs_rei'][k] = float(spearmanr(feats[k][2]['stage_cost'][labs[k]['nodes']][up[k]], r).statistic) if np.ptp(r) > 0 else None
    # leave-companies-out cross-validation for learned models
    groups = np.array([COMPANY[k] for k in usable])
    gkf = GroupKFold(n_splits=5)
    for t, fy in targets.items():
        pred_gbm, pred_gnn = {}, {}
        for tr_idx, te_idx in gkf.split(usable, groups=groups):
            trk = [usable[i] for i in tr_idx]; tek = [usable[i] for i in te_idx]
            Xtr = np.concatenate([feats[k][3][labs[k]['nodes']] for k in trk])
            ytr = np.concatenate([np.log1p(1000 * labs[k]['rei']) if t == 'rei' else -labs[k]['tts'] / 150 for k in trk])
            gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(Xtr, ytr)
            # GNN on whole training chains (labelled nodes masked)
            xs, eis, ys, ms, off = [], [], [], [], 0
            for k in trk:
                net = feats[k][0]; x = feats[k][3]
                y = np.zeros(net.N, np.float32); m = np.zeros(net.N, bool)
                y[labs[k]['nodes']] = np.log1p(1000 * labs[k]['rei']) if t == 'rei' else -labs[k]['tts'] / 150
                m[labs[k]['nodes']] = True
                xs.append(x); eis.append(np.stack([net.src, net.dst]) + off); ys.append(y); ms.append(m); off += net.N
            X = torch.tensor(np.concatenate(xs)); EI = torch.tensor(np.concatenate(eis, 1), dtype=torch.long)
            Y = torch.tensor(np.concatenate(ys)); M = torch.tensor(np.concatenate(ms))
            mu, sdv = Y[M].mean(), Y[M].std() + 1e-6
            preds = {k: [] for k in tek}
            for mi in range(3):
                torch.manual_seed(mi)
                model = BiGNN(X.shape[1], n_out=1); opt = torch.optim.Adam(model.parameters(), 3e-3, weight_decay=1e-5)
                for ep in range(250):
                    model.train()
                    loss = F.mse_loss(model(X, EI)[M, 0], (Y[M] - mu) / sdv)
                    opt.zero_grad(); loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    for k in tek:
                        net = feats[k][0]
                        out = model(torch.tensor(feats[k][3]), torch.tensor(np.stack([net.src, net.dst]), dtype=torch.long))[:, 0]
                        preds[k].append(out.numpy()[labs[k]['nodes']])
            for k in tek:
                pred_gbm[k] = gbm.predict(feats[k][3][labs[k]['nodes']])
                pred_gnn[k] = np.mean(preds[k], 0)
        for name, pred in (('gradient boosting (all measures)', pred_gbm), ('bidirectional GNN (ensemble of 3)', pred_gnn)):
            res['learned'].setdefault(name, {})[t] = chain_scores(lambda k: pred[k], fy)
    return res


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'labels'
    os.makedirs(OUT, exist_ok=True)
    if stage == 'labels':
        settings = sys.argv[2:] or list(SETTINGS)
        jobs = [(k, s) for s in settings for k in range(38, 0, -1)]
        with Pool(int(os.environ.get('PROCS', '2'))) as pool:
            for r in pool.imap_unordered(label_chain, jobs):
                np.save(f"{OUT}/willems_{r['setting']}_{r['chain']}.npy", r, allow_pickle=True)
                print('chain', r['chain'], r['setting'], len(r['nodes']), flush=True)
    else:
        out = {s: evaluate(s) for s in (sys.argv[2:] or list(SETTINGS))}
        json.dump(out, open(f'{OUT}/willems.json', 'w'), indent=1)
        for s, r in out.items():
            print(s, {n: round(v['rei']['upstream']['median_spearman'], 2) for n, v in {**r['measures'], **r['learned']}.items()})
