"""Train learned predictors and score every method against the stress-test labels.

    python evaluate.py         # reads results/labels_*.npy, writes results/criticality.json

Targets (all from the stress test of each node):
  rei   : end-use sales lost, in days of total end-use sales (Simchi-Levi et al. 2015 performance impact)
  spill : output lost by the rest of the network, upstream and downstream, as a share of total output
          (system output loss minus the focal firm's own output during its shutdown)
  tts   : days until end-use sales first fall when the node is down indefinitely (lower = more exposed)
Scores are reported for suppliers (every firm except end-use firms; the question Ford asked) and for
all firms.
"""
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from torch_geometric.nn import SAGEConv

from criticality import CASH_SCALE, OUT, gnn_inputs, node_table, structural
from networks import make_synthetic

TARGETS = ('rei', 'spill', 'tts')
H = 150
TOP = 0.05   # top 5% of nodes = the shortlist a risk team would act on


def transform(t, y):
    return {'rei': np.log1p(100 * y), 'spill': np.log1p(1e4 * y), 'tts': -y / H}[t]


def derive(lab, net, info):
    """Add the spillover target to every config of a label dict (in place)."""
    n = lab['nodes']
    own = net.V[n] * np.minimum(info['ttr'][n], H) / (net.V.sum() * H)
    for c in lab:
        if isinstance(lab[c], dict) and 'sys' in lab[c]:
            lab[c]['spill'] = np.maximum(lab[c]['sys'] - own, 0)
    return lab


def risk_order(t, y):
    """Higher = more critical (TTS is inverted: surviving less long is riskier)."""
    return -y if t == 'tts' else y


# ------------------------------------------------------------------ GNN with messages in both directions
def make_conv(conv, hid):
    """One message-passing layer. 'sage': GraphSAGE, mean over neighbours (the default used for the
    headline results); 'sage_max': GraphSAGE, max over neighbours; 'gatv2': graph attention (GATv2,
    4 heads), which can learn to weight one critical neighbour above the rest."""
    if conv == 'sage':
        return SAGEConv(hid, hid)
    if conv == 'sage_max':
        return SAGEConv(hid, hid, aggr='max')
    if conv == 'gatv2':
        from torch_geometric.nn import GATv2Conv
        return GATv2Conv(hid, hid // 4, heads=4, add_self_loops=False)
    raise ValueError(conv)


class BiGNN(nn.Module):
    def __init__(self, fin, hid=64, L=4, n_out=len(TARGETS), conv='sage'):
        super().__init__()
        self.inp = nn.Linear(fin, hid)
        self.fwd = nn.ModuleList([make_conv(conv, hid) for _ in range(L)])   # supplier -> buyer
        self.rev = nn.ModuleList([make_conv(conv, hid) for _ in range(L)])   # buyer -> supplier
        self.norm = nn.ModuleList([nn.LayerNorm(hid) for _ in range(L)])
        self.out = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, n_out))

    def forward(self, x, ei):
        h = F.relu(self.inp(x)); er = ei.flip(0)
        for c1, c2, n in zip(self.fwd, self.rev, self.norm):
            h = n(h + F.relu(c1(h, ei) + c2(h, er)))
        return self.out(h)


def stack(items):
    xs, eis, ys, ms, off = [], [], [], [], 0
    for x, ei, y, m in items:
        xs.append(x); eis.append(ei + off); ys.append(y); ms.append(m); off += len(x)
    return (torch.tensor(np.concatenate(xs)), torch.tensor(np.concatenate(eis, 1), dtype=torch.long),
            torch.tensor(np.concatenate(ys), dtype=torch.float32), torch.tensor(np.concatenate(ms)))


def train_gnn(train, val, seed, epochs=300, conv='sage'):
    torch.manual_seed(seed)
    x, ei, y, m = stack(train); xv, eiv, yv, mv = stack([val])
    mu, sd = y[m].mean(0), y[m].std(0) + 1e-6
    model = BiGNN(x.shape[1], conv=conv); opt = torch.optim.Adam(model.parameters(), 3e-3, weight_decay=1e-5)
    best, state = -9, None
    for ep in range(epochs):
        model.train()
        loss = F.mse_loss(model(x, ei)[m], (y[m] - mu) / sd)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 9:
            model.eval()
            with torch.no_grad():
                p = model(xv, eiv)[mv].numpy(); yy = yv[mv].numpy()
            rho = np.nanmean([spearmanr(p[:, k], yy[:, k]).statistic for k in range(3)])
            if rho > best:
                best, state = rho, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    return model, mu, sd, best


def metrics(score, truth, t):
    s = np.asarray(score, float); y = risk_order(t, np.asarray(truth, float))
    k = max(1, int(round(TOP * len(y))))
    top_true = np.argsort(-y, kind='stable')[:k]; top_pred = np.argsort(-s, kind='stable')[:k]
    yy = y - y.min()
    return dict(spearman=float(spearmanr(s, y).statistic),
                top_overlap=len(set(top_true) & set(top_pred)) / k,
                impact_captured=float(yy[top_pred].sum() / max(yy[top_true].sum(), 1e-12)))


def load(role):
    out = {}
    for p in sorted(glob.glob(f'{OUT}/labels_{role}_*.npy')):
        d = np.load(p, allow_pickle=True).item(); out[d['seed']] = d
    return out


def strategic_summary(lab):
    """How much do strategic behaviours change outcomes and rankings?"""
    strat = {}
    ST = ('rei', 'spill')
    for c in ('base', 'priority', 'concessions', 'pricing', 'all_strategic'):
        L = lab[c]
        strat[c] = dict(mean={t: float(np.mean(L[t])) for t in (*ST, 'fails')},
                        total_failures=float(np.sum(L['fails'])),
                        share_nodes_causing_failures=float(np.mean(L['fails'] > 0)))
        if c != 'base':
            strat[c]['rank_spearman_vs_base'] = {t: float(spearmanr(L[t], lab['base'][t]).statistic) for t in ST}
    return strat


def per_seed(test_seed, train_seeds, val_seed, tr, va, te):
    nets = {}
    for s in [*train_seeds, val_seed, test_seed]:
        net, info = make_synthetic(s, cash_scale=CASH_SCALE)
        nets[s] = (net, info, structural(net, info))
    for s in train_seeds:
        derive(tr[s], *nets[s][:2])
    derive(va[val_seed], *nets[val_seed][:2])
    derive(te[test_seed], *nets[test_seed][:2])

    def graph_item(s, lab):
        net, info, _ = nets[s]
        x, ei = gnn_inputs(net, info)
        y = np.zeros((net.N, len(TARGETS)), np.float32); m = np.zeros(net.N, bool)
        if lab is not None:
            for k, t in enumerate(TARGETS):
                y[lab['nodes'], k] = transform(t, lab['base'][t])
            m[lab['nodes']] = True
        return x, ei, y, m

    net, info, S = nets[test_seed]
    lab = te[test_seed]; nodes = lab['nodes']
    pops = {'suppliers': info['tiers'][nodes] > 0, 'all': np.ones(len(nodes), bool)}

    def score(v, y, t):
        return {p: metrics(np.asarray(v)[k], np.asarray(y)[k], t) for p, k in pops.items()}

    res = {'measures': {}, 'learned': {}, 'twin': {}}
    # single network-science measures (and simple heuristics)
    for name, v in S.items():
        res['measures'][name] = {t: score(v[nodes], lab['base'][t], t) for t in TARGETS}
    # gradient boosting on attributes + all measures
    Xtr = np.concatenate([node_table(nets[s][0], nets[s][1], nets[s][2])[tr[s]['nodes']] for s in train_seeds])
    Xte = node_table(net, info, S)[nodes]
    gbm = {}
    for t in TARGETS:
        ytr = np.concatenate([transform(t, tr[s]['base'][t]) for s in train_seeds])
        mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(Xtr, ytr)
        gbm[t] = mdl.predict(Xte)
    res['learned']['gradient boosting (all features)'] = {t: score(gbm[t], lab['base'][t], t) for t in TARGETS}
    # bidirectional GNN ensemble
    train_items = [graph_item(s, tr[s]) for s in train_seeds]
    val_item = graph_item(val_seed, va[val_seed])
    preds = []
    for mi in range(3):
        model, mu, sd, best = train_gnn(train_items, val_item, seed=100 * test_seed + mi)
        x, ei, _, _ = stack([graph_item(test_seed, None)])
        with torch.no_grad():
            preds.append((model(x, ei) * sd + mu).numpy())
    P = np.mean(preds, 0)[nodes]
    res['learned']['bidirectional GNN (ensemble of 3)'] = {t: score(P[:, k], lab['base'][t], t) for k, t in enumerate(TARGETS)}
    # digital twin: the stress test re-run on only the mapped links (true parameters)
    res['twin'] = {t: score(risk_order(t, lab['twin'][t]), lab['base'][t], t) for t in TARGETS}
    # how much do strategic behaviours change outcomes and rankings?
    res['strategic'] = strategic_summary(lab)
    res['label_summary'] = {p: {t: dict(zero_share=float(np.mean(lab['base'][t][k] == 0)),
                                         nonzero_or_finite_share=float(np.mean(lab['base'][t][k] > 0)) if t != 'tts' else float(np.mean(lab['base'][t][k] < H)),
                                         q50=float(np.quantile(lab['base'][t][k], .5)),
                                         q99=float(np.quantile(lab['base'][t][k], .99))) for t in TARGETS}
                            for p, k in pops.items()}
    sup = pops['suppliers']
    res['spend_vs_impact_spearman'] = {t: float(spearmanr(net.V[nodes][sup], lab['base'][t][sup]).statistic) for t in ('rei', 'spill')}
    res['ttr_gt_tts_share_suppliers'] = float(np.mean(info['ttr'][nodes][sup] > lab['base']['tts'][sup]))
    return res


if __name__ == '__main__':
    tr, va, te = load('train'), load('val'), load('test')
    if not tr:   # e.g. the stressed regime: only test networks, strategic comparison only
        out = {}
        for s in sorted(te):
            net, info = make_synthetic(s, cash_scale=CASH_SCALE)
            out[f'seed{s - 3000}'] = strategic_summary(derive(te[s], net, info))
        json.dump(out, open(f'{OUT}/strategic.json', 'w'), indent=1)
        raise SystemExit
    out = {}
    for s in sorted(te):
        k = s - 3000
        train_seeds = [1000 + 10 * k + i for i in range(5)]
        out[f'seed{k}'] = per_seed(s, train_seeds, 2000 + k, tr, va, te)
        print('done seed', k, flush=True)
        json.dump(out, open(f'{OUT}/criticality.json', 'w'), indent=1)
