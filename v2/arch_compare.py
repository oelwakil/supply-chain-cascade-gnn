"""Does the choice of graph neural network matter? GraphSAGE (mean) vs GraphSAGE (max) vs GATv2.

Each architecture is trained exactly as the headline model is: same features, folds, seeds, epochs,
optimizer and ensemble of 3, messages in both directions. Only the message-passing layer differs.

    python arch_compare.py features     # cache Willems stage features (once)
    python arch_compare.py run          # -> results/arch_compare.json
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

ARCHS = ('sage', 'sage_max', 'gatv2')
OUT = os.environ.get('OUT_DIR', 'results')
CACHE = os.path.join(OUT, 'willems_features_{}.pkl')


# ------------------------------------------------------------------ real chains (Willems 2008)
def cache_features(setting):
    from willems_exp import stage_features
    labs = {}
    for k in range(1, 39):
        p = f'{OUT}/willems_{setting}_{k}.npy'
        if os.path.exists(p):
            labs[k] = np.load(p, allow_pickle=True).item()
    feats = {}
    for k in labs:
        net, info, meas, x = stage_features(k, setting)
        feats[k] = dict(x=x, ei=np.stack([net.src, net.dst]), end_use=net.end_use, N=net.N)
    pickle.dump(dict(labs=labs, feats=feats), open(CACHE.format(setting), 'wb'))
    return setting


def willems_job(args):
    setting, arch = args
    torch.set_num_threads(1)
    from evaluate import BiGNN
    from willems_exp import COMPANY, score
    D = pickle.load(open(CACHE.format(setting), 'rb'))
    labs, feats = D['labs'], D['feats']
    up = {k: ~feats[k]['end_use'][labs[k]['nodes']] for k in labs}
    usable = [k for k in labs if up[k].sum() >= 20]
    groups = np.array([COMPANY[k] for k in usable])
    targets = {'rei': lambda d: d['rei'], 'tts': lambda d: -d['tts']}
    out = {}
    t0 = time.time()
    for t, fy in targets.items():
        pred = {}
        for tr_idx, te_idx in GroupKFold(n_splits=5).split(usable, groups=groups):
            trk = [usable[i] for i in tr_idx]; tek = [usable[i] for i in te_idx]
            xs, eis, ys, ms, off = [], [], [], [], 0
            for k in trk:
                f = feats[k]
                y = np.zeros(f['N'], np.float32); m = np.zeros(f['N'], bool)
                y[labs[k]['nodes']] = np.log1p(1000 * labs[k]['rei']) if t == 'rei' else -labs[k]['tts'] / 150
                m[labs[k]['nodes']] = True
                xs.append(f['x']); eis.append(f['ei'] + off); ys.append(y); ms.append(m); off += f['N']
            X = torch.tensor(np.concatenate(xs)); EI = torch.tensor(np.concatenate(eis, 1), dtype=torch.long)
            Y = torch.tensor(np.concatenate(ys)); M = torch.tensor(np.concatenate(ms))
            mu, sdv = Y[M].mean(), Y[M].std() + 1e-6
            preds = {k: [] for k in tek}
            for mi in range(3):
                torch.manual_seed(mi)
                model = BiGNN(X.shape[1], n_out=1, conv=arch)
                opt = torch.optim.Adam(model.parameters(), 3e-3, weight_decay=1e-5)
                for ep in range(250):
                    model.train()
                    loss = F.mse_loss(model(X, EI)[M, 0], (Y[M] - mu) / sdv)
                    opt.zero_grad(); loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    for k in tek:
                        o = model(torch.tensor(feats[k]['x']), torch.tensor(feats[k]['ei'], dtype=torch.long))[:, 0]
                        preds[k].append(o.numpy()[labs[k]['nodes']])
            for k in tek:
                pred[k] = np.mean(preds[k], 0)
        res = {}
        for pop in ('upstream', 'all'):
            sc = []
            for k in usable:
                msk = up[k] if pop == 'upstream' else np.ones(len(up[k]), bool)
                y = fy(labs[k])[msk]
                sc.append(score(pred[k][msk], y) if np.ptp(y) > 0 else dict(spearman=np.nan, impact_captured=np.nan))
            v = np.array([d['spearman'] for d in sc], float); c = np.array([d['impact_captured'] for d in sc], float)
            res[pop] = dict(median_spearman=float(np.nanmedian(v)), mean_spearman=float(np.nanmean(v)),
                            mean_impact_captured=float(np.nanmean(c)), n_chains=int(np.isfinite(v).sum()),
                            per_chain=[None if not np.isfinite(a) else float(a) for a in v])
        out[t] = res
    print(f'willems {setting} {arch}: {time.time()-t0:.0f}s  rei {out["rei"]["upstream"]["median_spearman"]:.3f}'
          f'  tts {out["tts"]["upstream"]["median_spearman"]:.3f}', flush=True)
    return ('willems', setting, arch, out)


# ------------------------------------------------------------------ synthetic networks
def synthetic_job(args):
    k, arch = args
    torch.set_num_threads(1)
    from criticality import CASH_SCALE, gnn_inputs
    from evaluate import TARGETS, derive, load, metrics, stack, train_gnn, transform
    from networks import make_synthetic
    test_seed = 3000 + k; train_seeds = [1000 + 10 * k + i for i in range(5)]; val_seed = 2000 + k
    tr, va, te = load('train'), load('val'), load('test')
    nets = {s: make_synthetic(s, cash_scale=CASH_SCALE) for s in [*train_seeds, val_seed, test_seed]}
    for s, lab in [*[(s, tr[s]) for s in train_seeds], (val_seed, va[val_seed]), (test_seed, te[test_seed])]:
        derive(lab, *nets[s])

    def item(s, lab):
        net, info = nets[s]
        x, ei = gnn_inputs(net, info)
        y = np.zeros((net.N, len(TARGETS)), np.float32); m = np.zeros(net.N, bool)
        if lab is not None:
            for j, t in enumerate(TARGETS):
                y[lab['nodes'], j] = transform(t, lab['base'][t])
            m[lab['nodes']] = True
        return x, ei, y, m

    t0 = time.time()
    train_items = [item(s, tr[s]) for s in train_seeds]; val_item = item(val_seed, va[val_seed])
    preds = []
    for mi in range(3):
        model, mu, sd, _ = train_gnn(train_items, val_item, seed=100 * test_seed + mi, conv=arch)
        x, ei, _, _ = stack([item(test_seed, None)])
        with torch.no_grad():
            preds.append((model(x, ei) * sd + mu).numpy())
    lab = te[test_seed]; nodes = lab['nodes']; info = nets[test_seed][1]
    P = np.mean(preds, 0)[nodes]
    sup = info['tiers'][nodes] > 0
    out = {t: {'suppliers': metrics(P[sup, j], lab['base'][t][sup], t),
               'all': metrics(P[:, j], lab['base'][t], t)} for j, t in enumerate(TARGETS)}
    print(f'synthetic seed{k} {arch}: {time.time()-t0:.0f}s  rei cap {out["rei"]["suppliers"]["impact_captured"]:.3f}', flush=True)
    return ('synthetic', f'seed{k}', arch, out)


if __name__ == '__main__':
    from willems_exp import SETTINGS
    stage = sys.argv[1] if len(sys.argv) > 1 else 'run'
    procs = int(os.environ.get('PROCS', '2'))
    if stage == 'features':
        with Pool(procs) as pool:
            for s in pool.imap_unordered(cache_features, list(SETTINGS)):
                print('cached', s, flush=True)
    if stage == 'run':
        res = {'willems': {}, 'synthetic': {}}
        if os.path.exists(f'{OUT}/arch_compare.json'):          # resume: skip jobs already saved
            res = json.load(open(f'{OUT}/arch_compare.json'))
        done = lambda kind, key, a: a in res[kind].get(key, {})
        order = ('gatv2', 'sage_max', 'sage')
        jobs = [(s, a) for a in order for s in SETTINGS if not done('willems', s, a)]
        sjobs = [(k, a) for a in order for k in (0, 1, 2) if not done('synthetic', f'seed{k}', a)]
        with Pool(procs) as pool:
            for fn, js in ((synthetic_job, sjobs), (willems_job, jobs)):
                for kind, key, arch, out in pool.imap_unordered(fn, js):
                    res[kind].setdefault(key, {})[arch] = out
                    json.dump(res, open(f'{OUT}/arch_compare.json', 'w'), indent=1)   # saved as results arrive
        print('wrote', f'{OUT}/arch_compare.json')
