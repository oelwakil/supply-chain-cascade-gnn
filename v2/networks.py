"""Network builders: synthetic multi-tier firm networks, and the real Willems (2008) chains."""
import os

import numpy as np

from sim import Network

TIER_SIZES = (100, 200, 300, 350, 250)   # tier 0 = end-use firms (OEMs) ... tier 4 = raw inputs
N_SECTORS = 6
N_REGIONS = 8


# ---------------------------------------------------------------------------------- synthetic
def make_synthetic(seed, obs_frac=0.7, cash_scale=1.0, tier_sizes=TIER_SIZES):
    """Firm-level network with value flows, inventory, recovery times and balance sheets.

    Every number that is not structural is drawn from a stated distribution; see README for the
    sources each range follows. Returns (Network, info dict with node attributes and observed edges).
    """
    rng = np.random.default_rng(seed)
    tiers = np.concatenate([np.full(n, t) for t, n in enumerate(tier_sizes)])
    N = len(tiers)
    sector = rng.integers(0, N_SECTORS, N)
    region = rng.integers(0, N_REGIONS, N)
    for t in (3, 4):  # upstream tiers are regionally concentrated
        idx = np.where(tiers == t)[0]
        region[idx] = rng.choice(N_REGIONS, len(idx), p=rng.dirichlet(np.ones(N_REGIONS) * 0.4))
    attract = rng.lognormal(0, 1.0, N)  # latent scale used for preferential attachment

    # ---- groups and edges (buyer i, input category s) -> suppliers
    src, dst, grp, w = [], [], [], []
    grp_buyer, grp_cat = [], []
    for i in range(N):
        t = tiers[i]
        if t == tiers.max():
            continue
        for s in rng.choice(N_SECTORS, rng.integers(1, 4), replace=False):
            n_sup = rng.choice([1, 1, 2, 3], p=[0.35, 0.25, 0.25, 0.15])  # many single-sourced inputs
            tt = min(tiers.max(), t + (1 if rng.random() < 0.8 else 2))
            cand = np.where((tiers == tt) & (sector == s))[0]
            if len(cand) == 0:
                cand = np.where(tiers == tt)[0]
            p = attract[cand] ** 1.2; p /= p.sum()
            sup = rng.choice(cand, min(n_sup, len(cand)), replace=False, p=p)
            g = len(grp_buyer); grp_buyer.append(i); grp_cat.append(s)
            for j, wj in zip(sup, rng.dirichlet(np.ones(len(sup)) * 2.0)):
                src.append(j); dst.append(i); grp.append(g); w.append(wj)
    # every non-end-use firm gets at least one buyer: join an existing group of the tier above as an alternative
    has_buyer = np.zeros(N, bool); has_buyer[src] = True
    grp_buyer_a = np.array(grp_buyer); grp_cat_a = np.array(grp_cat)
    for j in np.where(~has_buyer & (tiers > 0))[0]:
        cands = np.where((tiers[grp_buyer_a] == tiers[j] - 1) & (grp_cat_a == sector[j]))[0]
        if len(cands) == 0:
            cands = np.where(tiers[grp_buyer_a] == tiers[j] - 1)[0]
        g = rng.choice(cands)
        src.append(j); dst.append(grp_buyer_a[g]); grp.append(g); w.append(rng.uniform(0.1, 0.4))
    src, dst, grp, w = map(np.array, (src, dst, grp, w))
    G = len(grp_buyer_a)
    wsum = np.bincount(grp, weights=w, minlength=G); w = w / wsum[grp]

    # ---- value flows, computed top-down from end-use demand
    V = np.zeros(N); D = np.zeros(N)
    V[tiers == 0] = rng.lognormal(np.log(100), 1.0, (tiers == 0).sum())
    D[tiers == 0] = V[tiers == 0]
    input_share = rng.uniform(0.5, 0.7, N)                         # inputs as share of sales value
    gsplit = np.zeros(G)
    for i in range(N):
        gs = np.where(grp_buyer_a == i)[0]
        if len(gs):
            gsplit[gs] = rng.dirichlet(np.ones(len(gs)) * 1.5)
    ext_share = rng.beta(2, 3, N)                                  # share of a supplier's sales outside this network
    f = np.zeros(len(src))
    for t in range(tiers.max() + 1):
        if t > 0:
            sold = np.bincount(src, weights=f, minlength=N)
            idx = tiers == t
            V[idx] = sold[idx] / (1 - ext_share[idx])
            D[idx] = V[idx] - sold[idx]
        buyers_t = np.where(tiers[dst] == t)[0]
        R_g = input_share[grp_buyer_a] * V[grp_buyer_a] * gsplit
        f[buyers_t] = R_g[grp[buyers_t]] * w[buyers_t]
    V = np.maximum(V, 1e-6)

    # ---- inventory, recovery, specificity
    inv_days = np.clip(rng.lognormal(np.log(15), 0.6, G), 2, 60)   # Inoue & Todo use a 15-day mean
    specificity = rng.beta(2, 3, G)
    replace_days = 20 + 100 * specificity                          # harder to replace specific inputs
    essential = rng.random(G) < 0.75                               # generalized Leontief: most inputs essential
    ttr = np.clip(rng.lognormal(np.log(30), 0.7, N), 5, 120)       # node recovery time if disrupted

    # ---- market position
    share_in_grp = w                                               # supplier's share of each buyer's category
    mp = np.bincount(src, weights=share_in_grp * f, minlength=N) / np.maximum(np.bincount(src, weights=f, minlength=N), 1e-12)
    spec_out = np.bincount(src, weights=specificity[grp] * f, minlength=N) / np.maximum(np.bincount(src, weights=f, minlength=N), 1e-12)
    spec_out[np.bincount(src, minlength=N) == 0] = 0.5
    rho_max = np.clip(0.1 + 0.6 * (1 - spec_out), 0, 0.8)          # generic products are easier to resell

    # ---- balance sheets: credit class tied to size with noise
    margin = rng.uniform(0.30, 0.50, N)                          # contribution margin (price - variable cost)
    opm = rng.uniform(0.03, 0.10, N)                              # normal operating margin; fixed costs = margin - opm
    z = np.log(V) + rng.normal(0, 1.0, N)
    q = np.argsort(np.argsort(z)) / N
    credit = np.where(q > 0.7, 2, np.where(q > 0.3, 1, 0))        # 0 weak, 1 medium, 2 strong
    buffer_days = np.array([20.0, 45.0, 90.0])[credit] * rng.lognormal(0, 0.3, N) * cash_scale
    cash0 = buffer_days * V
    state = np.zeros(N, bool)
    top0 = np.where(tiers == 0)[0][np.argsort(-V[tiers == 0])[:4]]
    state[top0] = True                                             # 'too big to fail' end-use firms

    net = Network(V=V, D=D, end_use=(tiers == 0), src=src, dst=dst, grp=grp, f=f,
                  grp_buyer=grp_buyer_a, essential=essential, inv_days=inv_days, replace_days=replace_days,
                  margin=margin, opm=opm, cash0=cash0, state=state, rho_max=rho_max, market_power=mp)
    keep = rng.random(len(src)) < obs_frac
    info = dict(tiers=tiers, sector=sector, region=region, ttr=ttr, credit=credit, buffer_days=buffer_days,
                specificity=specificity, obs_mask=keep, ext_share=ext_share, grp_cat=grp_cat_a)
    return net, info


# ---------------------------------------------------------------------------------- Willems (2008)
WILLEMS_XLS = os.environ.get('WILLEMS_XLS', 'data/willems/MSOM-06-038-R2 Data Set in Excel.xls')


def load_willems(path=WILLEMS_XLS):
    """Parse all 38 chains into raw tables: {chain_id: (stages DataFrame, arcs DataFrame)}."""
    import pandas as pd
    x = pd.ExcelFile(path)
    chains = {}
    for k in range(1, 39):
        sd = x.parse(f'{k:02d}_SD'); ll = x.parse(f'{k:02d}_LL')
        chains[k] = (sd, ll)
    return chains


def willems_network(sd, ll, inv_days=10.0, ttr_mode='fixed', ttr_fixed=30.0):
    """Build a Network from one Willems chain.

    Semantics follow the guaranteed-service framework the data come from: an arc is a
    bill-of-materials requirement (multiplier 1 after Willems' disguising), so every input of a
    stage is essential and there is no substitution. Demand stages carry end-use demand; each
    stage's throughput is the demand it ultimately serves. Value per unit is the cumulative cost
    added up the bill of materials. Inventory positions are not in the data, so a uniform number
    of days of cover is assumed (varied in sensitivity runs).
    """
    names = list(sd['Stage Name'])
    idx = {n: i for i, n in enumerate(names)}
    N = len(names)
    src = np.array([idx[s] for s in ll['sourceStage']]); dst = np.array([idx[d] for d in ll['destinationStage']])
    cost = sd['stageCost'].fillna(0).to_numpy(float)
    st = sd['stageTime'].fillna(0).to_numpy(float)
    dem = sd['avgDemand'].fillna(0).to_numpy(float)
    outdeg = np.bincount(src, minlength=N)
    is_demand = outdeg == 0
    # topological order (sources first)
    indeg = np.bincount(dst, minlength=N).copy()
    outs = [[] for _ in range(N)]; ins = [[] for _ in range(N)]
    for s, d in zip(src, dst):
        outs[s].append(d); ins[d].append(s)
    order, stack = [], [i for i in range(N) if indeg[i] == 0]
    while stack:
        u = stack.pop(); order.append(u)
        for v in outs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    assert len(order) == N, 'chain is not acyclic'
    unit_val = np.zeros(N)
    for u in order:                                   # cumulative cost, sources first
        unit_val[u] = cost[u] + sum(unit_val[p] for p in ins[u])
    unit_val = np.maximum(unit_val, 1e-3)
    thr = np.where(is_demand, dem, 0.0)
    for u in reversed(order):                         # throughput, demand stages first
        if not is_demand[u]:
            thr[u] = sum(thr[c] for c in outs[u])
    f = thr[dst] * unit_val[src]
    V = np.maximum(thr * unit_val, 1e-9)
    D = np.where(is_demand, thr * unit_val, 0.0)
    E = len(src)
    grp = np.arange(E)                                # each BOM arc is its own required input
    if ttr_mode == 'fixed':
        ttr = np.full(N, ttr_fixed)
    else:                                             # recovery scales with the stage's processing time
        ttr = np.clip(2 * st, 10, 120)
    net = Network(V=V, D=D, end_use=is_demand, src=src, dst=dst, grp=grp, f=np.maximum(f, 1e-12),
                  grp_buyer=dst.copy(), essential=np.ones(E, bool), inv_days=np.full(E, float(inv_days)),
                  replace_days=np.full(E, 60.0))
    info = dict(names=names, stage_cost=cost, stage_time=st, unit_value=unit_val, throughput=thr,
                classification=sd['stageClassification'].to_numpy(), ttr=ttr, is_demand=is_demand)
    return net, info
