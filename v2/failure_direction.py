"""In the stressed economy, which way does bankruptcy contagion run?

For every firm whose disruption causes at least one bankruptcy, rerun its stress test and classify
each failed firm as upstream (a supplier of the disrupted firm, any tier), downstream (a customer,
any tier) or neither (linked only indirectly, e.g. a fellow supplier of a shared customer).

    CASH_SCALE=1.0 OUT_DIR=results_stressed python failure_direction.py
"""
import json
import os

import networkx as nx
import numpy as np

from networks import make_synthetic
from sim import Params, simulate

CASH_SCALE = float(os.environ.get('CASH_SCALE', '1.0'))
OUT = os.environ.get('OUT_DIR', 'results_stressed')

if __name__ == '__main__':
    UP, DOWN, SIDE = ('upstream (suppliers of the disrupted firm, any tier)', 'downstream (customers, any tier)',
                      'neither (sideways)')
    tot = {UP: 0, DOWN: 0, SIDE: 0}
    by_tier = {}
    for seed in (3000, 3001, 3002):
        net, info = make_synthetic(seed, cash_scale=CASH_SCALE)
        d = np.load(f'{OUT}/labels_test_{seed}.npy', allow_pickle=True).item()
        nodes = d['nodes'][d['base']['fails'] > 0]
        G = nx.DiGraph(); G.add_edges_from(zip(net.src.tolist(), net.dst.tolist()))
        r = simulate(net, nodes, info['ttr'][nodes], Params())
        for b, j in enumerate(nodes):
            fl = np.where(r['failed'][:, b])[0]; fl = fl[fl != j]
            anc = nx.ancestors(G, j) if j in G else set(); des = nx.descendants(G, j) if j in G else set()
            for v in fl:
                tot[UP if v in anc else DOWN if v in des else SIDE] += 1
            t = int(info['tiers'][j]); by_tier.setdefault(t, [0, 0]); by_tier[t][0] += 1; by_tier[t][1] += len(fl)
    print(tot)
    print('tier of disrupted firm -> [firms whose disruption causes failures, failures caused]', dict(sorted(by_tier.items())))
    json.dump(dict(direction=tot, by_tier={str(k): v for k, v in sorted(by_tier.items())}),
              open(f'{OUT}/failure_direction.json', 'w'), indent=1)
