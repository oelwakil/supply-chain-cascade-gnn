"""Calibrate the financial layer against measured bankruptcy contagion.

Target: Arata (2019, RIETI DP 18-E-040), a hazard model on more than one million Japanese firms,
estimates a coefficient of 1.931 on the share of a firm's customers that went bankrupt, i.e.
hazard ratio exp(1.931 * s): about 2.6x when half of a firm's customers fail and 6.9x when all do.

Procedure: for sampled suppliers, a share s (by count) of their customers is made bankrupt on day 0;
we record whether the supplier fails within one year (260 business days). With an assumed
baseline annual default probability p0 (firms in this model do not fail without a shock), the
implied hazard ratio is (p0 + P(fail | s)) / p0. The liquidity scale whose implied ratios are closest
to Arata's (in logs, at s = 0.25, 0.5, 1) is chosen.

    python calibrate.py            # writes results/calibration.json
"""
import json
import os
import sys

import numpy as np

from networks import make_synthetic
from sim import Params, simulate

S_LEVELS = (0.25, 0.5, 1.0)
P0 = 0.01                 # assumed baseline annual default probability (sensitivity: 0.005, 0.02)
ARATA_COEF = 1.931


def contagion_curve(seed, cash_scale, n_sup=120, horizon=260, batch=192):
    net, info = make_synthetic(seed, cash_scale=cash_scale)
    rng = np.random.default_rng(100 + seed)
    ncust = np.bincount(net.src, minlength=net.N)
    cand = np.where((info['tiers'] >= 1) & (info['tiers'] <= 3) & (ncust >= 2))[0]
    sups = rng.choice(cand, min(n_sup, len(cand)), replace=False)
    scen = []
    for s in S_LEVELS:
        for j in sups:
            buyers = np.unique(net.dst[net.src == j])
            k = max(1, int(round(s * len(buyers))))
            chosen = rng.choice(buyers, k, replace=False)
            rev_share = net.f[(net.src == j) & np.isin(net.dst, chosen)].sum() / net.V[j]
            scen.append((s, j, chosen, rev_share))
    P = Params(horizon=horizon)
    out = []
    for b0 in range(0, len(scen), batch):
        chunk = scen[b0:b0 + batch]
        B = len(chunk)
        init = np.zeros((net.N, B), bool)
        for c, (_, _, chosen, _) in enumerate(chunk):
            init[chosen, c] = True
        r = simulate(net, np.full(B, -1), np.zeros(B), P, initial_failed=init)
        for c, (s, j, _, rs) in enumerate(chunk):
            out.append(dict(s=s, rev_share=float(rs), failed=bool(r['failed'][j, c]),
                            credit=int(info['credit'][j]), fail_day=float(r['fail_day'][j, c])))
    return out


def summarize(rows, p0=P0):
    res = {}
    for s in S_LEVELS:
        pf = float(np.mean([r['failed'] for r in rows if r['s'] == s]))
        res[str(s)] = dict(p_fail=pf, implied_hr=(p0 + pf) / p0, arata_hr=float(np.exp(ARATA_COEF * s)))
    res['log_error'] = float(np.mean([(np.log(res[str(s)]['implied_hr']) - ARATA_COEF * s) ** 2 for s in S_LEVELS]))
    return res


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)
    scales = [float(x) for x in sys.argv[1:]] or [0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    out = {}
    for cs in scales:
        rows = []
        for seed in (0, 1):
            rows += contagion_curve(seed, cs)
        out[str(cs)] = dict(summary=summarize(rows), sensitivity={str(p): summarize(rows, p) for p in (0.005, 0.02)},
                            by_credit={str(c): float(np.mean([r['failed'] for r in rows if r['credit'] == c and r['s'] == 0.5] or [np.nan])) for c in (0, 1, 2)},
                            rows=rows)
        print(cs, json.dumps(out[str(cs)]['summary']), flush=True)
        json.dump(out, open('results/calibration.json', 'w'), indent=1)
    best = min(out, key=lambda k: out[k]['summary']['log_error'])
    print('best cash scale:', best)
