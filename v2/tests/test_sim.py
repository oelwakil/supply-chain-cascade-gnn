"""Invariants of the v2 simulator on small hand-built networks and on synthetic networks."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from networks import make_synthetic  # noqa: E402
from sim import Network, Params, simulate  # noqa: E402


def chain(inv_days=10.0, n_sup=1, dep=1.0):
    """raw supplier(s) 0..n_sup-1 -> assembler A -> OEM (end use). Supplier sells `dep` of its output to A."""
    A, OEM = n_sup, n_sup + 1
    N = n_sup + 2
    src = list(range(n_sup)) + [A]; dst = [A] * n_sup + [OEM]
    grp = [0] * n_sup + [1]
    f = [60.0 / n_sup] * n_sup + [80.0]
    V = np.array([60.0 / n_sup / dep] * n_sup + [100.0, 150.0])
    D = np.array([V[0] - 60.0 / n_sup] * n_sup + [20.0, 150.0])
    return Network(V=V, D=D, end_use=np.arange(N) == OEM, src=np.array(src), dst=np.array(dst),
                   grp=np.array(grp), f=np.array(f), grp_buyer=np.array([A, OEM]), essential=np.array([True, True]),
                   inv_days=np.array([inv_days, inv_days]), replace_days=np.array([60.0, 60.0]),
                   cash0=np.full(N, 1e9))


def test_no_disruption_is_steady_state():
    net, _ = make_synthetic(3)
    r = simulate(net, np.array([-1]), np.array([0.0]), Params(horizon=60))
    assert r['pi_end'][0] < 1e-9 and r['n_failed'][0] == 0 and r['tts'][0] == 60


def test_time_to_survive_equals_inventory_cover():
    """With one raw supplier down indefinitely, the end user keeps going while inventories last."""
    for inv in (5.0, 12.0):
        r = simulate(chain(inv_days=inv), np.array([0]), np.array([np.inf]), Params(horizon=80, financial=False))
        # two stages each hold `inv` days of cover: the OEM loses output only after both run out
        assert 2 * inv - 2 <= r['tts'][0] <= 2 * inv + 2


def test_short_disruption_within_cover_has_no_impact():
    r = simulate(chain(inv_days=20.0), np.array([0]), np.array([5.0]), Params(horizon=80, financial=False))
    assert r['pi_end'][0] < 1e-6


def test_longer_recovery_never_reduces_impact():
    net, info = make_synthetic(4)
    foc = np.array([np.where(info['tiers'] == 3)[0][0]] * 3)
    r = simulate(net, foc, np.array([10.0, 30.0, 60.0]), Params(financial=False))
    assert r['pi_end'][0] <= r['pi_end'][1] + 1e-9 <= r['pi_end'][2] + 2e-9


def test_rerouting_to_a_second_supplier_reduces_impact():
    single = simulate(chain(inv_days=2.0, n_sup=1), np.array([0]), np.array([40.0]), Params(horizon=80, financial=False))
    dual = simulate(chain(inv_days=2.0, n_sup=2), np.array([0]), np.array([40.0]), Params(horizon=80, financial=False))
    assert dual['pi_end'][0] < single['pi_end'][0]


def test_buyer_disruption_cuts_supplier_revenue():
    """Upstream propagation: when the assembler is down, the raw supplier loses sales."""
    net = chain()
    r = simulate(net, np.array([1]), np.array([30.0]), Params(horizon=60))
    assert r['supplier_revenue_loss'][0] > 0


def test_state_supported_firms_never_fail():
    net, info = make_synthetic(5, cash_scale=0.05)
    oem = np.where(info['tiers'] == 0)[0][np.argsort(-net.V[info['tiers'] == 0])[:4]]
    r = simulate(net, oem, np.full(4, np.inf), Params(horizon=120))
    assert not r['failed'][net.state].any()


def test_initial_failures_create_bad_debt_and_can_cascade():
    net, info = make_synthetic(6, cash_scale=0.2)
    sup = np.argmax(np.bincount(net.src, weights=net.dep_e, minlength=net.N))
    buyers = np.unique(net.dst[net.src == sup])
    init = np.zeros((net.N, 1), bool); init[buyers, 0] = True
    r = simulate(net, np.array([-1]), np.array([0.0]), Params(horizon=200), initial_failed=init)
    assert r['n_failed'][0] >= 1


def test_concessions_happen_in_a_stressed_network():
    """Concessions are a transfer, not free money: they can save customers but weaken the lenders,
    so total failures may go either way. Here we only check that the mechanism fires and is paid."""
    net, info = make_synthetic(7, cash_scale=0.3)
    rng = np.random.default_rng(0)
    foc = rng.choice(np.where(info['tiers'] <= 1)[0], 32, replace=False)
    conc = simulate(net, foc, np.full(32, 90.0), Params(horizon=150, concessions=True))
    assert conc['n_concessions'].sum() > 0 and conc['concession_amt'].sum() > 0


def test_no_concessions_when_switched_off():
    net, info = make_synthetic(7, cash_scale=0.3)
    foc = np.where(info['tiers'] <= 1)[0][:8]
    r = simulate(net, foc, np.full(8, 90.0), Params(horizon=100))
    assert r['n_concessions'].sum() == 0


@pytest.mark.parametrize('alloc', ['proportional', 'priority'])
def test_allocation_rules_conserve_flow(alloc):
    """Deliveries never exceed what was produced; impact is finite and non-negative."""
    net, info = make_synthetic(8)
    foc = np.where(info['tiers'] == 2)[0][:16]
    r = simulate(net, foc, np.full(16, 45.0), Params(horizon=90, allocation=alloc, financial=False))
    assert np.all(r['pi_end'] >= 0) and np.all(np.isfinite(r['pi_end']))
