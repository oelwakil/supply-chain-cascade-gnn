"""Time-stepped, two-way supply-network disruption simulator with a financial-failure layer.

Design, with the literature each piece follows:

Operational layer (daily)
  * Downstream (supply) propagation: a firm's output is capped by its scarcest *essential* input
    group (Leontief bottleneck); non-essential groups reduce output linearly. Suppliers inside a
    group are substitutes, and orders are rerouted to surviving suppliers up to their surge
    capacity. Inventory, measured in days of input cover, absorbs shortfalls.
    [Simchi-Levi et al. 2015 multi-tier model; Diem et al. 2022 generalized Leontief; Inoue & Todo 2019]
  * Upstream (demand) propagation: a firm orders from suppliers in proportion to its planned
    output (plus inventory replenishment), so a disrupted buyer stops ordering and its suppliers
    lose sales in proportion to the buyer's share of their revenue.
    [Diem et al. 2022 upstream rule; Inoue & Todo 2019 order dynamics]
  * Market power / demand substitutability: a supplier can redirect part of its lost volume to
    other customers, ramping up over a switching delay. [Kolay et al. 2016; Barrot & Sauvagnat 2016]

Financial layer (daily)
  * Cash evolves with margin on sales minus fixed costs; a firm fails when cash < 0
    (net-worth threshold). [Battiston et al. 2007; Delli Gatti et al. 2008]
  * A failed buyer's unpaid receivables become bad debt for its suppliers.
    [Battiston et al. 2007; Jacobson & von Schedvin 2015]
  * A failed firm stops producing for good. Its buyers find replacement supply after a delay
    that is longer for specific inputs; its suppliers lose its orders.
  * State support: flagged firms are bailed out instead of failing. [2009 Auto Supplier Support Program]

Strategic behaviour (each can be switched on/off)
  * priority allocation: a capacity-constrained supplier serves its most important customers
    first instead of rationing proportionally. [Cachon & Lariviere 1999 allocation mechanisms]
  * concessions: dependent suppliers lend to a customer that would otherwise fail, when its
    failure would cost them more than the concession. [Yang, Birge & Parker 2015 bail-out effect;
    Wilner 2000; Cunat 2007]
  * pricing power: a supplier with market power that is short of capacity charges a scarcity
    premium, shifting margin from buyers to itself. [Yang, Birge & Parker 2015, supplier price control]

All arrays are laid out (items, batch) so a batch of scenarios runs at once.
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp


@dataclass
class Params:
    horizon: int = 150            # days simulated
    tau: float = 5.0              # inventory replenishment time constant (days)
    surge: float = 0.15           # spare capacity a supplier can add for rerouted orders
    switch_delay: float = 60.0    # days for a supplier to fully redirect lost sales
    dso: float = 45.0             # days of sales outstanding (trade credit)
    lgd: float = 0.6              # loss given default on trade receivables
    financial: bool = True
    allocation: str = 'proportional'   # or 'priority'
    priority_share: float = 0.2   # customers above this share of supplier revenue are 'important'
    concessions: bool = False
    dependence_threshold: float = 0.2  # supplier must depend on the buyer for >= this share of revenue
    concession_cash_share: float = 0.5  # max share of own cash a supplier will lend
    pricing: bool = False
    price_kappa: float = 0.3      # max scarcity premium for a full-market-power supplier
    tts_tolerance: float = 0.001  # end-use loss above this share of daily end-use demand ends 'survival'
    iters: int = 0                # Jacobi passes per day (0 = network depth + 1)


@dataclass
class Network:
    """Generic network. Edges point supplier -> buyer. Every edge belongs to one input group of its buyer."""
    V: np.ndarray            # normal daily output value of each node
    D: np.ndarray            # normal daily external demand of each node (part of V)
    end_use: np.ndarray      # bool: does this node's external demand count as end-use output
    src: np.ndarray
    dst: np.ndarray
    grp: np.ndarray          # group id of each edge
    f: np.ndarray            # normal daily flow on each edge
    grp_buyer: np.ndarray
    essential: np.ndarray    # bool per group
    inv_days: np.ndarray     # inventory cover per group (days of normal requirement)
    replace_days: np.ndarray  # days to find replacement supply for a group after a supplier fails
    margin: np.ndarray = None      # gross margin on sales
    opm: np.ndarray = None         # normal operating margin
    cash0: np.ndarray = None       # initial cash + undrawn credit
    state: np.ndarray = None       # bool: state-supported (bailed out, never fails)
    rho_max: np.ndarray = None     # share of lost sales a supplier can redirect elsewhere
    market_power: np.ndarray = None
    depth: int = 0
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        N, E, G = len(self.V), len(self.src), len(self.grp_buyer)
        self.N, self.E, self.G = N, E, G
        one = np.ones(E)
        self.A_out = sp.csr_matrix((one, (self.src, np.arange(E))), shape=(N, E))   # sum over out-edges
        self.A_in = sp.csr_matrix((one, (self.dst, np.arange(E))), shape=(N, E))    # sum over in-edges
        self.A_grp = sp.csr_matrix((one, (self.grp, np.arange(E))), shape=(G, E))   # sum over group edges
        self.R = np.asarray(self.A_grp @ self.f).ravel()                             # group requirement
        self.share_e = self.f / self.R[self.grp]                                     # edge share in its group
        self.dep_e = self.f / self.V[self.src]                                       # supplier dependence on buyer
        # value share of each group among the buyer's inputs (for non-essential linear losses)
        tot_in = np.bincount(self.grp_buyer, weights=self.R, minlength=N)
        self.gshare = self.R / np.maximum(tot_in[self.grp_buyer], 1e-12)
        self.has_inputs = tot_in > 0
        self.ess_groups = np.where(self.essential)[0]
        self.non_groups = np.where(~self.essential)[0]
        # padded (N, K) index of each buyer's essential groups; slot G is a dummy that is always available
        eg = self.ess_groups
        cnt = np.bincount(self.grp_buyer[eg], minlength=N)
        K = max(int(cnt.max()) if len(eg) else 1, 1)
        pad = np.full((N, K), G)
        order = np.argsort(self.grp_buyer[eg], kind='stable')
        b_sorted = self.grp_buyer[eg][order]
        pos = np.arange(len(eg)) - np.searchsorted(b_sorted, b_sorted)
        pad[b_sorted, pos] = eg[order]
        self.ess_pad = pad
        ng = self.non_groups
        self.A_gb_non = sp.csr_matrix((self.gshare[ng], (self.grp_buyer[ng], ng)), shape=(N, G))
        defaults = dict(margin=0.25, opm=0.06, cash0=None, rho_max=0.3, market_power=0.0)
        if self.margin is None: self.margin = np.full(N, defaults['margin'])
        if self.opm is None: self.opm = np.full(N, defaults['opm'])
        if self.cash0 is None: self.cash0 = 30.0 * self.V
        if self.state is None: self.state = np.zeros(N, bool)
        if self.rho_max is None: self.rho_max = np.full(N, defaults['rho_max'])
        if self.market_power is None: self.market_power = np.zeros(N)
        if not self.depth:
            self.depth = longest_path_depth(N, self.src, self.dst)


def longest_path_depth(N, src, dst):
    """Length of the longest supplier->buyer path (number of edges) in a DAG."""
    indeg = np.bincount(dst, minlength=N)
    out = [[] for _ in range(N)]
    for s, d in zip(src, dst):
        out[s].append(d)
    lvl = np.zeros(N, int)
    stack = [i for i in range(N) if indeg[i] == 0]
    indeg = indeg.copy()
    while stack:
        u = stack.pop()
        for v in out[u]:
            lvl[v] = max(lvl[v], lvl[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    return int(lvl.max()) if N else 0


def simulate(net: Network, focal: np.ndarray, ttr: np.ndarray, P: Params = Params(), track=False,
             initial_failed=None):
    """Run a batch of single-node disruptions.

    focal : (B,) node index disrupted in each scenario (-1 = no disruption)
    ttr   : (B,) days the focal node is fully down (np.inf = indefinitely, used for TTS)
    initial_failed : optional (N,B) bool, firms that are bankrupt at day 0 (used for calibration):
                     they never produce again, and their suppliers book the bad debt.
    Returns dict of per-scenario outcomes (arrays of length B), and per-node failure flags.
    """
    B = len(focal); N, E, G = net.N, net.E, net.G
    H = P.horizon
    iters = P.iters or (net.depth + 1)
    V = net.V[:, None]; D = net.D[:, None]; f = net.f[:, None]
    src, dst, grp = net.src, net.dst, net.grp
    R = net.R[:, None]
    end_use = net.end_use
    endD = net.D[end_use].sum()

    inv = (net.inv_days * net.R)[:, None].repeat(B, 1)            # (G,B)
    inv_target = inv.copy()
    cash = net.cash0[:, None].repeat(B, 1).astype(float)          # (N,B)
    alive = np.ones((N, B), bool)
    fail_day = np.full((N, B), np.inf)
    cols = np.arange(B)
    has_focal = focal >= 0
    focal_mask = np.zeros((N, B), bool)
    focal_mask[focal[has_focal], cols[has_focal]] = True
    ttr = np.asarray(ttr, float)
    bad_debt_pending = np.zeros((N, B))
    if initial_failed is not None:
        alive &= ~initial_failed
        fail_day = np.where(initial_failed, -1.0, fail_day)
        bd0 = np.where(initial_failed[dst], P.lgd * P.dso * f, 0)
        bad_debt_pending += np.asarray(net.A_out @ bd0)
    out_norm = np.asarray(net.A_out @ net.f).ravel()[:, None]     # normal network sales per supplier
    imp_e = (net.dep_e >= P.priority_share)[:, None]

    pi_end = np.zeros(B); out_loss = np.zeros(B); tts = np.full(B, float(H))
    survived = np.ones(B, bool)
    n_conc = np.zeros(B); conc_amt = np.zeros(B); bail_amt = np.zeros(B)
    sup_rev_loss = np.zeros(B)
    traj = [] if track else None

    for t in range(H):
        down = focal_mask & (t < ttr)[None, :]
        psi = (alive & ~down).astype(float)                         # (N,B) capacity on/off
        # ---- replacement supply for edges whose supplier failed (after the group's search delay)
        repl = (t >= fail_day[src] + net.replace_days[grp][:, None])  # (E,B)
        sup_ok = psi[src] > 0
        # ---- rerouting inside groups: surviving suppliers pick up the share of down suppliers
        ok_share = np.asarray(net.A_grp @ (net.share_e[:, None] * (sup_ok | repl))).reshape(G, B)
        boost = np.where(ok_share > 0, 1.0 / np.maximum(ok_share, 1e-9), 1.0)
        boost = np.minimum(boost, 1.0 + P.surge * 4)                 # cap how far rerouting can stretch
        route = np.where(sup_ok | repl, boost[grp], 0.0)              # (E,B) order multiplier

        # ---- demand pass (customers -> suppliers), Jacobi iterations over the DAG
        rho = net.rho_max[:, None] * min(1.0, t / P.switch_delay)
        p = np.minimum(psi, 1.0)                                      # planned output fraction
        for _ in range(iters):
            gap = np.maximum(inv_target - inv, 0) / P.tau                 # (G,B) replenishment
            o = f * p[dst] * route + (gap[grp] * net.share_e[:, None]) * route * (p[dst] > 0)
            net_orders = np.asarray(net.A_out @ o)
            lost = np.maximum(out_norm - net_orders, 0)
            redirect = rho * lost
            demand = D + net_orders + redirect
            p = np.minimum(demand / V, psi * (1 + P.surge))

        # ---- supply pass (suppliers -> customers), Jacobi iterations over the DAG
        phi_e = np.ones((E, B))
        replaced_only = repl & ~sup_ok
        for _ in range(iters):
            d = np.where(replaced_only, o, o * phi_e)                  # replacement supplier delivers fully
            rec = np.asarray(net.A_grp @ d)
            avail = np.minimum((rec + inv) / np.maximum(R, 1e-12), 1.0)
            avail_pad = np.vstack([avail, np.ones((1, B))])
            frac = avail_pad[net.ess_pad].min(1)                       # Leontief over essential groups
            if len(net.non_groups):
                frac = np.minimum(frac, 1 - np.asarray(net.A_gb_non @ (1 - avail)))
            frac = np.where(net.has_inputs[:, None], frac, 1.0)
            y = np.minimum(demand, psi * V * (1 + P.surge) * frac)
            phi = np.minimum(1.0, y / np.maximum(demand, 1e-12))        # node-level fill rate
            if P.allocation == 'priority':
                o_imp = np.asarray(net.A_out @ (o * imp_e))
                phi_imp = np.minimum(1.0, y / np.maximum(o_imp, 1e-12))
                left = np.maximum(y - phi_imp * o_imp, 0)
                phi_rest = np.minimum(1.0, left / np.maximum(demand - o_imp, 1e-12))
                phi_e = np.where(imp_e, phi_imp[src], phi_rest[src])
                phi_final = phi_rest
            else:
                phi_e = phi[src]
                phi_final = phi
        d = np.where(replaced_only, o, o * phi_e)
        rec = np.asarray(net.A_grp @ d)
        used = (y / V)[net.grp_buyer] * R                               # inputs consumed
        used = np.where(net.has_inputs[net.grp_buyer][:, None], used, 0)
        inv = np.maximum(inv + rec - used, 0)

        final_del = D * phi_final
        end_loss_t = ((D - final_del)[end_use]).sum(0)
        pi_end += end_loss_t
        out_loss += (np.maximum(V - y, 0)).sum(0) / V.sum()
        newly = (end_loss_t > P.tts_tolerance * endD) & survived
        tts[newly] = t
        survived &= ~newly

        if traj is not None:
            traj.append(dict(end_loss=end_loss_t.copy(), y=y.copy(), cash=cash.copy(), alive=alive.copy()))

        if not P.financial:
            continue
        # ---- financial layer
        sales_net = np.asarray(net.A_out @ d)
        revenue = sales_net + final_del + redirect * phi_final
        sup_rev_loss += np.maximum(out_norm + D - revenue, 0).sum(0)
        premium_paid = np.zeros((N, B))
        if P.pricing:
            prem = P.price_kappa * net.market_power[:, None] * np.maximum(1 - phi, 0)   # per $ sold, by supplier
            prem_e = prem[src] * d
            revenue = revenue + np.asarray(net.A_out @ prem_e)
            premium_paid = np.asarray(net.A_in @ prem_e)
        fixed = ((net.margin - net.opm) * net.V)[:, None]
        profit = net.margin[:, None] * revenue - fixed - premium_paid
        cash = cash + np.where(alive, profit, 0) - bad_debt_pending
        bad_debt_pending[:] = 0
        distress = alive & (cash < 0)
        if not distress.any():
            continue
        # state support: bail out instead of failing
        bail = distress & net.state[:, None]
        if bail.any():
            bail_amt += np.where(bail, -cash, 0).sum(0)
            cash = np.where(bail, 0.0, cash)
            distress &= ~bail
        if P.concessions and distress.any():
            # each dependent supplier's expected loss if this customer fails: bad debt + margin on
            # sales it cannot replace while it searches for new customers
            el = (P.lgd * P.dso + net.margin[src] * P.switch_delay * (1 - net.rho_max[src])) * net.f
            willing = (net.dep_e >= P.dependence_threshold)[:, None] & alive[src] & distress[dst]
            w_e = np.where(willing, np.minimum(el[:, None], P.concession_cash_share * np.maximum(cash[src], 0)), 0)
            W = np.asarray(net.A_in @ w_e)
            deficit = np.where(distress, -cash, 0)
            saved = distress & (W >= deficit) & (W > 0)
            if saved.any():
                pay_share = np.where(saved[dst], w_e * (deficit / np.maximum(W, 1e-12))[dst], 0)
                cash = cash - np.asarray(net.A_out @ pay_share)
                cash = np.where(saved, 0.0, cash)
                n_conc += saved.sum(0); conc_amt += pay_share.sum(0)
                distress &= ~saved
        if distress.any():
            alive &= ~distress
            fail_day = np.where(distress, t, fail_day)
            # bad debt for suppliers of newly failed firms (receivables = DSO days of normal flow)
            bd_e = np.where(distress[dst], P.lgd * P.dso * f, 0)
            bad_debt_pending += np.asarray(net.A_out @ bd_e)

    failed = ~alive
    if initial_failed is not None:
        failed = failed & ~initial_failed
    return dict(pi_end=pi_end, rei_raw=pi_end, out_loss=out_loss / H, tts=tts,
                n_failed=failed.sum(0) - (failed & focal_mask).sum(0), failed=failed, fail_day=fail_day,
                n_concessions=n_conc, concession_amt=conc_amt, bailout_amt=bail_amt,
                supplier_revenue_loss=sup_rev_loss, traj=traj)
