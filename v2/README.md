# v2: Which suppliers are critical? A two-way, finance-aware stress test, checked on real supply chains

**In one paragraph.** When one firm in a supply network goes down, who else gets hurt, and which firms should a risk team watch most closely? v1 of this project only let damage flow downstream, to customers. v2 adds what happens in real crises:
- **Damage flows upstream too.** A shut assembly plant stops ordering, so its suppliers lose revenue.
- **Firms can go bankrupt.** Unpaid bills pass losses on to their suppliers.
- **Suppliers behave strategically.** They choose which customers to serve first, prop up struggling customers and raise prices in a shortage.

Each node is stress-tested the way Ford's risk team did it (Simchi-Levi et al. 2015): take the firm offline for its **time to recover (TTR)**, measure the damage, and find how long the network can **survive (TTS)** without it. The bankruptcy layer is calibrated to measured bankruptcy contagion among Japanese firms. The ranking methods are then compared on synthetic networks and on **real multi-echelon supply chains from 24 companies, published by Willems (2008)**.

**What came out:**

1. **Textbook network-centrality scores are poor and unstable guides to which suppliers are critical.**
   - **Synthetic networks:** betweenness, PageRank, closeness and eigenvector centrality each capture under a quarter of the true top-5% damage to end customers.
   - **Real chains:** their median rank correlation with the stress test is between -0.19 and 0.54. Several measures flip sign depending on how much inventory the chain holds.
2. **What matters is recovery time that inventory cannot cover, weighted by the sales at stake.** This is the logic of Ford's TTR model.
   - **Real chains:** every input has a single source in these chains. There, the one-line formula *(TTR minus the inventory cover downstream) × the end-customer sales that depend on the stage* reproduces the stress-test ranking almost exactly (median rank correlation 1.00 in every setting; worst single chain 0.80). This holds nearly by construction, so it confirms the simulator behaves as the theory says rather than proving anything new.
   - **Synthetic networks:** these have alternative suppliers, surge capacity and 30% of links unmapped, and the same formula falls to 0.37. There a cruder rule, *recovery time × size*, does better (0.56 of the top-5% damage to end customers, 0.85 of network-wide damage).
3. **A graph neural network earns its place when the risk depends on the shape of the chain.**
   - **Real chains:** a two-way graph neural network trained on *other companies'* chains matches the stress test's ranking on unseen companies with a median rank correlation of 0.72 to 0.98. It was never given the inventory-cover formula. It beats gradient boosting in 3 of 4 settings, and it is the best method for time to survive (0.89 to 0.90, against 0.57 for the best network measure).
   - **Synthetic networks:** gradient boosting is as good as or better than the graph network (0.69 against 0.52 of the top-5% damage). Neither beats rerunning the stress test on a map with 30% of links missing (0.74).
4. **Damage is concentrated, and spend does not predict it, as Ford found.**
   - **Synthetic networks:** about 90% of suppliers cost end customers nothing when taken offline for their recovery time.
   - **Real chains:** a stage's cost is essentially unrelated to the damage its loss causes (median rank correlation -0.08 to 0.17).
   - **Ford:** 61% of its sites had zero impact, and impact was not explained by spend.
5. **Bankruptcy contagion runs both ways.** In a stressed economy, 45% of the bankruptcies a disruption triggers hit its suppliers (upstream), 49% hit its customers (downstream) and 7% hit firms linked to it only indirectly.
6. **Strategic behaviour changes how many firms fail, not which firms are critical.**
   - **Serving key customers first** raises bankruptcies by 20%.
   - **Supplier concessions** cut them by 15%.
   - **Scarcity pricing** barely matters.
   - **The ranking of critical firms hardly moves** (rank correlation with the base case ≥ 0.98).
   - **Concessions can also cause failures.** At calibrated liquidity they sometimes push the lending supplier under. Yang, Birge and Parker (2015) describe the same trade-off.

**The practical message.**
- **When the chain is mapped and parts are single-sourced:** compute uncovered recovery time × value at stake.
- **When it is not:** learn the ranking from stress tests run on chains you do know.
- **Either way:** do not rank suppliers by spend or by network centrality.

![Criticality on synthetic networks](figures/criticality_synthetic.png)

---

## Why v2 exists

v1 had three gaps:

1. **Damage only flowed downstream.** v1 let a disrupted supplier starve its customers. In real crises a disrupted *buyer*, such as an auto assembler, also hits its suppliers through lost orders, unpaid invoices and sometimes bankruptcy.
2. **v1 dismissed betweenness without a fair test.** v1 compared betweenness against a cascade model that, by design, could not reward a firm for sitting between others.
3. **No time to recover or time to survive.** v1 used neither, though both are the standard operational measures of supply chain risk.

v2 rebuilds the simulator so every mechanism follows published models, calibrates the bankruptcy layer to evidence, and validates on real chains.

## The simulator

`sim.py` runs a batch of disruption scenarios in one pass, one day at a time over 150 days. Each mechanism follows published work.

| Mechanism | How it is modeled | Following |
| --- | --- | --- |
| Downstream (supply) shortage | Output capped by the scarcest *essential* input group; non-essential inputs reduce output in proportion; inventory in days of cover absorbs shortfalls | Simchi-Levi et al. (2015) multi-tier model; Diem et al. (2022) generalized Leontief production |
| Substitution | Suppliers in the same input group are substitutes; orders reroute to survivors up to their surge capacity | Simchi-Levi et al. (2015); Inoue & Todo (2019) |
| Upstream (demand) loss | Buyers order in proportion to their planned output, so a disrupted buyer stops ordering and its suppliers lose sales in proportion to the buyer's share of their revenue | Diem et al. (2022) upstream rule; Inoue & Todo (2019) |
| Supplier's ability to resell | A supplier redirects part of its lost volume to other customers, ramping up over 60 days; generic products are easier to resell than specific ones | Kolay et al. (2016); Barrot & Sauvagnat (2016) |
| Bankruptcy | Cash moves with margin on sales minus fixed costs; a firm fails when cash goes negative | Battiston et al. (2007); Delli Gatti et al. (2008) |
| Bad debt | A failed buyer's 45 days of receivables are lost at 60% loss given default | Battiston et al. (2007); Jacobson & von Schedvin (2015) |
| Replacing a failed supplier | Its customers find new supply after 20 to 120 days, longer for more specific inputs | Simchi-Levi et al. (2015) |
| State support | The four largest end-use firms are bailed out rather than allowed to fail | 2009 U.S. Auto Supplier Support Program |
| Priority allocation (strategic) | A short supplier serves customers that make up ≥ 20% of its revenue first | Cachon & Lariviere (1999) |
| Concessions (strategic) | Dependent suppliers lend to a failing customer when its failure would cost them more | Yang, Birge & Parker (2015); Wilner (2000); Cuñat (2007) |
| Scarcity pricing (strategic) | A short supplier with market power charges a premium, shifting margin from its buyers | Yang, Birge & Parker (2015) |

**What decides whether a supplier fails when its buyer is in trouble.** Each factor that drives this in practice maps to a model input:
- **Market power:** the supplier's share of its buyers' input categories.
- **Share of its revenue from the buyer:** the flow on each link.
- **How long the buyer is down, and whether the network rides it out:** the buyer's TTR against the inventory held around it.
- **Access to capital:** cash buffers set by credit class.
- **State support:** bail-outs for flagged firms.
- **The supplier's other customers and potential customers:** sales outside the network, plus the ability to resell to other buyers.

**Tests.** `tests/test_sim.py` checks:
- TTS equals the inventory cover along a chain.
- A disruption shorter than the cover does no harm.
- Longer recovery never reduces impact.
- Rerouting helps.
- A disrupted buyer cuts its supplier's revenue.
- Bailed-out firms never fail.
- Failures cascade.
- Concessions fire only when switched on.

## Calibrating bankruptcy contagion

Arata (2019) estimated, from more than one million Japanese firms, that a firm's bankruptcy hazard multiplies by exp(1.931 × s), where s is the share of its customers that went bankrupt. To calibrate:
1. In the model, a share s of a supplier's customers fails on day 0, and the supplier is tracked for a year.
2. The resulting failure rates are converted to hazard ratios against a 1% baseline annual default rate.
3. The liquidity level whose ratios best match Arata's is chosen: 2.5× the base cash buffers.

![Calibration](figures/calibration.png)

The calibration is coarse. At s = 0.25 the model's failure rate rests on a single failure out of 240 suppliers. The best scale moves to 3.0 with a 0.5% baseline and to 2.0 with a 2% baseline. The "stressed economy" runs use 40% of the calibrated liquidity, which over-predicts measured contagion by roughly 4×. It stands in for a credit crunch.

## Synthetic experiment

**Data.**
- **Networks:** each test network has 1,200 firms in five tiers (100 end-use firms, 1,100 suppliers) and about 3,350 supply links.
- **Parameters:**
  - recovery times: median 30 days, range 5 to 120;
  - inventory cover: median 15 days, following Inoue & Todo;
  - 75% of inputs essential;
  - many inputs single-sourced.
- **Who sees what:** the methods see only the 70% of links that are mapped. The stress-test labels use the full network.

**Labels.** Every firm in three test networks gets four labels:
- *End-customer impact*: sales lost to end customers while the firm is down for its TTR, in days of total end-use sales. This is Ford's performance impact.
- *Network spillover*: output lost by every other firm, upstream and downstream, as a share of total output.
- *TTS*: days until end-use sales first fall if the firm never comes back, censored at 150.
- *Bankruptcies caused.*

**Methods compared.**
- **Network-science measures:** degree, reach, betweenness (directed and undirected), closeness, PageRank (both directions), eigenvector.
- **Practitioner heuristics:**
  - size;
  - TTR × size;
  - TTR × end-use value reached;
  - *uncovered TTR × value at stake*, which is TTR minus the shortest downstream inventory cover, times the end-use sales downstream.
- **Learned models:** gradient boosting on attributes plus all measures, and a GraphSAGE network passing messages in both directions (ensemble of 3). Graph attention was also tested and did not do better ([see below](#does-the-gnn-architecture-matter)).
- **The digital twin:** the same stress test run on the 70%-mapped network with the true parameters.

Learned models train on 5 other networks (600 labelled firms each) and are tested on an unseen one. Scores are for the 1,100 suppliers in each test network, as the mean of 3.

| Method | End-customer impact: Spearman | top-5% captured | Network spillover: Spearman | top-5% captured | TTS: Spearman |
| --- | --- | --- | --- | --- | --- |
| Digital twin (70% mapped) | 0.66 | 0.74 | 0.91 | 0.85 | 0.63 |
| Two-way GNN | 0.40 | 0.52 | 0.91 | 0.70 | 0.51 |
| Gradient boosting | 0.38 | 0.69 | 0.90 | 0.85 | 0.48 |
| TTR × size | 0.38 | 0.56 | 0.91 | 0.85 | 0.46 |
| Uncovered TTR × value at stake | 0.37 | 0.49 | 0.50 | 0.63 | 0.26 |
| Size | 0.36 | 0.35 | 0.88 | 0.68 | 0.48 |
| Out-degree | 0.22 | 0.23 | 0.45 | 0.44 | 0.34 |
| Betweenness (undirected) | 0.19 | 0.17 | 0.44 | 0.39 | 0.28 |
| Betweenness (directed) | 0.18 | 0.23 | 0.36 | 0.29 | 0.20 |
| PageRank (reversed) | 0.18 | 0.14 | 0.42 | 0.39 | 0.30 |
| Closeness | 0.11 | 0.09 | 0.34 | 0.28 | 0.19 |
| Eigenvector | 0.06 | 0.02 | 0.26 | 0.19 | 0.12 |

"Top-5% captured" is the share of the true top-5% firms' total impact that falls on the method's own top-5% firms. It is the decision-relevant score: a risk team acts on a shortlist. Spearman for end-customer impact is depressed by ties, since about 90% of suppliers have zero impact. Full results, including the all-firms view, are in `results/criticality.json`.

## Strategic behaviour and the stressed economy

![Strategic behaviour](figures/strategic.png)

- **Calibrated liquidity: almost no bankruptcies.** A single-firm disruption triggers 3 bankruptcies across all 3,600 disruptions.
- **Stressed economy: contagion is real.** Liquidity is cut to 40% of calibrated. 3.4% to 3.9% of firms trigger at least one bankruptcy when disrupted, for 213 failures in all. Of these, 95 are upstream suppliers of the disrupted firm, 104 are downstream customers and 14 are linked only indirectly (`results_stressed/failure_direction.json`).
- **The strategic behaviours, in the stressed economy:**
  - **Priority allocation** raises bankruptcies by 20%. Serving big customers first starves small ones, and the small customers are the ones with thin cash.
  - **Concessions** cut bankruptcies by 15%. Under calibrated liquidity, though, they sometimes topple the lending supplier (5 failures against 3). This is the abetment side of Yang, Birge and Parker's bail-out effect.
  - **Scarcity pricing** changes failures by 2%.
- **The ranking of critical firms does not move under any behaviour** (rank correlation ≥ 0.98 with the base case).

## Real-chain validation (Willems 2008)

![Real chains](figures/willems.png)

**Data.** Willems (2008) published 38 supply chains that companies built for inventory optimization. They range from 8 to 2,025 stages. Each stage is a part, assembly, plant, distribution centre or retail point, and links are bill-of-materials or shipping arcs. The data give, for each chain:
- the topology;
- stage costs;
- processing times;
- demand at customer-facing stages.

**What is assumed, and varied.** Inventory and recovery times are not in the data, so the test uses four settings:
- *base*: 10 days of inventory at every input, TTR 30 days;
- *low inventory*: 5 days;
- *high inventory*: 20 days;
- *TTR from stage time*: 10 days of inventory, with TTR set to twice each stage's processing time.

Each chain is one company, so only the operational layer applies: no inter-firm finance or strategy. Every input is required and single-sourced.

**Test.**
- **Stages and chains scored:** every non-demand stage is stress-tested, up to 400 per chain. The 32 chains with at least 20 such stages are scored. They come from 24 companies, with 5,768 stages labelled in the base setting.
- **Method scores:** each method is scored by its rank correlation with the stress test inside each chain. The table reports the median across chains.
- **Learned models:** these are trained with leave-companies-out cross-validation (5 folds grouped by company), so a model never sees the company it is scored on.
- **Betweenness:** it is sampled from 300 source nodes on the largest chains.

| Method | Lost sales: median rank corr. (range over 4 settings) | mean over settings | Top-10% impact captured | Time to survive: median rank corr. |
| --- | --- | --- | --- | --- |
| Uncovered TTR × value at stake | 1.00 to 1.00 | 1.00 | 0.97 to 1.00 | (not designed for TTS) |
| Two-way GNN (trained on other companies) | 0.72 to 0.98 | 0.84 | 0.84 to 0.95 | **0.89 to 0.90** |
| Gradient boosting (trained on other companies) | 0.62 to 0.96 | 0.75 | 0.68 to 0.94 | 0.85 to 0.86 |
| Throughput value | 0.23 to 0.55 | 0.40 | 0.36 to 0.65 | 0.30 to 0.34 |
| TTR × end-use value reached | -0.17 to 0.97 | 0.35 | 0.18 to 0.87 | -0.24 to -0.13 |
| Out-degree | 0.14 to 0.52 | 0.33 | 0.36 to 0.75 | 0.13 to 0.15 |
| PageRank (reversed) | 0.24 to 0.34 | 0.27 | 0.36 to 0.60 | 0.08 |
| Closeness | 0.16 to 0.38 | 0.25 | 0.37 to 0.67 | 0.32 to 0.34 |
| Eigenvector | 0.08 to 0.32 | 0.20 | 0.34 to 0.59 | 0.24 to 0.30 |
| Upstream reach | -0.19 to 0.63 | 0.17 | 0.11 to 0.58 | 0.57 to 0.58 |
| PageRank | -0.19 to 0.54 | 0.16 | 0.16 to 0.51 | 0.51 to 0.52 |
| Betweenness | -0.10 to 0.38 | 0.15 | 0.15 to 0.43 | 0.46 to 0.48 |
| Stage cost (spend) | -0.08 to 0.17 | 0.04 | 0.19 to 0.26 | -0.01 to 0.00 |
| Downstream reach | -0.51 to 0.64 | 0.01 | 0.15 to 0.72 | -0.65 to -0.58 |

**What this shows.**

- **The formula's perfect score is a consistency check, not a discovery.**
  - **Why it is near-exact here:** with single sourcing and fixed inventory, the stress test has an almost closed form. A stage's outage hurts customers only for the part of its recovery time not covered by the inventory between it and them, and the formula computes that. It is not exact because it uses the shortest inventory path for all downstream customers. The worst single chain still scores 0.80.
  - **Where it fails:** on the synthetic networks, alternative suppliers, surge capacity and unmapped links break that closed form, and the formula falls to 0.37.
- **The learned models were not given the formula or the inventory cover.**
  - **What the GNN learns:** passing messages along the chain, it learns from other companies' chains how far a stage sits behind the inventory buffers, and transfers that to companies it has never seen.
  - **Why it beats gradient boosting here:** gradient boosting sees each stage's measures in isolation and does worse when that path structure matters (base setting: 0.62 against 0.90). This is the case where a graph model adds something a table of node measures does not.
- **Network measures are unstable.**
  - **The same measure can point either way:** downstream reach goes from a rank correlation of -0.51 with 20 days of inventory to 0.64 with 5 days. Which stages are central does not change; how much inventory sits between them and the customer does.
  - **Betweenness never exceeds 0.38.**
- **Spend is not a risk signal.**
  - **Damage barely tracks cost:** the median rank correlation between a stage's cost and the damage its loss causes is -0.08 to 0.17.
  - **Zero-impact stages are common:** the median share of non-demand stages with zero impact is 36% in the base setting, ranging from 0% (5 days of inventory) to 76% (20 days). Ford's finding for its own network was 61%.

## Does the GNN architecture matter?

v1 found graph attention (GAT) slightly ahead of GraphSAGE, so it was worth checking whether attention, which can learn to weight one critical neighbour above the rest, would do better here. I retrained the GNN three ways with everything else held fixed: features, folds, seeds, epochs, optimizer, the ensemble of 3 and two-way messages. Only the message-passing layer changes. The three models have about the same number of parameters (72k to 74k).

- **GraphSAGE, mean** (the headline model): averages messages from neighbours.
- **GraphSAGE, max:** takes the strongest message from neighbours.
- **GATv2, 4 heads:** learns a weight for each neighbour.

The GraphSAGE (mean) runs reproduce the headline numbers exactly.

**Real chains (32 chains, 24 companies; upstream stages; median rank correlation with the stress test):**

| | Base | Low inventory | High inventory | TTR from stage time | Time to survive (range) |
|---|---|---|---|---|---|
| GraphSAGE, mean | 0.90 | 0.98 | 0.74 | 0.72 | 0.89 to 0.90 |
| GraphSAGE, max | 0.93 | 0.97 | 0.75 | 0.75 | 0.90 to 0.91 |
| GATv2 | 0.92 | 0.97 | 0.75 | 0.57 | 0.86 to 0.90 |

**Synthetic networks (suppliers, mean of 3 test networks; share of impact captured by the top 5% / rank correlation):**

| | Sales lost | Output lost by others | Time to survive |
|---|---|---|---|
| GraphSAGE, mean | **0.52** / **0.40** | **0.70** / **0.91** | **0.71** / **0.51** |
| GraphSAGE, max | 0.44 / 0.39 | **0.70** / 0.90 | **0.71** / 0.50 |
| GATv2 | 0.45 / 0.37 | 0.57 / 0.85 | 0.67 / 0.49 |

**What this shows.**

- **Attention does not help here.** GATv2 ties GraphSAGE on three of the four real-chain settings, drops to 0.57 when recovery times follow stage processing times, and is behind on every synthetic target.
- **Mean and max GraphSAGE are a near tie.** Max is slightly ahead on the real chains (0.85 against 0.84 averaged over settings), and mean is clearly ahead on sales lost in the synthetic networks (0.52 against 0.44). The headline results keep the mean version, chosen before this test. Picking the winner after the fact would overfit to the test.
- **Why attention has little to work with on the real chains:** 90% of stages have at most one supplier and 72% at most one customer. With a single neighbour, attention puts all the weight on it and acts like plain message passing.
- **Caveat:** GATv2 used the training settings already chosen for GraphSAGE (learning rate, epochs, no attention dropout). It was not tuned separately.
- **The findings do not depend on the architecture.** All three GNNs beat every network-centrality measure in every setting.

## Limitations

- **Every disruption here is simulated.** The models are scored on how well they reproduce the stress test (8,105 simulated stage outages per setting on the real chains), not on the outcomes of real disruptions, which are rarely recorded at the level of individual stages. Ford's TTR model is likewise a model of the network, not a record of past events.
- **The synthetic networks are synthetic.** They follow published distributions but are not a real economy. The rankings of methods could change on real firm networks with real attributes.
- **The Willems chains are real structure, not real disruption parameters.**
  - **What is real and what is assumed:** Willems publishes topology, stage costs, processing times and demand. Inventory cover and recovery times are assumptions here and are varied as a sensitivity.
  - **Uniform settings favor the formula:** inventory is set the same at every stage within a setting, which helps the formula fit so closely. With real, uneven inventories it would need those inventories to be known, which in practice means surveying suppliers, as Ford did.
  - **No finance:** each chain belongs to one company, so the financial layer does not apply to them.
- **The real chains have no alternative suppliers.** That is how they are published, so the test cannot say how the methods rank on real networks with multi-sourcing. The synthetic networks cover that case. Phase 2 (below) will test it on real firms.
- **The calibration is to one study** (Arata 2019, Japan), at coarse resolution.
- **The strategic behaviours are stylized rules,** not equilibrium strategies.
- **TTS is censored at 150 days.** Most suppliers are never "fatal" within the horizon.
- **The twin's advantage is an upper bound.** It knows the true recovery times and inventories, which in practice come from supplier surveys (Ford's approach).

## Next: a real firm network

Phase 2 builds a firm-level network from SEC 10-K filings. Companies must disclose customers that make up 10% or more of revenue, which yields real supplier-customer links with revenue shares. That allows the same stress test on a real inter-firm network with real balance sheets.

## Reproduce

The Willems data file is not included; `data/willems/README.md` says where to get it. The stress-test label files (`.npy`) are not included either. They are regenerated by the commands below, and every summary number is in the `results*/` JSON files.

```
cd v2
pip install -r requirements.txt
python -m pytest tests -q
python calibrate.py                                   # liquidity calibration -> results/calibration.json
CASH_SCALE=2.5 python criticality.py labels           # stress-test labels (hours on 2 cores)
python evaluate.py                                    # -> results/criticality.json
CASH_SCALE=1.0 SKIP_TWIN=1 OUT_DIR=results_stressed python criticality.py labels_test_only
CASH_SCALE=1.0 OUT_DIR=results_stressed python evaluate.py   # -> results_stressed/strategic.json
CASH_SCALE=1.0 OUT_DIR=results_stressed python failure_direction.py   # -> results_stressed/failure_direction.json
python willems_exp.py labels && python willems_exp.py evaluate   # -> results/willems.json
python arch_compare.py features && python arch_compare.py run    # GNN architectures -> results/arch_compare.json (about 4 hours on 2 cores)
python make_figures_v2.py
```

## References

- Arata, Y. (2019). Bankruptcy propagation on a customer-supplier network: An empirical analysis in Japan. RIETI Discussion Paper 18-E-040.
- Barrot, J.-N., & Sauvagnat, J. (2016). Input specificity and the propagation of idiosyncratic shocks in production networks. *Quarterly Journal of Economics*, 131(3).
- Battiston, S., Delli Gatti, D., Gallegati, M., Greenwald, B., & Stiglitz, J. E. (2007). Credit chains and bankruptcy propagation in production networks. *Journal of Economic Dynamics and Control*, 31(6).
- Cachon, G. P., & Lariviere, M. A. (1999). Capacity choice and allocation: Strategic behavior and supply chain performance. *Management Science*, 45(8).
- Cuñat, V. (2007). Trade credit: Suppliers as debt collectors and insurance providers. *Review of Financial Studies*, 20(2).
- Delli Gatti, D., Gallegati, M., Greenwald, B., Russo, A., & Stiglitz, J. E. (2008). Financially constrained fluctuations in an evolving network economy. NBER Working Paper 14112.
- Diem, C., Borsos, A., Reisch, T., Kertész, J., & Thurner, S. (2022). Quantifying firm-level economic systemic risk from nation-wide supply networks. *Scientific Reports*, 12.
- Inoue, H., & Todo, Y. (2019). Firm-level propagation of shocks through supply-chain networks. *Nature Sustainability*, 2.
- Jacobson, T., & von Schedvin, E. (2015). Trade credit and the propagation of corporate failure: An empirical analysis. *Econometrica*, 83(4).
- Kolay, M., Lemmon, M., & Tashjian, E. (2016). Spreading the misery? Sources of bankruptcy spillover in the supply chain. *Journal of Financial and Quantitative Analysis*, 51(6).
- Simchi-Levi, D., Schmidt, W., Wei, Y., et al. (2015). Identifying risks and mitigating disruptions in the automotive supply chain. *Interfaces*, 45(5).
- Willems, S. P. (2008). Real-world multiechelon supply chains used for inventory optimization. *Manufacturing & Service Operations Management*, 10(1).
- Wilner, B. S. (2000). The exploitation of relationships in financial distress: The case of trade credit. *Journal of Finance*, 55(1).
- Yang, S. A., Birge, J. R., & Parker, R. P. (2015). The supply chain effects of bankruptcy. *Management Science*, 61(10).
