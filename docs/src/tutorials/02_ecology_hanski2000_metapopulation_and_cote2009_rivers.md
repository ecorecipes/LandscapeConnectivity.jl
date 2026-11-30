# Metapopulation capacity (Hanski & Ovaskainen 2000) and dendritic river barrier prioritisation (Cote et al. 2009)
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Metapopulation capacity and extinction threshold (Hanski &
  Ovaskainen
  2000)](#part-1-metapopulation-capacity-and-extinction-threshold-hanski--ovaskainen-2000)
  - [Persistence threshold $\lambda_M > \delta = e/c$ and stochastic IFM
    verification](#persistence-threshold-lambda_m--delta--ec-and-stochastic-ifm-verification)
- [Part 2: Dendritic river connectivity and dam removal (Cote et
  al. 2009)](#part-2-dendritic-river-connectivity-and-dam-removal-cote-et-al-2009)
- [Part 3: Live wiring into `ConservationPlanning.jl` and
  `DecisionAnalysis.jl`](#part-3-live-wiring-into-conservationplanningjl-and-decisionanalysisjl)
  - [Upstream watershed reserve design via
    `ConservationPlanning.jl`](#upstream-watershed-reserve-design-via-conservationplanningjl)
  - [Dam-removal choice under flow uncertainty via
    `DecisionAnalysis.jl`](#dam-removal-choice-under-flow-uncertainty-via-decisionanalysisjl)
- [Summary](#summary)

## About this case study

Fragmented terrestrial patch networks and dammed dendritic river
networks share a common mathematical theme: **persistence and
longitudinal access exhibit sharp structural thresholds** that cannot be
understood from total habitat area alone.

1.  **Spatially realistic metapopulation theory** (**Hanski & Ovaskainen
    2000**, *“The metapopulation capacity of a fragmented landscape”*,
    *Nature* 404:755–758,
    [doi:10.1038/35008063](https://doi.org/10.1038/35008063)) proves
    that a species with extinction-to-colonisation ratio $\delta = e/c$
    persists in a fragmented network if and only if the landscape’s
    leading Perron–Frobenius eigenvalue — its **metapopulation capacity
    $\lambda_M$** — exceeds $\delta$, and ranks patch persistence value
    by $V_i = \lambda_M v_i^2$.
2.  **Dendritic river connectivity** (**Cote, Kehler, Bourne & Wiersma
    2009**, *“A new measure of longitudinal connectivity for stream
    networks”*, *Landscape Ecology* 24:101–113,
    [doi:10.1007/s10980-008-9283-y](https://doi.org/10.1007/s10980-008-9283-y))
    contrasts **diadromous** connectivity ($\mathrm{DCI}_d$,
    ocean-to-headwater migration) against **potamodromous** connectivity
    ($\mathrm{DCI}_p$, all-pairs freshwater access), showing why a
    single impassable dam near the river mouth devastates
    $\mathrm{DCI}_d$ while leaving $\mathrm{DCI}_p$ relatively intact —
    and why sequential downstream-first dam removal creates strong
    combinatorial unlocking synergies.

Every metric, equilibrium curve, stochastic trajectory, conservation
reserve plan (`ConservationPlanning.jl` + `HiGHS`), spectral elasticity
(`ResilienceCore.jl`), and decision-analytic recommendation
(`DecisionAnalysis.jl`) below is computed live.

## Part 1: Metapopulation capacity and extinction threshold (Hanski & Ovaskainen 2000)

We assemble a 16-patch dry-meadow network inspired by the Åland
Glanville fritillary (*Melitaea cinxia*) system, with patch areas
$A_i \in [0.4, 5.2]$ ha, spatial coordinates spanning a $7 \times 5$ km
domain, and inverse mean dispersal distance
$\alpha = 0.65\text{ km}^{-1}$. The symmetric landscape matrix is
$M_{ij} = \exp(-\alpha d_{ij}) A_i A_j$ ($i \ne j$, $M_{ii} = 0$).

``` julia
using ConservationPlanning
using DecisionAnalysis
using HiGHS
using LandscapeConnectivity
using LinearAlgebra
using Plots
using Random
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))

function build_hanski_network(; seed=2000)
    rng = Xoshiro(seed)
    n = 16
    # Core western cluster (patches 1-7), central bridge (8-10), eastern cluster (11-16)
    coords = [
        0.5 2.4;  1.1 3.4;  1.4 1.9;  1.8 2.8;  2.1 1.2;  2.4 2.4;  1.0 0.8;
        3.2 2.3;  3.6 3.5;  4.0 1.8;
        4.9 2.6;  5.3 1.4;  5.6 3.3;  6.0 2.1;  6.5 3.0;  6.2 0.7;
    ]
    areas = [2.8, 1.6, 4.4, 3.6, 1.9, 5.2, 1.1,
             2.2, 0.9, 2.5,
             3.8, 2.4, 1.7, 4.1, 1.3, 0.6]
    pnames = [Symbol(:P, i) for i in 1:n]
    D = [hypot(coords[i, 1] - coords[j, 1], coords[i, 2] - coords[j, 2])
         for i in 1:n, j in 1:n]
    mp = MetapopulationLandscape(areas, D; alpha=0.65, patch_names=pnames)
    return mp, coords
end

mp, coords = build_hanski_network()
cap = metapopulation_capacity(mp)
drops = patch_removal_capacity(mp)

# Verify exact parity with ResilienceCore.ProjectionMatrix
pm_rc = ResilienceCore.ProjectionMatrix(mp)
lam_rc = ResilienceCore.growth_rate(pm_rc)

println("Metapopulation capacity λ_M = ", round(cap.lambda_m; digits=4),
        " (ResilienceCore.growth_rate = ", round(lam_rc; digits=4), ")")

top8 = cap.ranking[1:8]
rows_mp = [[mp.patch_names[i], mp.areas[i], cap.eigenvector[i],
            cap.patch_contributions[i], drops[i]] for i in top8]

md_table(["Patch", "Area (ha)", "Eigenvector v", "Patch value V",
          "Exact removal Δλ_M"], rows_mp; digits=3)
```

    Metapopulation capacity λ_M = 32.8634 (ResilienceCore.growth_rate = 32.8634)

| Patch | Area (ha) | Eigenvector v | Patch value V | Exact removal Δλ_M |
|:------|----------:|--------------:|--------------:|-------------------:|
| `P6`  |       5.2 |         0.508 |         8.477 |             10.862 |
| `P3`  |       4.4 |         0.431 |         6.096 |              7.001 |
| `P4`  |       3.6 |         0.416 |           5.7 |              6.535 |
| `P8`  |       2.2 |         0.261 |         2.246 |               2.39 |
| `P1`  |       2.8 |         0.245 |         1.968 |              2.048 |
| `P11` |       3.8 |         0.242 |         1.918 |              1.862 |
| `P10` |       2.5 |         0.221 |         1.599 |              1.641 |
| `P5`  |       1.9 |         0.207 |         1.415 |               1.47 |

Notice how patch `P6` (5.2 ha, centrally situated inside the dense
western cluster) carries the largest single persistence contribution
$V_i = \lambda_M v_i^2$, and the eigenvector approximation $V_i$ closely
tracks the exact removal drop $\Delta\lambda_{M, i}$ across all patches.

### Persistence threshold $\lambda_M > \delta = e/c$ and stochastic IFM verification

Sweeping $\delta = e/c$ across $\lambda_M$ reproduces the classic
transcritical phase transition of **Hanski & Ovaskainen (2000)** Fig. 1:
positive equilibrium occupancy $p^*$ emerges continuously as $\delta$
falls below $\lambda_M$ and collapses identically to zero for all
$\delta \ge \lambda_M$. We overlay seeded stochastic Incidence Function
Model trajectories (`simulate_ifm`) both safely below threshold
($\delta = 0.35\,\lambda_M$) and above threshold
($\delta = 1.30\,\lambda_M$).

``` julia
deltas = collect(range(0.05 * cap.lambda_m, 1.35 * cap.lambda_m; length=40))
w_occ = [ifm_equilibrium(mp, d).weighted_occupancy for d in deltas]
m_occ = [ifm_equilibrium(mp, d).mean_occupancy for d in deltas]

p_phase = plot(deltas ./ cap.lambda_m, w_occ;
               xlabel="Extinction-to-colonisation ratio δ / λ_M",
               ylabel="Equilibrium occupancy",
               label="Area-weighted p*",
               title="Hanski & Ovaskainen (2000) persistence threshold")
plot!(p_phase, deltas ./ cap.lambda_m, m_occ; label="Unweighted mean p*", linestyle=:dash)
vline!(p_phase, [1.0]; color=:red, linestyle=:dot, label="Threshold δ = λ_M")

# Stochastic IFM trajectories (c = 0.04; e chosen so δ/λ_M = 0.35 vs 1.30)
c_rate = 0.04
sim_persist = simulate_ifm(mp, c_rate, 0.35 * cap.lambda_m * c_rate; steps=80,
                           rng=Xoshiro(2000))
sim_extinct = simulate_ifm(mp, c_rate, 1.30 * cap.lambda_m * c_rate; steps=80,
                           rng=Xoshiro(2001))

p_sim = plot(0:80, sim_persist.area_weighted_occupancy;
             xlabel="Time step (years)", ylabel="Area-weighted occupancy",
             label="δ = 0.35 λ_M (persists)",
             title="Stochastic IFM trajectories", ylims=(0, 1.05))
plot!(p_sim, 0:80, sim_extinct.area_weighted_occupancy;
      label="δ = 1.30 λ_M (collapses)", color=:crimson)
hline!(p_sim, [ifm_equilibrium(mp, 0.35 * cap.lambda_m).weighted_occupancy];
       linestyle=:dash, color=:black, label="Deterministic p* (0.35 λ_M)")

png_figure(plot(p_phase, p_sim; layout=(1, 2), size=(760, 340)))
```

![](02_ecology_hanski2000_metapopulation_and_cote2009_rivers_files/figure-commonmark/cell-3-output-1.png)

## Part 2: Dendritic river connectivity and dam removal (Cote et al. 2009)

We now construct a 12-reach salmonid watershed draining into an estuary
(`R1_estuary`) with 6 anthropogenic barriers (dams and perched culverts)
of differing upstream/downstream passabilities and removal costs:

- `D1_estuary_weir` sits just above the mouth (blocking 89% of watershed
  stream length from ocean-migrating diadromous fish with
  $p^{\mathrm{up}} = 0.10$!).
- `D2_mainstem_dam` sits mid-basin above the confluence, gating the
  large upper west tributaries (`R5`, `R6`, `R9`, `R10`).
- Four additional tributary dams/culverts (`D3`–`D6`) further fragment
  upper branches.

``` julia
reach_names = [
    :R1_estuary, :R2_lower_main, :R3_mid_main, :R4_east_trib,
    :R5_west_fork, :R6_north_fork, :R7_east_upper, :R8_east_head,
    :R9_west_headA, :R10_west_headB, :R11_north_headA, :R12_north_headB,
]
lengths = [11.0, 12.0, 14.0, 10.0, 13.0, 15.0, 9.0, 8.0, 11.0, 12.0, 10.0, 15.0]
edges = [
    (2, 1),   # e1: D1_estuary_weir
    (3, 2),   # e2: D2_mainstem_dam
    (4, 2),   # e3: D3_east_culvert
    (5, 3),   # e4: D4_west_dam
    (6, 3),   # e5: D5_north_dam
    (7, 4),   # e6: open east channel
    (8, 7),   # e7: D6_east_head_weir
    (9, 5),   # e8: open
    (10, 5),  # e9: open
    (11, 6),  # e10: open
    (12, 6),  # e11: open
]
p_up = [0.10, 0.25, 0.35, 0.15, 0.20, 1.0, 0.10, 1.0, 1.0, 1.0, 1.0]
p_dn = [0.85, 0.90, 0.95, 0.85, 0.90, 1.0, 0.90, 1.0, 1.0, 1.0, 1.0]
bnames = [:D1_estuary_weir, :D2_mainstem_dam, :D3_east_culvert, :D4_west_dam,
          :D5_north_dam, :open_east, :D6_east_head_weir, :open_wA, :open_wB,
          :open_nA, :open_nB]
bcosts = [5.5, 4.5, 2.0, 3.0, 3.5, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0]

river = RiverNetwork(lengths, edges; reach_names=reach_names, outlet=:R1_estuary,
                     passability_up=p_up, passability_down=p_dn,
                     barrier_names=bnames, barrier_costs=bcosts)

dci_d0 = dendritic_connectivity_index(river; mode=:diadromous)
dci_p0 = dendritic_connectivity_index(river; mode=:potamodromous)

bp_d = barrier_removal_priority(river; mode=:diadromous)
bp_p = barrier_removal_priority(river; mode=:potamodromous)

dam_idxs = [1, 2, 3, 4, 5, 7]
rows_riv = [[river.barrier_names[k], river.barrier_costs[k], river.passability_up[k],
             bp_d.marginal_gain[k], bp_p.marginal_gain[k]] for k in dam_idxs]

println("Baseline river connectivity: DCI_d = ", round(dci_d0; digits=2),
        "% vs DCI_p = ", round(dci_p0; digits=2), "%")
md_table(["Barrier", "Cost (M USD)", "p_up", "Single ΔDCI_d (%)", "Single ΔDCI_p (%)"],
         rows_riv; digits=2)
```

    Baseline river connectivity: DCI_d = 9.34% vs DCI_p = 23.59%

| Barrier             | Cost (M USD) | p_up | Single ΔDCI_d (%) | Single ΔDCI_p (%) |
|:--------------------|-------------:|-----:|------------------:|------------------:|
| `D1_estuary_weir`   |          5.5 |  0.1 |             15.92 |               2.5 |
| `D2_mainstem_dam`   |          4.5 | 0.25 |              1.21 |              3.98 |
| `D3_east_culvert`   |            2 | 0.35 |               0.8 |              2.52 |
| `D4_west_dam`       |            3 | 0.15 |              0.43 |               8.2 |
| `D5_north_dam`      |          3.5 |  0.2 |              0.45 |              7.69 |
| `D6_east_head_weir` |          1.5 |  0.1 |              0.15 |              1.87 |

Cote et al. (2009)’s core finding jumps straight off the page:

- Baseline **diadromous** connectivity $\mathrm{DCI}_d$ (`9.34%`) is
  severely depressed relative to **potamodromous** connectivity
  $\mathrm{DCI}_p$ (`23.59%`) because `D1_estuary_weir` chokes ocean
  access to the entire basin.
- Removing `D4_west_dam` or `D5_north_dam` alone produces tiny
  single-barrier $\Delta\mathrm{DCI}_d$ (`0.43%`–`0.45%`) because fish
  are still blocked downstream by `D1` and `D2`!
- Under a restoration budget sweep, exact combinatorial optimisation
  unlocks these upstream dams **jointly** with `D1_estuary_weir` and
  `D2_mainstem_dam`:

``` julia
budgets = collect(0.0:1.5:20.0)
dci_exact = [barrier_removal_priority(river; mode=:diadromous, budget=b,
                                      method=:exact).achieved_dci for b in budgets]
dci_greedy = [barrier_removal_priority(river; mode=:diadromous, budget=b,
                                       method=:greedy).achieved_dci for b in budgets]
dci_potam = [barrier_removal_priority(river; mode=:potamodromous, budget=b,
                                      method=:exact).achieved_dci for b in budgets]

plt_bud = plot(budgets, dci_exact; xlabel="Barrier removal budget (\$M)",
               ylabel="Achieved DCI (%)", label="Diadromous (exact optimal)",
               title="Dendritic barrier-removal Pareto curves (Cote et al. 2009)",
               ylims=(0, 104))
plot!(plt_bud, budgets, dci_greedy; label="Diadromous (sequential greedy)",
      linestyle=:dash)
plot!(plt_bud, budgets, dci_potam; label="Potamodromous (exact optimal)",
      linestyle=:dot)
png_figure(plt_bud)
```

![](02_ecology_hanski2000_metapopulation_and_cote2009_rivers_files/figure-commonmark/cell-5-output-1.png)

## Part 3: Live wiring into `ConservationPlanning.jl` and `DecisionAnalysis.jl`

### Upstream watershed reserve design via `ConservationPlanning.jl`

Freshwater conservation planning requires protecting **upstream
catchments** of any selected downstream reach so sediment, thermal, and
migratory regimes remain intact (Hermoso et al. 2011).
`as_connectivity_penalty(prob, river; ...)` passes the exact asymmetric
upstream-to-downstream matrix from `LandscapeConnectivity.jl` directly
into a `ConservationPlanning.ConservationProblem` solved to global MILP
optimality with `HiGHS`:

``` julia
reach_costs = [14.0, 11.0, 10.0, 9.0, 8.5, 9.5, 7.5, 6.0, 7.0, 8.0, 7.5, 9.0]
# Representation of 3 aquatic conservation features: salmon spawning, lamprey, stonefly
rep = [
    0.45 0.60 0.10;  # R1_estuary
    0.50 0.55 0.20;  # R2_lower_main
    0.65 0.45 0.35;  # R3_mid_main
    0.40 0.50 0.40;  # R4_east_trib
    0.80 0.30 0.55;  # R5_west_fork
    0.85 0.25 0.60;  # R6_north_fork
    0.35 0.40 0.50;  # R7_east_upper
    0.20 0.25 0.70;  # R8_east_head
    0.75 0.15 0.80;  # R9_west_headA
    0.70 0.20 0.75;  # R10_west_headB
    0.60 0.15 0.85;  # R11_north_headA
    0.90 0.20 0.70;  # R12_north_headB
]

cp_base = ConservationProblem(reach_costs, rep;
                              unit_names=river.reach_names,
                              feature_names=[:salmon, :lamprey, :stonefly],
                              targets=RelativeTarget(0.45))

cp_unconn = solve_plan(cp_base, MinSetObjective(); optimizer=HiGHS.Optimizer)
cp_conn_prob = as_connectivity_penalty(cp_base, river; penalty=12.0, decay=0.0,
                                       transitive=true, use_passability=true)
cp_conn = solve_plan(cp_conn_prob, MinSetObjective(); optimizer=HiGHS.Optimizer)

# Evaluate the unconnected plan's river connectivity penalty on the same matrix
W_riv = as_connectivity_penalty(river; decay=0.0, transitive=true, use_passability=true)
unconn_pen = connectivity_penalty_value(cp_conn_prob, cp_unconn.selected)

sel_unconn = [river.reach_names[i] for i in 1:12 if cp_unconn.selected[i] > 0.5]
sel_conn = [river.reach_names[i] for i in 1:12 if cp_conn.selected[i] > 0.5]

md_table(["Reserve plan", "Selected reaches", "Acquisition cost (M USD)",
          "River penalty (unweighted)", "Targets met"],
         [["Unconnected MILP (λ_c = 0)", length(sel_unconn), cp_unconn.cost,
           unconn_pen, all(cp_unconn.targets_met)],
          ["River-connected MILP (λ_c = 12)", length(sel_conn), cp_conn.cost,
           cp_conn.connectivity_penalty, all(cp_conn.targets_met)]]; digits=2)
```

| Reserve plan | Selected reaches | Acquisition cost (M USD) | River penalty (unweighted) | Targets met |
|:---|---:|---:|---:|---:|
| Unconnected MILP (λ_c = 0) | 6 | 47 | 1 | yes |
| River-connected MILP (λ_c = 12) | 7 | 53.5 | 0 | yes |

### Dam-removal choice under flow uncertainty via `DecisionAnalysis.jl`

Finally, suppose river discharge regimes are uncertain across three
hydrological climate states (`:drought`, `:baseline`, `:high_flow`) that
scale barrier passability by `0.45×`, `1.0×`, and `1.6×` (prior belief
`[0.35, 0.45, 0.20]`). We evaluate four candidate dam-removal portfolios
within a 10M USD capital envelope using `connectivity_decision_problem`
(net utility = $\mathrm{DCI}_d - 2.6 \times \text{cost}$):

``` julia
actions_dam = [
    :status_quo => no_intervention,
    :remove_estuary => BarrierRemovalAction(:remove_estuary, [:D1_estuary_weir]),
    :remove_estuary_east => BarrierRemovalAction(:remove_estuary_east,
                                                 [:D1_estuary_weir, :D3_east_culvert]),
    :remove_mainstem_pair => BarrierRemovalAction(:remove_mainstem_pair,
                                                  [:D1_estuary_weir, :D2_mainstem_dam]),
]

hydro_scenarios = [
    :drought => (; passability_scale=0.45),
    :baseline => (; passability_scale=1.00),
    :high_flow => (; passability_scale=1.60),
]

dp_riv = connectivity_decision_problem(river, actions_dam, hydro_scenarios;
                                       weights=[0.35, 0.45, 0.20],
                                       cost_weight=2.6,
                                       baseline=:status_quo,
                                       mode=:diadromous)

meu = decide(dp_riv, MaxExpectedUtility())
mmr = decide(dp_riv, MinimaxRegret())
maximin = decide(dp_riv, Maximin())
evpi_val = evpi(dp_riv)

rows_da = [[a, meu.scores[i], mmr.scores[i], maximin.scores[i]]
           for (i, a) in enumerate(action_labels(dp_riv.payoff))]

println("MaxExpectedUtility choice = ", first_choice(meu),
        " | MinimaxRegret choice = ", first_choice(mmr),
        " | EVPI = ", round(evpi_val; digits=3))

md_table(["Portfolio", "Expected net utility", "Max Savage regret",
          "Worst-case utility"], rows_da; digits=2)
```

    MaxExpectedUtility choice = remove_estuary_east | MinimaxRegret choice = remove_estuary_east | EVPI = 1.21

| Portfolio | Expected net utility | Max Savage regret | Worst-case utility |
|:---|---:|---:|---:|
| `status_quo` | 9.44 | 11.71 | 8.02 |
| `remove_estuary` | 10.12 | 4.83 | 3.19 |
| `remove_estuary_east` | 13.19 | 2.31 | 5.89 |
| `remove_mainstem_pair` | 11.51 | 6.18 | 1.85 |

## Summary

- **Metapopulation capacity (Hanski & Ovaskainen 2000)**:
  `metapopulation_capacity`, `ifm_equilibrium`, and `simulate_ifm`
  recover the exact transcritical persistence threshold
  $\lambda_M = \delta$ and bridge directly into
  `ResilienceCore.ProjectionMatrix`.
- **Dendritic river connectivity (Cote et al. 2009)**:
  `dendritic_connectivity_index` and `barrier_removal_priority` separate
  diadromous and potamodromous restoration needs and wire straight into
  `ConservationPlanning.jl` (`as_connectivity_penalty`) and
  `DecisionAnalysis.jl` (`connectivity_decision_problem`).
