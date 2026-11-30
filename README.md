# LandscapeConnectivity.jl

Landscape connectivity, circuit theory, habitat availability, dendritic river networks,
FRAGSTATS pattern metrics, spatially realistic metapopulations, and integrated
step-selection functions in Julia 1.13 for the `ecorecipes` ecosystem.

## Core Capabilities

- **Resistance surfaces & least-cost modelling**: immutable `ResistanceSurface`
  (`EcologicalInterfaces.AbstractSpatialDomain`), Keeley et al. (2016) nonlinear
  `suitability_to_resistance` transforms (`:neg_exp`, `:linear`, `:power`, `:inverse`),
  4- and 8-neighbour distance-adjusted sparse `conductance_graph`, and exact sparse
  Dijkstra `least_cost_distance`, `least_cost_path`, and `least_cost_corridor`.
- **Circuit theory & open resistor networks**: McRae et al. (2008) sparse combinatorial
  `graph_laplacian`, grounded-Laplacian `effective_resistance`,
  `pairwise_resistance_matrix`, `commute_distance`, `current_density_map`,
  `omnidirectional_current_map`, plus Catlab-free Baez & Fong (2018)
  `OpenResistanceNetwork` Kron reduction (`schur_complement_network`) and boundary
  gluing (`glue_resistance_networks`).
- **Habitat availability indices**: Saura & Pascual-Hortal (2007) `IIC` and `PC` plus the
  exact Saura & Rubio (2010) three-fraction decomposition
  `dPC = dPC_intra + dPC_flux + dPC_connector` (`patch_importance_dpc`).
- **Dendritic river connectivity**: Cote et al. (2009) `RiverNetwork`,
  `dendritic_connectivity_index` (`:diadromous` `DCI_d` and `:potamodromous` `DCI_p`),
  exact/greedy `barrier_removal_priority`, and asymmetric `river_connectivity_weights`.
- **FRAGSTATS pattern metrics**: McGarigal et al. (2012) `label_patches`, `patch_metrics`
  (`AREA`, `PERIM`, `PARA`, `SHAPE`, `FRAC`), `class_metrics` (`CA`, `PLAND`, `NP`, `PD`,
  `LPI`, `TE`, `ED`, `AI`, `COHESION`, `DIVISION`, `MESH`), and `landscape_metrics` (`PR`,
  `SHDI`, `SIDI`, `SHEI`, `CONTAG`, `LPI`, `TE`, `ED`, `DIVISION`, `MESH`).
- **Spatially realistic metapopulations**: Hanski & Ovaskainen (2000)
  `MetapopulationLandscape`, `metapopulation_capacity` (`λ_M`, dominant eigenvector, patch
  values `V_i = λ_M v_i^2`), exact `ifm_equilibrium`, persistence check `λ_M > δ = e/c`,
  and seeded stochastic `simulate_ifm`.
- **Integrated Step-Selection Functions (iSSF)**: Avgar et al. (2016) matched case–control
  `StepData`, exact conditional logistic `fit_issf` (`ForwardDiff` + `Optim` with exact
  observed Fisher standard errors and concordance), Avgar et al. (2017) `rss` / `log_rss`,
  and biased/correlated random-walk `simulate_movement` + `sample_available_steps`.
- **Weak-dependency extensions**: `ResilienceCore` (`ProjectionMatrix`,
  `derivation_ledger`, `CoarseningBound`), `DecisionAnalysis`
  (`connectivity_decision_problem`), `ConservationPlanning` (`as_connectivity_penalty`),
  and `EcologicalDistributionModels` (`resistance_from_sdm`).

## Installation & Testing

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

## Vignettes & Documentation

```sh
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl
julia +1.13 --project=docs docs/make.jl --no-deploy
```

Cross-language validation against R (`gdistance`, `landscapemetrics`, `igraph`,
`survival::clogit`) and Python (`numpy`, `scipy`) is documented in
[validation/README.md](validation/README.md).
