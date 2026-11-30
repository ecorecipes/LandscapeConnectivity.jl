# LandscapeConnectivity.jl

Landscape connectivity, circuit theory, habitat availability, dendritic river networks,
FRAGSTATS pattern metrics, spatially realistic metapopulations, and integrated
step-selection functions in Julia 1.13 for the `ecorecipes` ecosystem.

## Architecture and Design

- **Resistance & circuit-theory engine**: immutable [`ResistanceSurface`](@ref)
  implementing `EcologicalInterfaces.AbstractSpatialDomain`, Keeley et al. (2016) nonlinear
  [`suitability_to_resistance`](@ref), sparse 4- and 8-neighbour
  [`conductance_graph`](@ref), exact Dijkstra [`least_cost_distance`](@ref) /
  [`least_cost_corridor`](@ref), and McRae et al. (2008) grounded-Laplacian
  [`effective_resistance`](@ref), [`commute_distance`](@ref),
  [`current_density_map`](@ref), and [`omnidirectional_current_map`](@ref).
- **Habitat, rivers, pattern metrics, metapopulations & movement**:
  - Saura & Pascual-Hortal (2007) & Saura & Rubio (2010)
    [`integral_index_of_connectivity`](@ref), [`probability_of_connectivity`](@ref), and
    exact 3-fraction [`patch_importance_dpc`](@ref).
  - Cote et al. (2009) [`RiverNetwork`](@ref), [`dendritic_connectivity_index`](@ref)
    (`:diadromous` and `:potamodromous`), and [`barrier_removal_priority`](@ref).
  - McGarigal et al. (2012) [`patch_metrics`](@ref), [`class_metrics`](@ref), and
    [`landscape_metrics`](@ref).
  - Hanski & Ovaskainen (2000) [`MetapopulationLandscape`](@ref),
    [`metapopulation_capacity`](@ref), [`ifm_equilibrium`](@ref), and
    [`simulate_ifm`](@ref).
  - Avgar et al. (2016; 2017) [`StepData`](@ref), [`fit_issf`](@ref), [`rss`](@ref),
    [`log_rss`](@ref), [`simulate_movement`](@ref), and [`sample_available_steps`](@ref).
- **Strictly Catlab-free core (ADR 0009)**: zero dependency on `Catlab`, `GATlab`, or
  `ACSets`, and zero export or definition of reserved categorical or regret identifiers.
  Open resistor network gluing ([`OpenResistanceNetwork`](@ref),
  [`schur_complement_network`](@ref), [`glue_resistance_networks`](@ref)) lives cleanly in
  the core; see the [Categorical Blueprint](categorical.md) for the companion
  `CategoricalLandscapeConnectivity.jl` design.
- **Ecosystem weak-dependency extensions**:
  - `ResilienceCore`: `ResilienceCore.ProjectionMatrix(::MetapopulationLandscape)`,
    `derivation_events`, `derivation_ledger`, and [`resistance_coarsening_bound`](@ref).
  - `DecisionAnalysis`: [`connectivity_decision_problem`](@ref).
  - `ConservationPlanning`: [`as_connectivity_penalty`](@ref).
  - `EcologicalDistributionModels`: [`resistance_from_sdm`](@ref).

## Quick Start

```jldoctest
julia> using LandscapeConnectivity

julia> surf = ResistanceSurface([1.0 2.0 1.0; 1.0 10.0 1.0; 1.0 2.0 1.0]);

julia> round(least_cost_distance(surf, (1, 1), (3, 3); directions=8); digits=4)
4.6213

julia> round(effective_resistance(surf, (1, 1), (3, 3); directions=8); digits=4)
1.5643

julia> net = habitat_network([50.0, 1.0, 50.0], [1.0 0.9 0.01; 0.9 1.0 0.9; 0.01 0.9 1.0];
                             total_landscape_area=200.0);

julia> imp = patch_importance_dpc(net);

julia> imp.dpc_connector[2] > 40.0
true

julia> riv = RiverNetwork([10.0, 90.0], [(2, 1)]; passability_up=[0.0], passability_down=[1.0]);

julia> dendritic_connectivity_index(riv; mode=:diadromous)
10.0

julia> dendritic_connectivity_index(riv; mode=:potamodromous)
82.0
```
