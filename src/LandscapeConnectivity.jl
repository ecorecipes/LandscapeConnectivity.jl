"""
    LandscapeConnectivity

Landscape connectivity, circuit theory, habitat availability, dendritic river networks,
FRAGSTATS pattern metrics, spatially realistic metapopulations, and integrated
step-selection functions in Julia 1.13 for the `ecorecipes` ecosystem.

Provides:
- **Resistance surfaces & least-cost modelling**: [`ResistanceSurface`](@ref)
  (`EcologicalInterfaces.AbstractSpatialDomain`), Keeley et al. (2016)
  [`suitability_to_resistance`](@ref), [`conductance_graph`](@ref),
  [`least_cost_distance`](@ref), [`least_cost_path`](@ref), and
  [`least_cost_corridor`](@ref).
- **Circuit theory & open resistor networks**: McRae et al. (2008)
  [`graph_laplacian`](@ref), [`effective_resistance`](@ref),
  [`pairwise_resistance_matrix`](@ref), [`commute_distance`](@ref),
  [`current_density_map`](@ref), [`omnidirectional_current_map`](@ref), and open resistor
  networks with boundary terminals ([`OpenResistanceNetwork`](@ref),
  [`schur_complement_network`](@ref), [`glue_resistance_networks`](@ref)).
- **Habitat availability indices**: Saura & Pascual-Hortal (2007) & Saura & Rubio (2010)
  [`HabitatNetwork`](@ref), [`integral_index_of_connectivity`](@ref),
  [`probability_of_connectivity`](@ref), and exact three-fraction
  [`patch_importance_dpc`](@ref) (`dPC_intra`, `dPC_flux`, `dPC_connector`).
- **Dendritic river connectivity**: Cote et al. (2009) [`RiverNetwork`](@ref),
  [`dendritic_connectivity_index`](@ref) (`DCI_d`, `DCI_p`),
  [`barrier_removal_priority`](@ref), and [`river_connectivity_weights`](@ref).
- **FRAGSTATS pattern metrics**: McGarigal et al. (2012) [`label_patches`](@ref),
  [`patch_metrics`](@ref), [`class_metrics`](@ref), and [`landscape_metrics`](@ref).
- **Spatially realistic metapopulations**: Hanski & Ovaskainen (2000)
  [`MetapopulationLandscape`](@ref), [`metapopulation_capacity`](@ref),
  [`ifm_equilibrium`](@ref), and seeded stochastic [`simulate_ifm`](@ref).
- **Integrated Step-Selection Functions (iSSF)**: Avgar et al. (2016) [`StepData`](@ref),
  [`fit_issf`](@ref), [`rss`](@ref), [`log_rss`](@ref), [`simulate_movement`](@ref), and
  [`sample_available_steps`](@ref).
- **Ecosystem adapters & weak-dependency extensions**:
  [`ConnectivityManagementProblem`](@ref) implementing `EcologicalInterfaces`, plus
  optional extensions for `ResilienceCore`, `DecisionAnalysis`, `ConservationPlanning`,
  `EcologicalDistributionModels`, and `Rasters`.
"""
module LandscapeConnectivity

using EcologicalInterfaces: EcologicalInterfaces, AbstractEcologicalAction,
    AbstractSpatialDomain, NoIntervention, apply_action,
    draw_weights, no_intervention, outcome, parameter_draws,
    simulate, spatial_crs, spatial_extent, spatial_orientation,
    spatial_resolution, with_parameters
using ForwardDiff: ForwardDiff
using Graphs: Graphs
using LinearAlgebra: Diagonal, Symmetric, cholesky, dot, eigen, eigvals, issuccess, lu, mul!,
    norm
using LogExpFunctions: logsumexp
using Logging: @warn
using Optim: Optim
using Random: AbstractRNG, Xoshiro
using SparseArrays: SparseMatrixCSC, nnz, nonzeros, nzrange, rowvals, sparse, spdiagm
using SpecialFunctions: besseli, erfc
using Statistics: mean, var
using Tables: Tables

# Exceptions
export ConnectivityError, ResistanceDomainError, GraphTopologyError, MovementModelError,
    MissingConnectivityExtensionError

# Resistance surfaces & least-cost modelling
export ResistanceSurface, LeastCostPath, LeastCostCorridor
export n_cells, cell_index, cell_coords, coarsen_resistance, reorient_surface
export suitability_to_resistance, conductance_graph
export least_cost_distance, pairwise_least_cost_matrix, least_cost_path,
    least_cost_corridor

# Circuit theory & open resistor networks
export CurrentMap, OmnidirectionalCurrentMap, OpenResistanceNetwork
export graph_laplacian, effective_resistance, pairwise_resistance_matrix
export commute_distance, pairwise_commute_matrix
export current_density_map, omnidirectional_current_map
export boundary_nodes, open_network_from_surface, schur_complement_network,
    glue_resistance_networks, resistance_to_migration_matrix,
    DispersalLaplacian, resistance_to_dispersal_laplacian

# Habitat availability indices (Saura & Pascual-Hortal 2007; Saura & Rubio 2010)
export HabitatNetwork, PatchImportance
export habitat_network, habitat_network_from_distances, max_product_probabilities
export integral_index_of_connectivity, probability_of_connectivity, patch_importance_dpc

# Dendritic river connectivity (Cote et al. 2009)
export RiverNetwork, BarrierPriority
export dendritic_connectivity_index, barrier_removal_priority, river_connectivity_weights,
    remove_barriers

# FRAGSTATS pattern metrics (McGarigal et al. 2012)
export PatchMetricRow, ClassMetricRow, LandscapeMetricsResult
export label_patches, patch_metrics, class_metrics, landscape_metrics

# Spatially realistic metapopulations (Hanski 1994; Hanski & Ovaskainen 2000)
export MetapopulationLandscape, MetapopulationCapacity, MetapopulationEquilibrium,
    IFMSimulation, SpatialInsuranceResult, DispersalRescueWindow
export metapopulation_capacity, patch_removal_capacity, metapopulation_persists,
    ifm_equilibrium, simulate_ifm, loreau_synchrony, spatial_insurance_index,
    dispersal_rescue_window

# Integrated Step-Selection Functions & movement simulation (Avgar et al. 2016)
export StepData, ISSFResult, MovementTrajectory
export fit_issf, rss, log_rss, simulate_movement, sample_available_steps

# Ecosystem adapters & weak-dependency extension stubs
export BarrierRemovalAction, CorridorRestorationAction, PatchProtectionAction,
    ConnectivityManagementProblem
export connectivity_decision_problem, as_connectivity_penalty, resistance_from_sdm,
    resistance_coarsening_bound, resistance_surface_from_raster,
    resistance_surface_to_raster

include("errors.jl")
include("resistance.jl")
include("circuit.jl")
include("habitat_availability.jl")
include("rivers.jl")
include("fragstats.jl")
include("metapopulation.jl")
include("movement.jl")
include("interfaces.jl")

end # module LandscapeConnectivity
