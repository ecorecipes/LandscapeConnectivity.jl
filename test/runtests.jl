using Test
using LandscapeConnectivity
using EcologicalInterfaces
using Graphs
using LinearAlgebra
using Random
using SparseArrays
using Statistics
using Tables

@testset "LandscapeConnectivity" begin
    # Must run BEFORE loading weak-dependency packages so MissingConnectivityExtensionError
    # stubs are genuinely exercised.
    include("test_extension_stubs.jl")

    using ConservationPlanning: ConservationPlanning
    using DecisionAnalysis: DecisionAnalysis
    using EcologicalDistributionModels: EcologicalDistributionModels
    using HiGHS: HiGHS
    using JSON: JSON
    using Rasters: Rasters
    using ResilienceCore: ResilienceCore

    include("test_resistance_circuit.jl")
    include("test_habitat_rivers.jl")
    include("test_fragstats.jl")
    include("test_metapop_movement.jl")
    include("test_p2_gaps.jl")
    include("test_extensions.jl")
    include("test_algebraic_laws.jl")
    include("test_validation.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
