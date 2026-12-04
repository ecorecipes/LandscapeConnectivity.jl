@testset "weak-dependency extension stubs (unloaded)" begin
    surf = ResistanceSurface([1.0 2.0; 2.0 1.0])
    river = RiverNetwork([5.0, 5.0], [(2, 1)]; passability_up = [0.2], passability_down = [0.8])

    err1 = try
        connectivity_decision_problem(river, [no_intervention], [(; passability_scale = 1.0)])
        nothing
    catch e
        e
    end
    @test err1 isa MissingConnectivityExtensionError
    @test err1.fn === :connectivity_decision_problem
    @test err1.pkg === :DecisionAnalysis
    @test occursin("DecisionAnalysis", sprint(showerror, err1))

    err2 = try
        as_connectivity_penalty(river)
        nothing
    catch e
        e
    end
    @test err2 isa MissingConnectivityExtensionError
    @test err2.fn === :as_connectivity_penalty
    @test err2.pkg === :ConservationPlanning
    @test occursin("ConservationPlanning", sprint(showerror, err2))

    err3 = try
        resistance_from_sdm(nothing)
        nothing
    catch e
        e
    end
    @test err3 isa MissingConnectivityExtensionError
    @test err3.fn === :resistance_from_sdm
    @test err3.pkg === :EcologicalDistributionModels
    @test occursin("EcologicalDistributionModels", sprint(showerror, err3))

    err4 = try
        resistance_coarsening_bound(surf, surf, [(1, 4)])
        nothing
    catch e
        e
    end
    @test err4 isa MissingConnectivityExtensionError
    @test err4.fn === :resistance_coarsening_bound
    @test err4.pkg === :ResilienceCore
    @test occursin("ResilienceCore", sprint(showerror, err4))

    err5 = try
        resistance_surface_from_raster(nothing)
        nothing
    catch e
        e
    end
    @test err5 isa MissingConnectivityExtensionError
    @test err5.fn === :resistance_surface_from_raster
    @test err5.pkg === :Rasters
    @test occursin("Rasters", sprint(showerror, err5))

    err6 = try
        resistance_surface_to_raster(surf)
        nothing
    catch e
        e
    end
    @test err6 isa MissingConnectivityExtensionError
    @test err6.fn === :resistance_surface_to_raster
    @test err6.pkg === :Rasters
    @test occursin("Rasters", sprint(showerror, err6))
end
