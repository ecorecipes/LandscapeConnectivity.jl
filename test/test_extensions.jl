@testset "EcologicalInterfaces adapters and all four weak-dependency extensions" begin
    # ------------------------------------------------------------------
    # 1. EcologicalInterfaces verbs on ConnectivityManagementProblem
    # ------------------------------------------------------------------
    river = RiverNetwork(
        [10.0, 20.0, 30.0, 40.0],
        [(2, 1), (3, 2), (4, 2)];
        reach_names = [:mouth, :lower, :west_fork, :east_fork],
        passability_up = [0.1, 0.2, 0.3],
        passability_down = [0.9, 0.9, 0.9],
        barrier_names = [:dam_low, :dam_west, :dam_east],
        barrier_costs = [5.0, 3.0, 3.5]
    )

    prob_r = ConnectivityManagementProblem(river; mode = :diadromous)
    a_none = no_intervention
    a_low = BarrierRemovalAction(:remove_low, [:dam_low])
    a_all = BarrierRemovalAction(:remove_all, [:dam_low, :dam_west, :dam_east])

    o_none = outcome(prob_r, simulate(apply_action(prob_r, a_none)))
    o_low = outcome(prob_r, simulate(apply_action(prob_r, a_low)))
    o_all = outcome(prob_r, simulate(apply_action(prob_r, a_all)))
    @test o_none.dci < o_low.dci < o_all.dci
    @test isapprox(o_all.dci, 100.0; atol = 1.0e-12)
    @test isapprox(o_low.restoration_cost, 5.0; atol = 1.0e-12)

    # with_parameters updates passability immutably
    prob_r2 = with_parameters(prob_r, (; passability_scale = 0.5))
    @test outcome(prob_r2, simulate(prob_r2)).dci < o_none.dci
    @test river.passability_up[1] == 0.1  # original unchanged

    # ResistanceSurface corridor restoration adapter
    R_mat = fill(20.0, 4, 4)
    R_mat[:, 1] .= 1.0
    R_mat[:, 4] .= 1.0
    surf = ResistanceSurface(R_mat; orientation = :south_up)
    prob_s = ConnectivityManagementProblem(surf; focal_pairs = [((2, 1), (2, 4))])
    a_corr = CorridorRestorationAction(:open_bridge, [(2, 2), (2, 3)], 1.0; cost = 8.0)
    prob_s_scaled = with_parameters(prob_s, (; resistance_multiplier = 1.5))
    @test spatial_orientation(prob_s_scaled.target) === :south_up
    sol_s0 = simulate(prob_s)
    sol_s1 = simulate(apply_action(prob_s, a_corr))
    @test spatial_orientation(sol_s0.surface) === :south_up
    @test spatial_orientation(sol_s1.surface) === :south_up
    o_s0 = outcome(prob_s, sol_s0)
    o_s1 = outcome(prob_s, sol_s1)
    @test o_s1.mean_effective_resistance < o_s0.mean_effective_resistance
    @test o_s1.mean_least_cost < o_s0.mean_least_cost

    # ------------------------------------------------------------------
    # 2. Extension 1: ResilienceCore
    # ------------------------------------------------------------------
    mp = MetapopulationLandscape(
        [3.0, 5.0, 4.0],
        [0.0 1.2 2.4; 1.2 0.0 1.0; 2.4 1.0 0.0];
        alpha = 0.5
    )
    pm = ResilienceCore.ProjectionMatrix(mp)
    @test pm isa ResilienceCore.ProjectionMatrix
    cap = metapopulation_capacity(mp)
    @test isapprox(ResilienceCore.growth_rate(pm), cap.lambda_m; atol = 1.0e-10)
    el = ResilienceCore.elasticity(pm)
    @test isapprox(sum(el), 1.0; atol = 1.0e-10)

    # Derivation events & ledgers across model types
    for obj in (
            river, mp, open_network_from_surface(surf; name = :s4, directions = 4),
            current_density_map(surf, (2, 1), (2, 4)),
        )
        evs = ResilienceCore.derivation_events(obj)
        led = ResilienceCore.derivation_ledger(obj)
        @test length(evs) == 1
        @test led isa ResilienceCore.ModelLedger
    end

    # Fine-vs-coarse resistance surface CoarseningBound
    fine_s = ResistanceSurface(
        [
            1.0 2.0 8.0 10.0;
            1.5 2.5 9.0 12.0;
            3.0 4.0 2.0 1.5;
            4.0 5.0 1.5 1.0
        ]; cell_size = 1.0
    )
    coarse_s = coarsen_resistance(fine_s, 2; aggregation = :harmonic)
    cb = resistance_coarsening_bound(fine_s, coarse_s, [((1, 1), (4, 4)), ((1, 4), (4, 1))])
    @test cb isa ResilienceCore.CoarseningBound
    @test cb.error_bound >= 0.0
    @test isfinite(cb.error_bound)
    @test cb == ResilienceCore.coarsening_bound(
        fine_s, coarse_s,
        [((1, 1), (4, 4)), ((1, 4), (4, 1))]
    )

    # Kron-reduction CoarseningBound is exact zero discrepancy!
    onet = open_network_from_surface(
        fine_s; name = :fine_net, directions = 4,
        ports = (:west, :east)
    )
    knet = schur_complement_network(onet)
    cb_kron = resistance_coarsening_bound(onet, knet)
    @test cb_kron isa ResilienceCore.CoarseningBound
    @test cb_kron.error_bound < 1.0e-11

    # ------------------------------------------------------------------
    # 3. Extension 2: DecisionAnalysis
    # ------------------------------------------------------------------
    scenarios = [
        :drought => (; passability_scale = 0.5),
        :normal => (; passability_scale = 1.0),
        :high_flow => (; passability_scale = 1.5),
    ]
    actions_r = [
        :status_quo => no_intervention,
        :remove_low => a_low,
        :remove_west => BarrierRemovalAction(:remove_west, [:dam_west]),
        :remove_all => a_all,
    ]
    dp = connectivity_decision_problem(
        river, actions_r, scenarios;
        weights = [0.3, 0.5, 0.2],
        cost_weight = 2.0,
        baseline = :status_quo,
        mode = :diadromous
    )
    @test dp isa DecisionAnalysis.DecisionProblem
    res_meu = DecisionAnalysis.decide(dp, DecisionAnalysis.MaxExpectedUtility())
    res_mmr = DecisionAnalysis.decide(dp, DecisionAnalysis.MinimaxRegret())
    @test res_meu isa DecisionAnalysis.DecisionResult
    @test res_mmr isa DecisionAnalysis.DecisionResult
    @test DecisionAnalysis.evpi(dp) >= -1.0e-12

    # Corridor restoration decision problem under uncertain resistance contrast
    dp_s = connectivity_decision_problem(
        prob_s,
        [:none => no_intervention, :corridor => a_corr],
        [
            :low_c => (; resistance_multiplier = 0.8),
            :high_c => (; resistance_multiplier = 1.5),
        ];
        cost_weight = 0.05
    )
    @test dp_s isa DecisionAnalysis.DecisionProblem
    @test DecisionAnalysis.first_choice(
        DecisionAnalysis.decide(
            dp_s,
            DecisionAnalysis.MaxExpectedUtility()
        )
    ) in
        (:none, :corridor)

    # ------------------------------------------------------------------
    # 4. Extension 3: ConservationPlanning
    # ------------------------------------------------------------------
    W_cp_river = as_connectivity_penalty(
        river; decay = 0.1, transitive = true,
        use_passability = true
    )
    @test W_cp_river isa SparseMatrixCSC{Float64, Int}
    @test size(W_cp_river) == (4, 4)
    # Upstream -> downstream entries positive, reverse entries zero
    @test W_cp_river[4, 1] > 0.0 && W_cp_river[1, 4] == 0.0

    # Feed straight into ConservationPlanning.ConservationProblem & solve with HiGHS!
    cp_costs = [10.0, 8.0, 7.0, 9.0]
    cp_rep = [0.6 0.1; 0.3 0.4; 0.2 0.7; 0.5 0.6]
    cp_base = ConservationPlanning.ConservationProblem(
        cp_costs, cp_rep;
        unit_names = river.reach_names,
        feature_names = [:salmon, :trout],
        targets = ConservationPlanning.RelativeTarget(0.4)
    )
    cp_conn = as_connectivity_penalty(
        cp_base, river; penalty = 5.0, decay = 0.0,
        use_passability = true
    )
    sol_cp = ConservationPlanning.solve_plan(
        cp_conn,
        ConservationPlanning.MinSetObjective();
        optimizer = HiGHS.Optimizer
    )
    @test sol_cp.status === :optimal
    @test all(sol_cp.targets_met)

    # Surface & habitat network connectivity penalties
    W_cp_surf = as_connectivity_penalty(
        surf; mode = :conductance, directions = 4,
        normalize = true
    )
    @test size(W_cp_surf) == (16, 16)
    @test isapprox(maximum(nonzeros(W_cp_surf)), 1.0; atol = 1.0e-12)

    hnet = habitat_network([10.0, 5.0, 10.0], [1.0 0.7 0.2; 0.7 1.0 0.8; 0.2 0.8 1.0])
    W_cp_hab = as_connectivity_penalty(hnet)
    @test size(W_cp_hab) == (3, 3)
    @test isapprox(W_cp_hab[1, 3], 0.56; atol = 1.0e-12)  # max-product 0.7 * 0.8 = 0.56

    # ------------------------------------------------------------------
    # 5. Extension 4: EcologicalDistributionModels
    # ------------------------------------------------------------------
    xs = collect(0.5:1.0:5.5)
    ys = collect(0.5:1.0:4.5)
    elev = [100.0 * r + 20.0 * c for r in 1:5, c in 1:6]
    mask = trues(5, 6)
    mask[3, 3] = false
    mask[1, 2] = false
    grid = EcologicalDistributionModels.EnvironmentalGrid(
        xs, ys, (; elev = elev);
        mask = mask, crs = "EPSG:32618"
    )
    vals = [mask[r, c] ? clamp(0.1 + 0.15 * r, 0.0, 1.0) : NaN for r in 1:5, c in 1:6]
    pred = EcologicalDistributionModels.SpatialPrediction(
        grid, vals, nothing, :cloglog,
        :pa_sdm
    )
    rs_sdm = resistance_from_sdm(pred; method = :neg_exp, c = 3.0, min_res = 1.0, max_res = 50.0)
    @test rs_sdm isa ResistanceSurface
    @test size(rs_sdm) == (5, 6)
    @test spatial_crs(rs_sdm) == "EPSG:32618"
    @test spatial_resolution(rs_sdm) == (; dx = 1.0, dy = 1.0)
    @test spatial_orientation(rs_sdm) === :south_up
    @test isinf(rs_sdm.resistance[3, 3])  # masked SDM cell -> impassable barrier
    @test isinf(rs_sdm.resistance[1, 2])
    @test rs_sdm.resistance[5, 1] < rs_sdm.resistance[1, 1]  # higher suit -> lower res

    # Explicit orientation=:north_up auto-flips rows so northern high-suitability moves to row 1
    rs_sdm_north = resistance_from_sdm(
        pred; method = :neg_exp, c = 3.0, min_res = 1.0,
        max_res = 50.0, orientation = :north_up
    )
    @test spatial_orientation(rs_sdm_north) === :north_up
    @test rs_sdm_north.resistance == reverse(rs_sdm.resistance; dims = 1)
    @test isinf(rs_sdm_north.resistance[5, 2])  # southern masked cell (1,2) flips to row 5
    @test rs_sdm_north.resistance[1, 1] < rs_sdm_north.resistance[5, 1]
    @test reorient_surface(rs_sdm_north, :south_up) == rs_sdm
    rs_sdm_none = resistance_from_sdm(pred; orientation = nothing)
    @test spatial_orientation(rs_sdm_none) === nothing
    @test_throws ArgumentError resistance_from_sdm(pred; orientation = :invalid)

    # Intensity (unbounded > 1) prediction with automatic normalisation
    pred_int = EcologicalDistributionModels.SpatialPrediction(
        grid,
        [
            mask[r, c] ? 2.0 * r : NaN
                for r in 1:5, c in 1:6
        ],
        nothing, :intensity, :ippp
    )
    rs_int = resistance_from_sdm(pred_int; method = :linear, min_res = 1.0, max_res = 20.0)
    @test spatial_orientation(rs_int) === :south_up
    @test isapprox(rs_int.resistance[5, 1], 1.0; atol = 1.0e-12)
    @test isapprox(rs_int.resistance[1, 1], 20.0; atol = 1.0e-12)

    # ------------------------------------------------------------------
    # 6. Extension 5: Rasters (LandscapeConnectivityRastersExt)
    # ------------------------------------------------------------------
    # South-up ResistanceSurface round-trip with barriers and EPSG CRS
    R_raw = Float64[
        1.0 2.0 3.0 4.0;
        5.0 Inf 7.0 8.0;
        9.0 10.0 11.0 12.0
    ]
    surf_su = ResistanceSurface(
        R_raw; dx = 25.0, dy = 50.0, origin = (100.0, 200.0),
        crs = "EPSG:32613", orientation = :south_up
    )
    ras_su = resistance_surface_to_raster(surf_su)
    @test ras_su isa Rasters.AbstractRaster
    @test size(ras_su) == (4, 3)  # (X, Y)
    @test isinf(ras_su[2, 2])
    surf_su_rt = resistance_surface_from_raster(ras_su; orientation = :south_up)
    @test surf_su_rt == surf_su
    @test spatial_orientation(surf_su_rt) === :south_up
    @test spatial_crs(surf_su_rt) == "EPSG:32613"
    @test isapprox(spatial_extent(surf_su_rt).xmin, 100.0; atol = 1.0e-12)
    @test isapprox(spatial_extent(surf_su_rt).ymin, 200.0; atol = 1.0e-12)

    # North-up ResistanceSurface round-trip preserves physical North at row 1 (highest Y)
    surf_nu = ResistanceSurface(
        R_raw; dx = 25.0, dy = 50.0, origin = (100.0, 200.0),
        crs = "EPSG:32613", orientation = :north_up
    )
    ras_nu = resistance_surface_to_raster(surf_nu)
    # Row 1 of surf_nu is North (highest Y = index 3 in ascending Y)
    @test ras_nu[1, 3] == R_raw[1, 1]
    @test ras_nu[4, 1] == R_raw[3, 4]
    surf_nu_rt = resistance_surface_from_raster(ras_nu; orientation = :north_up)
    @test surf_nu_rt == surf_nu
    @test spatial_orientation(surf_nu_rt) === :north_up
    # Reading ras_nu as :south_up matches reorient_surface(surf_nu, :south_up)
    @test resistance_surface_from_raster(ras_nu; orientation = :south_up) ==
        reorient_surface(surf_nu, :south_up)

    # Descending-Y (GeoTIFF-style) Raster input aligns identically without silent inversion
    xs_r = range(112.5; step = 25.0, length = 4)
    ys_desc = range(325.0; step = -50.0, length = 3)
    ras_desc = Rasters.Raster(
        permutedims(R_raw, (2, 1)), (Rasters.X(xs_r), Rasters.Y(ys_desc));
        crs = Rasters.EPSG(32613)
    )
    @test resistance_surface_from_raster(ras_desc; orientation = :north_up) == surf_nu
    @test resistance_surface_from_raster(ras_desc; orientation = :south_up) ==
        reorient_surface(surf_nu, :south_up)

    # Square (Y, X)-ordered Raster (nx == ny) does not silently transpose!
    M_sq = Float64[1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0]
    ras_yx = Rasters.Raster(
        M_sq, (Rasters.Y(range(5.0; step = 10.0, length = 3)), Rasters.X(range(5.0; step = 10.0, length = 3)))
    )
    surf_sq = resistance_surface_from_raster(ras_yx; orientation = :south_up)
    @test surf_sq.resistance == M_sq

    # Missing / NaN barrier conversion
    M_miss = Union{Missing, Float64}[1.0 missing; 3.0 NaN]
    ras_miss = Rasters.Raster(
        M_miss, (Rasters.X([0.5, 1.5]), Rasters.Y([0.5, 1.5]))
    )
    surf_miss = resistance_surface_from_raster(ras_miss; orientation = :south_up)
    @test isinf(surf_miss.resistance[2, 1])  # (x=1, y=2) -> row=2, col=1
    @test isinf(surf_miss.resistance[2, 2])
    @test_throws ResistanceDomainError resistance_surface_from_raster(
        ras_miss; orientation = :south_up, missing_as_barrier = false
    )
    @test_throws ArgumentError resistance_surface_from_raster(ras_su; orientation = :bad)
end
