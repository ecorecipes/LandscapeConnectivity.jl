@testset "habitat availability (Saura 2007/2010) and river networks (Cote 2009)" begin
    # ------------------------------------------------------------------
    # 1. Saura & Pascual-Hortal (2007) & Saura & Rubio (2010)
    # ------------------------------------------------------------------
    # Single patch covering entire landscape => IIC = 1, PC = 1
    net1 = habitat_network([100.0], [1.0;;]; total_landscape_area = 100.0)
    @test isapprox(integral_index_of_connectivity(net1), 1.0; atol = 1.0e-12)
    @test isapprox(probability_of_connectivity(net1), 1.0; atol = 1.0e-12)
    imp1 = patch_importance_dpc(net1)
    @test isapprox(imp1.dpc[1], 100.0; atol = 1.0e-12)
    @test isapprox(imp1.dpc_intra[1], 100.0; atol = 1.0e-12)
    @test isapprox(imp1.dpc_flux[1], 0.0; atol = 1.0e-12)
    @test isapprox(imp1.dpc_connector[1], 0.0; atol = 1.0e-12)

    # Classic stepping-stone network: two huge patches (A=50, C=50) bridged by tiny patch (B=1)
    P_ss = [
        1.0 0.9 0.01;
        0.9 1.0 0.9;
        0.01 0.9 1.0
    ]
    net_ss = habitat_network(
        [50.0, 1.0, 50.0], P_ss;
        total_landscape_area = 200.0,
        patch_names = [:west_core, :stepping_stone, :east_core]
    )
    Pstar = max_product_probabilities(net_ss)
    @test isapprox(Pstar[1, 3], 0.81; atol = 1.0e-12)  # via stepping stone: 0.9 * 0.9 = 0.81 > 0.01

    imp = patch_importance_dpc(net_ss)
    # Exact 3-way additive decomposition holds to machine precision for every patch
    for k in 1:3
        @test isapprox(
            imp.dpc[k],
            imp.dpc_intra[k] + imp.dpc_flux[k] + imp.dpc_connector[k];
            atol = 1.0e-12
        )
        @test imp.dpc_intra[k] >= 0.0
        @test imp.dpc_flux[k] >= 0.0
        @test imp.dpc_connector[k] >= 0.0
    end
    # Stepping stone has tiny intra & flux, yet strictly highest connector importance!
    @test imp.dpc_intra[2] < 0.1
    @test imp.dpc_connector[2] > 40.0
    @test imp.dpc_connector[2] > imp.dpc_connector[1]
    @test imp.dpc_connector[2] > imp.dpc_connector[3]
    @test isapprox(imp.dpc_connector[1], 0.0; atol = 1.0e-12)
    @test isapprox(imp.dpc_connector[3], 0.0; atol = 1.0e-12)

    # Coordinate constructor & Tables.jl interface
    coords = [0.0 0.0; 1.0 0.0; 2.0 0.0]
    net_c = habitat_network(
        [10.0, 5.0, 10.0], coords; alpha = 0.5,
        total_landscape_area = 50.0
    )
    @test isapprox(net_c.dispersal_probs[1, 2], exp(-0.5); atol = 1.0e-12)
    @test Tables.istable(typeof(imp))
    @test length(collect(Tables.rows(imp))) == 3
    @test occursin("PatchImportance", sprint(show, MIME("text/plain"), imp))

    # ------------------------------------------------------------------
    # 2. Cote et al. (2009) Dendritic River Network DCI_d & DCI_p
    # ------------------------------------------------------------------
    # Iconic Cote (2009) contrast: impassable dam near mouth (10% below, 90% above)
    r_mouth = RiverNetwork(
        [10.0, 90.0], [(2, 1)];
        reach_names = [:estuary, :upper_basin],
        passability_up = [0.0], passability_down = [1.0],
        barrier_names = [:mouth_dam], barrier_costs = [4.0]
    )
    @test isapprox(
        dendritic_connectivity_index(r_mouth; mode = :diadromous), 10.0;
        atol = 1.0e-12
    )
    @test isapprox(
        dendritic_connectivity_index(r_mouth; mode = :potamodromous), 82.0;
        atol = 1.0e-12
    )
    @test isapprox(
        dendritic_connectivity_index(r_mouth; mode = :diadromous, percent = false),
        0.1; atol = 1.0e-12
    )

    # Removing the mouth dam restores 100% connectivity in both modes
    r_open = remove_barriers(r_mouth, [:mouth_dam])
    @test isapprox(
        dendritic_connectivity_index(r_open; mode = :diadromous), 100.0;
        atol = 1.0e-12
    )
    @test isapprox(
        dendritic_connectivity_index(r_open; mode = :potamodromous), 100.0;
        atol = 1.0e-12
    )

    # Downstream-upstream unlocking synergy:
    # Reach 3 (60 km) -> Reach 2 (30 km) -> Reach 1 (10 km, outlet)
    # Two impassable dams: e1 = (2, 1) cost 3, e2 = (3, 2) cost 3
    r_chain = RiverNetwork(
        [10.0, 30.0, 60.0], [(2, 1), (3, 2)];
        passability_up = [0.0, 0.0], passability_down = [1.0, 1.0],
        barrier_names = [:lower_dam, :upper_dam],
        barrier_costs = [3.0, 3.0]
    )
    bp_marg = barrier_removal_priority(r_chain; mode = :diadromous)
    @test isapprox(bp_marg.baseline_dci, 10.0; atol = 1.0e-12)
    @test isapprox(bp_marg.marginal_gain[1], 30.0; atol = 1.0e-12)  # unlocks reach 2
    @test isapprox(bp_marg.marginal_gain[2], 0.0; atol = 1.0e-12)   # blocked behind lower_dam!

    # With budget = 6.0, exact solver removes BOTH dams achieving DCI_d = 100.0
    bp_both = barrier_removal_priority(r_chain; mode = :diadromous, budget = 6.0)
    @test bp_both.selected_barriers == [1, 2]
    @test isapprox(bp_both.achieved_dci, 100.0; atol = 1.0e-12)
    @test isapprox(bp_both.total_cost, 6.0; atol = 1.0e-12)
    @test bp_both.method === :exact

    # Greedy sequential unlocking also recovers both dams step by step
    bp_greedy = barrier_removal_priority(
        r_chain; mode = :diadromous, budget = 6.0,
        method = :greedy
    )
    @test bp_greedy.selected_barriers == [1, 2]
    @test isapprox(bp_greedy.achieved_dci, 100.0; atol = 1.0e-12)

    # Asymmetric upstream-to-downstream weights for ConservationPlanning
    W_riv = river_connectivity_weights(
        r_chain; decay = 0.0, transitive = true,
        use_passability = false
    )
    @test W_riv[2, 1] == 1.0 && W_riv[3, 2] == 1.0 && W_riv[3, 1] == 1.0
    @test W_riv[1, 2] == 0.0 && W_riv[1, 3] == 0.0 && W_riv[2, 3] == 0.0

    # Topological error checks (cycles, multiple sinks)
    @test_throws GraphTopologyError RiverNetwork([5.0, 5.0], [(1, 2), (2, 1)])
    @test_throws GraphTopologyError RiverNetwork([5.0, 5.0, 5.0], [(2, 1)])
    @test Tables.istable(typeof(bp_both))
    @test length(collect(Tables.rows(bp_both))) == 2
    @test occursin("RiverNetwork", sprint(show, MIME("text/plain"), r_chain))
    @test occursin("BarrierPriority", sprint(show, MIME("text/plain"), bp_both))
end
