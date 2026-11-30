@testset "resistance surfaces, least-cost, circuit theory, and open networks" begin
    # ------------------------------------------------------------------
    # 1. ResistanceSurface domain invariants & EcologicalInterfaces traits
    # ------------------------------------------------------------------
    raw = [1.0 5.0 2.0; 2.0 Inf 3.0; 4.0 1.0 1.5]
    surf = ResistanceSurface(raw; dx=10.0, dy=20.0, origin=(100.0, 200.0), crs="EPSG:32618")
    raw[1, 1] = 999.0  # immutability check
    @test surf.resistance[1, 1] == 1.0
    @test size(surf) == (3, 3)
    @test n_cells(surf) == 9
    @test spatial_crs(surf) == "EPSG:32618"
    @test spatial_resolution(surf) == (; dx=10.0, dy=20.0)
    @test spatial_extent(surf) == (; xmin=100.0, xmax=130.0, ymin=200.0, ymax=260.0)
    @test cell_index(surf, 2, 3) == 8
    @test cell_coords(surf, 8) == (2, 3)
    @test surf == ResistanceSurface(copy(surf.resistance); dx=10.0, dy=20.0,
                                    origin=(100.0, 200.0), crs="EPSG:32618")
    @test Tables.istable(typeof(surf))
    @test length(collect(Tables.rows(surf))) == 9

    @test_throws ResistanceDomainError ResistanceSurface([0.0 1.0; 1.0 1.0])
    @test_throws ResistanceDomainError ResistanceSurface([-1.0 1.0; 1.0 1.0])
    @test_throws ResistanceDomainError ResistanceSurface([NaN 1.0; 1.0 1.0])
    @test_throws ResistanceDomainError ResistanceSurface([1.0 1.0]; dx=0.0)
    @test_throws ResistanceDomainError cell_index(surf, 4, 1)
    @test_throws ResistanceDomainError cell_coords(surf, 10)

    # ------------------------------------------------------------------
    # 2. Keeley et al. (2016) suitability_to_resistance transforms
    # ------------------------------------------------------------------
    S = [0.0 0.25 0.5; 0.75 1.0 NaN]
    for meth in (:neg_exp, :linear, :power, :inverse)
        rs = suitability_to_resistance(S; method=meth, c=4.0, min_res=1.0, max_res=100.0)
        @test isapprox(rs.resistance[1, 1], 100.0; atol=1e-12)
        @test isapprox(rs.resistance[2, 2], 1.0; atol=1e-12)
        @test isinf(rs.resistance[2, 3])
        # Strict monotonicity in suitability: 0.0 > 0.25 > 0.5 > 0.75 > 1.0
        @test rs.resistance[1, 1] > rs.resistance[1, 2] > rs.resistance[1, 3] >
              rs.resistance[2, 1] > rs.resistance[2, 2]
    end
    # :neg_exp with c > 0 yields lower resistance at h = 0.5 than :linear (concave drop)
    r_ne = suitability_to_resistance([0.5;;]; method=:neg_exp, c=4.0, min_res=1.0,
                                     max_res=100.0)
    r_lin = suitability_to_resistance([0.5;;]; method=:linear, min_res=1.0, max_res=100.0)
    @test r_ne.resistance[1, 1] < r_lin.resistance[1, 1]
    @test_throws ResistanceDomainError suitability_to_resistance([1.2;;])
    @test_throws ResistanceDomainError suitability_to_resistance([NaN;;];
                                                                 nan_as_barrier=false)

    # ------------------------------------------------------------------
    # 3. Conductance graph, least-cost distance, path & corridor
    # ------------------------------------------------------------------
    u3 = ResistanceSurface(ones(3, 3); cell_size=1.0)
    # Uniform resistance = 1:
    # 4-neighbour Manhattan (1,1) -> (3,3) has exact cost 4.0
    @test isapprox(least_cost_distance(u3, (1, 1), (3, 3); directions=4), 4.0; atol=1e-12)
    # 8-neighbour diagonal (1,1) -> (3,3) has exact cost 2 * sqrt(2)
    @test isapprox(least_cost_distance(u3, (1, 1), (3, 3); directions=8), 2.0 * sqrt(2.0);
                   atol=1e-12)

    lcp = least_cost_path(u3, (1, 1), (3, 3); directions=8)
    @test isapprox(lcp.cost, 2.0 * sqrt(2.0); atol=1e-12)
    @test lcp.coords == [(1, 1), (2, 2), (3, 3)]

    lcc = least_cost_corridor(u3, (1, 1), (3, 3); directions=8)
    @test isapprox(lcc.min_cost, 2.0 * sqrt(2.0); atol=1e-12)
    @test isapprox(lcc.corridor[1, 1], 0.0; atol=1e-12)
    @test isapprox(lcc.corridor[2, 2], 0.0; atol=1e-12)
    @test isapprox(lcc.corridor[3, 3], 0.0; atol=1e-12)
    @test all(>=(0.0), lcc.corridor)

    # Impassable wall disconnecting left and right halves
    wall = [1.0 Inf 1.0; 1.0 Inf 1.0; 1.0 Inf 1.0]
    swall = ResistanceSurface(wall)
    @test isinf(least_cost_distance(swall, (1, 1), (1, 3)))
    @test isinf(effective_resistance(swall, (1, 1), (1, 3)))
    @test isinf(commute_distance(swall, (1, 1), (1, 3)))
    @test isempty(least_cost_path(swall, (1, 1), (1, 3)).cells)

    # ------------------------------------------------------------------
    # 4. Exact analytical circuit-theory benchmarks (series / parallel / pinch-point)
    # ------------------------------------------------------------------
    # Series resistor chain 1 --(g=1/2)-- 2 --(g=1/3)-- 3 => R_eff(1, 3) = 2 + 3 = 5.0
    W_ser = sparse([1, 2, 2, 3], [2, 1, 3, 2], [0.5, 0.5, 1.0 / 3.0, 1.0 / 3.0], 3, 3)
    @test isapprox(effective_resistance(W_ser, 1, 3), 5.0; atol=1e-12)
    @test isapprox(effective_resistance(W_ser, 1, 1), 0.0; atol=1e-12)
    # Commute time on series chain: vol(G) = 2*(0.5 + 1/3) = 5/3 => C(1,3) = 25/3
    @test isapprox(commute_distance(W_ser, 1, 3), 25.0 / 3.0; atol=1e-12)

    # Parallel diamond: 1 -> {2, 3} -> 4, each edge R = 2 (g = 0.5)
    # Two parallel paths of resistance 4 each => R_eff(1, 4) = 2.0 (half of least-cost 4.0!)
    W_dia = sparse([1, 2, 1, 3, 2, 4, 3, 4],
                   [2, 1, 3, 1, 4, 2, 4, 3],
                   fill(0.5, 8), 4, 4)
    @test isapprox(least_cost_distance(W_dia, 1, 4), 4.0; atol=1e-12)
    @test isapprox(effective_resistance(W_dia, 1, 4), 2.0; atol=1e-12)
    Rmat = pairwise_resistance_matrix(W_dia, [1, 2, 3, 4])
    @test isapprox(Rmat[1, 4], 2.0; atol=1e-12)
    @test isapprox(Rmat[2, 3], 2.0; atol=1e-12)
    @test isapprox(Rmat[1, 2], 1.5; atol=1e-12)

    # Pinch-point current density map: single narrow gap must concentrate ~1 A
    pinch = fill(1000.0, 5, 5)
    pinch[:, 1] .= 1.0
    pinch[:, 2] .= 1.0
    pinch[:, 4] .= 1.0
    pinch[:, 5] .= 1.0
    pinch[3, 3] = 1.0  # narrow pinch-point gap
    spinch = ResistanceSurface(pinch)
    cmap = current_density_map(spinch, (3, 1), (3, 5); directions=4)
    @test isapprox(cmap.effective_resistance,
                   effective_resistance(spinch, (3, 1), (3, 5); directions=4); atol=1e-12)
    @test cmap.current[3, 3] > 0.95
    @test cmap.current[3, 3] > 20.0 * cmap.current[1, 3]
    @test isapprox(cmap.voltage[3, 5], 0.0; atol=1e-12)
    @test isapprox(cmap.voltage[3, 1], cmap.effective_resistance; atol=1e-12)

    omni = omnidirectional_current_map(spinch; directions=4,
                                       boundary_pairs=:cardinal_diagonal)
    @test size(omni.current) == (5, 5)
    @test haskey(omni.directional_maps, :north_south)
    @test haskey(omni.directional_maps, :west_east)
    @test omni.directional_maps[:west_east][3, 3] > omni.directional_maps[:west_east][1, 3]

    # ------------------------------------------------------------------
    # 5. Coarsening & OpenResistanceNetwork Kron reduction / gluing
    # ------------------------------------------------------------------
    s4 = ResistanceSurface(reshape(Float64.(1:16), 4, 4); dx=5.0, dy=5.0)
    s2 = coarsen_resistance(s4, 2; aggregation=:harmonic)
    @test size(s2) == (2, 2)
    @test spatial_resolution(s2) == (; dx=10.0, dy=10.0)
    @test_throws ResistanceDomainError coarsen_resistance(s4, 3)

    net = open_network_from_surface(spinch; name=:pinch, directions=4, ports=(:west, :east))
    red = schur_complement_network(net)
    @test length(red.node_names) == 10  # 5 west + 5 east boundary terminals
    bn = boundary_nodes(net)
    R_orig = pairwise_resistance_matrix(net.conductance, bn)
    R_red = pairwise_resistance_matrix(red.conductance, collect(1:10))
    @test isapprox(R_orig, R_red; atol=1e-11)

    # Pretty show checks (no errors, <= 80 chars descriptive output)
    @test occursin("ResistanceSurface", sprint(show, MIME("text/plain"), surf))
    @test occursin("CurrentMap", sprint(show, MIME("text/plain"), cmap))
    @test occursin("OpenResistanceNetwork", sprint(show, MIME("text/plain"), net))
end
