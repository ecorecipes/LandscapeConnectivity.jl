@testset "algebraic and categorical laws" begin
    rng = Xoshiro(20261130)

    # ------------------------------------------------------------------
    # Law 1: Lawvere [0, Inf]-enriched category axioms for least-cost distance
    #   (a) Identity: d(x, x) = 0
    #   (b) Triangle inequality: d(x, z) <= d(x, y) + d(y, z)
    #   (c) Symmetry (for undirected surfaces): d(x, y) = d(y, x)
    #   (d) Effective resistance metric axioms & Rayleigh monotonicity:
    #       R_eff(x, z) <= R_eff(x, y) + R_eff(y, z) and R_eff(x, y) <= d_LC(x, y)
    # ------------------------------------------------------------------
    R_rand = 1.0 .+ 15.0 .* rand(rng, 5, 5)
    R_rand[3, 2] = Inf
    surf = ResistanceSurface(R_rand; dx=2.0, dy=3.0)
    passable = Int[i for i in 1:n_cells(surf) if isfinite(surf.resistance[i])]
    sample_nodes = passable[1:min(10, length(passable))]
    D_lc = pairwise_least_cost_matrix(surf, sample_nodes; directions=8)
    D_re = pairwise_resistance_matrix(surf, sample_nodes; directions=8)

    K = length(sample_nodes)
    for i in 1:K
        @test D_lc[i, i] == 0.0
        @test D_re[i, i] == 0.0
        for j in 1:K
            @test isapprox(D_lc[i, j], D_lc[j, i]; atol=1e-12)
            @test isapprox(D_re[i, j], D_re[j, i]; atol=1e-12)
            # Effective resistance is always <= shortest-path resistance (parallel paths help!)
            @test D_re[i, j] <= D_lc[i, j] + 1e-11
            for k in 1:K
                @test D_lc[i, k] <= D_lc[i, j] + D_lc[j, k] + 1e-11
                @test D_re[i, k] <= D_re[i, j] + D_re[j, k] + 1e-11
            end
        end
    end

    # Rayleigh monotonicity law: increasing conductance (decreasing resistance) cannot
    # increase effective resistance between any pair of nodes!
    R_lower = copy(R_rand)
    R_lower[2, 3] = 0.5 * R_lower[2, 3]
    R_lower[4, 4] = 0.5 * R_lower[4, 4]
    D_re_lower = pairwise_resistance_matrix(ResistanceSurface(R_lower; dx=2.0, dy=3.0),
                                            sample_nodes; directions=8)
    @test all(D_re_lower .<= D_re .+ 1e-11)

    # ------------------------------------------------------------------
    # Law 2: Baez & Fong (2018) Decorated Cospans of Open Resistor Networks
    #   (a) Kron reduction preserves all pairwise boundary effective resistances identically
    #   (b) Gluing associativity: glue(glue(A, B), C) == glue(A, glue(B, C))
    #   (c) Functoriality of Kron reduction with gluing:
    #       Kron(glue(A, B)) has identical effective resistances to glue(Kron(A), Kron(B))!
    # ------------------------------------------------------------------
    sA = ResistanceSurface(1.0 .+ 8.0 .* rand(rng, 3, 3))
    sB = ResistanceSurface(1.0 .+ 8.0 .* rand(rng, 3, 3))
    sC = ResistanceSurface(1.0 .+ 8.0 .* rand(rng, 3, 3))
    netA = open_network_from_surface(sA; name=:A, directions=4, ports=(:west, :east))
    netB = open_network_from_surface(sB; name=:B, directions=4, ports=(:west, :east))
    netC = open_network_from_surface(sC; name=:C, directions=4, ports=(:west, :east))

    # (a) Exact boundary effective resistance preservation under Kron reduction
    kA = schur_complement_network(netA)
    kB = schur_complement_network(netB)
    @test isapprox(pairwise_resistance_matrix(netA.conductance, boundary_nodes(netA)),
                   pairwise_resistance_matrix(kA.conductance, boundary_nodes(kA));
                   atol=1e-11)

    # (b) Strict associativity of gluing across A -- B -- C
    left_g = glue_resistance_networks(glue_resistance_networks(netA, netB, :east => :west),
                                      netC, :east => :west; name=:ABC)
    right_g = glue_resistance_networks(netA,
                                       glue_resistance_networks(netB, netC, :east => :west),
                                       :east => :west; name=:ABC)
    ext_l = vcat(left_g.terminals[:west], left_g.terminals[:east])
    ext_r = vcat(right_g.terminals[:west], right_g.terminals[:east])
    @test isapprox(pairwise_resistance_matrix(left_g.conductance, ext_l),
                   pairwise_resistance_matrix(right_g.conductance, ext_r);
                   atol=1e-11)
    # Full Schur complement of left-associated and right-associated gluings match entrywise!
    @test isapprox(Matrix(schur_complement_network(left_g).conductance),
                   Matrix(schur_complement_network(right_g).conductance);
                   atol=1e-11)

    # (c) Exact functoriality: Kron(glue(A, B)) == Kron(glue(Kron(A), Kron(B)))
    ab_full = glue_resistance_networks(netA, netB, :east => :west; name=:AB_full)
    ab_kron_after = schur_complement_network(ab_full)
    ab_kron_before = schur_complement_network(glue_resistance_networks(kA, kB,
                                                                       :east => :west;
                                                                       name=:AB_kb))
    @test isapprox(Matrix(ab_kron_after.conductance),
                   Matrix(ab_kron_before.conductance);
                   atol=1e-11)
    ext_ab = vcat(ab_full.terminals[:west], ab_full.terminals[:east])
    ext_kb = vcat(ab_kron_before.terminals[:west], ab_kron_before.terminals[:east])
    @test isapprox(pairwise_resistance_matrix(ab_full.conductance, ext_ab),
                   pairwise_resistance_matrix(ab_kron_before.conductance, ext_kb);
                   atol=1e-11)

    # ------------------------------------------------------------------
    # Law 3: Saura & Rubio (2010) exact 3-fraction decomposition & semiring monotonicity
    # ------------------------------------------------------------------
    n_p = 8
    areas = 2.0 .+ 20.0 .* rand(rng, n_p)
    coords = 5.0 .* rand(rng, n_p, 2)
    hnet = habitat_network(areas, coords; alpha=0.45, total_landscape_area=300.0)
    imp = patch_importance_dpc(hnet)
    for k in 1:n_p
        @test isapprox(imp.dpc[k],
                       imp.dpc_intra[k] + imp.dpc_flux[k] + imp.dpc_connector[k];
                       atol=1e-12)
        @test imp.dpc_intra[k] >= -1e-15
        @test imp.dpc_flux[k] >= -1e-15
        @test imp.dpc_connector[k] >= -1e-15
    end
    # Increasing any dispersal probability cannot decrease PC
    P2 = copy(hnet.dispersal_probs)
    P2[1, n_p] = min(1.0, P2[1, n_p] + 0.25)
    P2[n_p, 1] = P2[1, n_p]
    hnet2 = habitat_network(areas, P2; total_landscape_area=300.0)
    @test probability_of_connectivity(hnet2) >= probability_of_connectivity(hnet) - 1e-12

    # ------------------------------------------------------------------
    # Law 4: River DAG passability monotonicity (order-preserving functor on barriers)
    # ------------------------------------------------------------------
    riv_lo = RiverNetwork([5.0, 8.0, 12.0, 7.0, 10.0],
                          [(2, 1), (3, 2), (4, 2), (5, 3)];
                          passability_up=[0.2, 0.3, 0.4, 0.5],
                          passability_down=[0.8, 0.8, 0.9, 0.9])
    riv_hi = RiverNetwork([5.0, 8.0, 12.0, 7.0, 10.0],
                          [(2, 1), (3, 2), (4, 2), (5, 3)];
                          passability_up=[0.5, 0.6, 0.4, 0.8],
                          passability_down=[0.9, 0.9, 0.9, 1.0])
    @test dendritic_connectivity_index(riv_hi; mode=:diadromous) >=
          dendritic_connectivity_index(riv_lo; mode=:diadromous)
    @test dendritic_connectivity_index(riv_hi; mode=:potamodromous) >=
          dendritic_connectivity_index(riv_lo; mode=:potamodromous)
    # Boundedness in [0, 100]
    @test 0.0 <= dendritic_connectivity_index(riv_lo; mode=:diadromous) <= 100.0
    @test 0.0 <= dendritic_connectivity_index(riv_lo; mode=:potamodromous) <= 100.0

    # ------------------------------------------------------------------
    # Law 5: Hanski λ_M monotonicity under patch-inclusion & area-scaling morphisms
    # ------------------------------------------------------------------
    mp_full = MetapopulationLandscape(areas,
                                      [hypot(coords[i, 1] - coords[j, 1],
                                             coords[i, 2] - coords[j, 2])
                                       for i in 1:n_p, j in 1:n_p];
                                      alpha=0.5)
    lam_full = metapopulation_capacity(mp_full).lambda_m
    # Inclusion morphism: any proper subset S ⊂ V has λ_M(S) <= λ_M(V) (Cauchy interlacing / PF)
    sub = [1, 2, 4, 6, 7]
    mp_sub = MetapopulationLandscape(areas[sub], mp_full.distances[sub, sub]; alpha=0.5)
    @test metapopulation_capacity(mp_sub).lambda_m <= lam_full + 1e-12
    # Scaling all areas by c > 0 scales λ_M by c^{zeta_em + zeta_im} = c^2!
    c_scale = 2.5
    mp_scaled = MetapopulationLandscape(c_scale .* areas, mp_full.distances; alpha=0.5)
    @test isapprox(metapopulation_capacity(mp_scaled).lambda_m, c_scale^2 * lam_full;
                   rtol=1e-11)

    # ------------------------------------------------------------------
    # Law 6: ResilienceCore CoarseningBound triangle inequality
    # ------------------------------------------------------------------
    f8 = ResistanceSurface(1.0 .+ 5.0 .* rand(rng, 8, 8); cell_size=1.0)
    f4 = coarsen_resistance(f8, 2; aggregation=:harmonic)
    f2 = coarsen_resistance(f4, 2; aggregation=:harmonic)
    pairs_8 = [((1, 1), (8, 8)), ((1, 8), (8, 1))]
    cb_84 = resistance_coarsening_bound(f8, f4, pairs_8; fine_model=:grid_8,
                                        coarse_model=:grid_4)
    cb_42 = resistance_coarsening_bound(f4, f2, [((1, 1), (4, 4)), ((1, 4), (4, 1))];
                                        fine_model=:grid_4, coarse_model=:grid_2)
    cb_82 = resistance_coarsening_bound(f8, f2, pairs_8; fine_model=:grid_8,
                                        coarse_model=:grid_2)
    cb_chain = ResilienceCore.compose_bounds(cb_84, cb_42)
    @test isapprox(cb_chain.error_bound, cb_84.error_bound + cb_42.error_bound; atol=1e-12)
    @test cb_82.error_bound <= cb_chain.error_bound + 1e-11

    # ------------------------------------------------------------------
    # Law 7: ADR 0009 hygiene — zero Catlab / GATlab / ACSets in Project.toml
    # ------------------------------------------------------------------
    proj_text = read(joinpath(pkgdir(LandscapeConnectivity), "Project.toml"), String)
    for forbidden in ("Catlab", "GATlab", "ACSets")
        @test !occursin(forbidden, proj_text)
    end
end
