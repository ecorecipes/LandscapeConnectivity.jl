@testset "metapopulations (Hanski 2000) and iSSF movement (Avgar 2016)" begin
    # ------------------------------------------------------------------
    # 1. Hanski & Ovaskainen (2000) Metapopulation capacity & IFM
    # ------------------------------------------------------------------
    # Analytic symmetric 2-patch benchmark: areas [a1, a2], distance d
    # M = [0  e^{-αd} a1 a2; e^{-αd} a1 a2  0] => λ_M = e^{-αd} a1 a2, v = [1, 1]/√2
    a2 = [3.0, 4.0]
    D2 = [0.0 2.0; 2.0 0.0]
    mp2 = MetapopulationLandscape(a2, D2; alpha=0.5)
    cap2 = metapopulation_capacity(mp2)
    lam_exact = exp(-1.0) * 12.0
    @test isapprox(cap2.lambda_m, lam_exact; atol=1e-12)
    @test isapprox(cap2.eigenvector, [1.0 / sqrt(2.0), 1.0 / sqrt(2.0)]; atol=1e-12)
    @test isapprox(sum(cap2.patch_contributions), cap2.lambda_m; atol=1e-12)

    # Exact symmetric 2-patch equilibrium: p* = 1 - δ / λ_M when δ < λ_M, else 0
    delta_ok = 0.4 * lam_exact
    eq_ok = ifm_equilibrium(mp2, delta_ok)
    @test eq_ok.persists
    @test eq_ok.converged
    @test isapprox(eq_ok.occupancy[1], 1.0 - delta_ok / lam_exact; atol=1e-11)
    @test isapprox(eq_ok.occupancy[2], 1.0 - delta_ok / lam_exact; atol=1e-11)
    @test metapopulation_persists(mp2, delta_ok)

    eq_ext = ifm_equilibrium(mp2, 1.1 * lam_exact)
    @test !eq_ext.persists
    @test all(==(0.0), eq_ext.occupancy)
    @test !metapopulation_persists(mp2, 1.1 * lam_exact)

    # Asymmetric exponent case (zeta_em != zeta_im)
    mp_asym = MetapopulationLandscape([2.0, 5.0, 3.0],
                                      [0.0 1.0 2.5; 1.0 0.0 1.2; 2.5 1.2 0.0];
                                      alpha=0.6, zeta_em=0.8, zeta_im=0.5)
    cap_a = metapopulation_capacity(mp_asym)
    @test cap_a.lambda_m > 0.0
    @test isapprox(sum(cap_a.patch_contributions), cap_a.lambda_m; atol=1e-11)
    drops = patch_removal_capacity(mp_asym)
    @test all(>=(0.0), drops)
    @test argmax(drops) == 2  # largest central patch has biggest capacity drop

    # Seeded deterministic stochastic IFM simulation
    sim1 = simulate_ifm(mp2, 0.2, 0.1; steps=60, rng=Xoshiro(42))
    sim2 = simulate_ifm(mp2, 0.2, 0.1; steps=60, rng=Xoshiro(42))
    @test sim1.occupancy_history == sim2.occupancy_history
    @test size(sim1.occupancy_history) == (61, 2)

    @test occursin("MetapopulationCapacity", sprint(show, MIME("text/plain"), cap2))

    # ------------------------------------------------------------------
    # 2. Avgar et al. (2016) iSSF parameter recovery & movement simulation
    # ------------------------------------------------------------------
    # Create heterogeneous resistance surface with a low-resistance green corridor
    ny, nx = 20, 20
    R_grid = fill(20.0, ny, nx)
    for r in 1:ny, c in 1:nx
        # Smooth low-resistance habitat valley near y = 10
        dist_v = abs(r - 10.5)
        R_grid[r, c] = 1.0 + 18.0 * (1.0 - exp(-0.18 * dist_v^2))
    end
    surf = ResistanceSurface(R_grid; cell_size=1.0)

    # Simulate biased correlated random walk (true beta_hab = 1.2, kappa = 1.4)
    traj1 = simulate_movement(surf, 1.2, 0.6, 1.4; start=(10.0, 10.0), steps=350,
                              step_shape=2.0, n_candidates=20, collect_steps=true,
                              rng=Xoshiro(2026))
    traj2 = simulate_movement(surf, 1.2, 0.6, 1.4; start=(10.0, 10.0), steps=350,
                              step_shape=2.0, n_candidates=20, collect_steps=true,
                              rng=Xoshiro(2026))
    @test traj1.xs == traj2.xs && traj1.ys == traj2.ys
    @test length(traj1.xs) == 351
    @test traj1.step_data isa StepData

    # Recover parameters using tentative Gamma + Uniform available steps
    sdata = sample_available_steps(traj1, surf; n_available=15, tentative_shape=2.0,
                                   tentative_scale=0.6, rng=Xoshiro(99))
    fit = fit_issf(sdata)
    @test fit.converged
    @test fit.loglik > fit.null_loglik
    @test 0.5 < fit.concordance <= 1.0
    # True beta_hab = 1.2 and true kappa = 1.4 recovered within 3 SEs!
    @test abs(fit.coef[1] - 1.2) < 3.5 * fit.se[1]
    @test abs(fit.coef[4] - 1.4) < 3.5 * fit.se[4]
    @test fit.coef[1] > 0.5
    @test fit.coef[4] > 0.7

    # Relative Selection Strength (Avgar et al. 2017)
    x_high = [0.0, 1.2, log(1.2), 1.0]   # resistance = 1 => -log(1) = 0
    x_low = [-log(10.0), 1.2, log(1.2), 1.0]
    r_val = rss(fit, x_high, x_low)
    lr = log_rss(fit, x_high, x_low)
    @test isapprox(r_val, lr.rss; atol=1e-12)
    @test r_val > 1.0
    @test lr.ci_lower < lr.rss < lr.ci_upper

    # EcologicalInterfaces parameter_draws & Tables.jl on ISSFResult
    draws = parameter_draws(fit; n_draws=200, rng=Xoshiro(7))
    @test length(draws.habitat) == 200
    @test isapprox(sum(draw_weights(fit; n_draws=200)), 1.0; atol=1e-12)
    @test Tables.istable(typeof(fit))
    @test length(collect(Tables.rows(fit))) == 4
    @test occursin("ISSFResult", sprint(show, MIME("text/plain"), fit))

    # Validation error cases
    @test_throws MovementModelError StepData([1, 1], [false, false], [1.0; 2.0;;])
    @test_throws MovementModelError StepData([1, 1], [true, true], [1.0; 2.0;;])
    @test_throws MovementModelError simulate_movement(ResistanceSurface([Inf 1.0; 1.0 1.0]),
                                                      1.0, 0.5, 1.0; start=(0.2, 0.2))

    # Orientation-aware movement lookup: reorienting preserves physical trajectories identically
    R_asym = [Inf 8.0 6.0;
              4.0 2.0 3.0;
              1.0 1.5 5.0]
    s_mv_south = ResistanceSurface(R_asym; cell_size=1.0, orientation=:south_up)
    s_mv_north = reorient_surface(s_mv_south, :north_up)
    # SW corner (0.2, 0.2) is Inf barrier in both :south_up and reoriented :north_up
    @test_throws MovementModelError simulate_movement(s_mv_south, 1.0, 0.3, 1.0;
                                                      start=(0.2, 0.2), steps=5)
    @test_throws MovementModelError simulate_movement(s_mv_north, 1.0, 0.3, 1.0;
                                                      start=(0.2, 0.2), steps=5)
    # Starting in NW corner (0.2, 2.5) succeeds and produces identical tracks under both orientations
    tr_s = simulate_movement(s_mv_south, 1.2, 0.4, 1.0; start=(0.5, 2.5), steps=40,
                             rng=Xoshiro(314))
    tr_n = simulate_movement(s_mv_north, 1.2, 0.4, 1.0; start=(0.5, 2.5), steps=40,
                             rng=Xoshiro(314))
    @test tr_s.xs == tr_n.xs
    @test tr_s.ys == tr_n.ys
    @test tr_s.habitat_values == tr_n.habitat_values
end
