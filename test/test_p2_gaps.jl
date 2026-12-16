# Tests for Priority 2 gaps in LandscapeConnectivity.jl:
# 1. resistance_to_dispersal_laplacian (continuous-time diffusive dispersal Laplacian)
# 2. loreau_synchrony, spatial_insurance_index, dispersal_rescue_window

@testset "Priority 2: Diffusive Dispersal Laplacian & Loreau Spatial Insurance" begin
    # ------------------------------------------------------------------
    # 1. resistance_to_dispersal_laplacian
    # ------------------------------------------------------------------
    @testset "resistance_to_dispersal_laplacian — matrices, Fiedler & conservation" begin
        # 2-patch symmetric effective resistance R = 4.0 -> conductance g = 0.25
        R2 = [0.0 4.0; 4.0 0.0]
        dl2 = resistance_to_dispersal_laplacian(R2; rate_scale = 2.0)
        @test dl2 isa DispersalLaplacian
        @test size(dl2) == (2, 2)
        @test dl2.L ≈ [-0.5 0.5; 0.5 -0.5] atol = 1.0e-12
        @test dl2.is_mass_conserving
        @test dl2.is_connected
        @test dl2.max_col_sum <= 1.0e-12
        @test dl2.max_row_sum <= 1.0e-12
        # Eigenvalues of [-0.5 0.5; 0.5 -0.5] are [0.0, -1.0] -> Fiedler = 1.0
        @test dl2.fiedler_value ≈ 1.0 atol = 1.0e-12
        @test dl2.spectral_gap ≈ 1.0 atol = 1.0e-12
        @test Matrix(dl2) == dl2.L
        @test dl2 * [2.0, 0.0] ≈ [-1.0, 1.0] atol = 1.0e-12
        @test sum(dl2 * [3.7, 1.2]) ≈ 0.0 atol = 1.0e-12

        # Complete 3-patch unit conductance graph -> Fiedler value = 3.0
        W3 = [0.0 1.0 1.0; 1.0 0.0 1.0; 1.0 1.0 0.0]
        dl3 = resistance_to_dispersal_laplacian(W3; input = :conductance)
        @test dl3.fiedler_value ≈ 3.0 atol = 1.0e-12
        @test dl3.is_mass_conserving
        @test dl3.is_connected
        @test maximum(abs, sum(dl3.L; dims = 1)) <= 1.0e-12

        # Disconnected 2-component resistance matrix (Inf between components)
        R_disc = [
            0.0 1.0 Inf Inf;
            1.0 0.0 Inf Inf;
            Inf Inf 0.0 2.0;
            Inf Inf 2.0 0.0
        ]
        dl_disc = resistance_to_dispersal_laplacian(R_disc)
        @test dl_disc.is_mass_conserving
        @test !dl_disc.is_connected
        @test dl_disc.fiedler_value ≈ 0.0 atol = 1.0e-12

        # Exponential kernel & species_weights
        dl_exp = resistance_to_dispersal_laplacian(
            R2; kernel = :exponential, alpha = 0.25, rate_scale = 1.0,
            species_weights = (focal = 1.0, native = 0.4)
        )
        @test dl_exp.L[1, 2] ≈ exp(-1.0) atol = 1.0e-12
        @test dl_exp.species_laplacians !== nothing
        @test dl_exp.species_laplacians[:native] ≈ 0.4 .* dl_exp.L atol = 1.0e-12

        # Weighted column-conserving vs row-zero-sum modes
        pw = [1.0, 2.0, 4.0]
        dl_col = resistance_to_dispersal_laplacian(
            W3; input = :conductance, mode = :column_conserving, patch_weights = pw
        )
        @test dl_col.is_mass_conserving
        @test maximum(abs, sum(dl_col.L; dims = 1)) <= 1.0e-12
        @test dl_col.max_row_sum > 0.1
        @test sum(dl_col * [5.0, 2.0, 1.0]) ≈ 0.0 atol = 1.0e-12

        dl_row = resistance_to_dispersal_laplacian(
            W3; input = :conductance, mode = :row_zero_sum, patch_weights = pw
        )
        @test maximum(abs, sum(dl_row.L; dims = 2)) <= 1.0e-12
        @test norm(dl_row * ones(3)) <= 1.0e-12

        # Domain error checks
        @test_throws ResistanceDomainError resistance_to_dispersal_laplacian([0.0 0.0; 0.0 0.0])
        @test_throws ResistanceDomainError resistance_to_dispersal_laplacian([0.0 -1.0; -1.0 0.0])
        @test_throws ResistanceDomainError resistance_to_dispersal_laplacian(ones(2, 3))
    end

    @testset "resistance_to_dispersal_laplacian — OpenResistanceNetwork & ResistanceSurface" begin
        # 4-node series corridor: node 1 - 2 - 3 - 4 with conductances [1.0, 0.5, 1.0]
        # Total effective resistance R_eff(1, 4) = 1 + 2 + 1 = 4.0 -> G_eff = 0.25
        W_corr = sparse(
            [1, 2, 2, 3, 3, 4],
            [2, 1, 3, 2, 4, 3],
            [1.0, 1.0, 0.5, 0.5, 1.0, 1.0],
            4, 4
        )
        net = OpenResistanceNetwork(
            :corridor, W_corr;
            node_names = [:PatchA, :mid1, :mid2, :PatchB],
            terminals = Dict(:west => [1], :east => [4])
        )
        dl_kron = resistance_to_dispersal_laplacian(net, [1, 4]; method = :kron)
        dl_pair = resistance_to_dispersal_laplacian(net, [1, 4]; method = :pairwise)
        @test dl_kron.node_names == [:PatchA, :PatchB]
        @test dl_kron.L[1, 2] ≈ 0.25 atol = 1.0e-12
        @test dl_kron.L ≈ dl_pair.L atol = 1.0e-12
        @test dl_kron.fiedler_value ≈ 0.5 atol = 1.0e-12

        # ResistanceSurface overload
        surf = ResistanceSurface(ones(4, 4))
        dl_surf = resistance_to_dispersal_laplacian(surf, [(1, 1), (4, 4)])
        r14 = effective_resistance(surf, (1, 1), (4, 4))
        @test dl_surf.L[1, 2] ≈ 1.0 / r14 atol = 1.0e-10
        @test dl_surf.is_mass_conserving
        @test dl_surf.is_connected
    end

    # ------------------------------------------------------------------
    # 2. Loreau synchrony, spatial insurance & dispersal rescue window
    # ------------------------------------------------------------------
    @testset "loreau_synchrony and spatial_insurance_index" begin
        t = collect(range(0.0, 4.0 * pi; length = 400))

        # Perfect in-phase synchrony: φ = 1, CV buffering ratio = 1
        X_sync = hcat(2.0 .+ 0.5 .* sin.(t), 4.0 .+ 1.0 .* sin.(t))
        @test loreau_synchrony(X_sync) ≈ 1.0 atol = 1.0e-12
        ins_sync = spatial_insurance_index(X_sync)
        @test ins_sync isa SpatialInsuranceResult
        @test ins_sync.synchrony ≈ 1.0 atol = 1.0e-12
        @test ins_sync.cv_buffering_ratio ≈ 1.0 atol = 1.0e-12
        @test ins_sync.mean_local_cv ≈ ins_sync.aggregate_cv atol = 1.0e-12

        # Strictly anti-phase equal-variance patches: φ = 0, σ_T = 0
        X_anti = hcat(2.0 .+ 0.5 .* sin.(t), 2.0 .- 0.5 .* sin.(t))
        @test loreau_synchrony(X_anti) ≈ 0.0 atol = 1.0e-12
        ins_anti = spatial_insurance_index(X_anti)
        @test ins_anti.synchrony ≈ 0.0 atol = 1.0e-12
        @test isinf(ins_anti.cv_buffering_ratio)

        # Partial asynchrony (phase shift π/2 -> φ = 0.5, buffering = √2)
        X_quad = hcat(2.0 .+ 0.5 .* sin.(t), 2.0 .+ 0.5 .* cos.(t))
        ins_quad = spatial_insurance_index(X_quad)
        @test ins_quad.synchrony ≈ 0.5 atol = 0.01
        @test ins_quad.cv_buffering_ratio ≈ 1.0 / sqrt(ins_quad.synchrony) atol = 1.0e-12
        @test ins_quad.cv_buffering_ratio ≈ ins_quad.mean_local_cv / ins_quad.aggregate_cv atol = 1.0e-12

        # dims = 2 orientation equivalence
        @test loreau_synchrony(Matrix(transpose(X_quad)); dims = 2) ≈ ins_quad.synchrony atol = 1.0e-12

        # Weighted patches
        ins_w = spatial_insurance_index(X_quad; weights = [2.0, 1.0])
        @test ins_w.cv_buffering_ratio ≈ 1.0 / sqrt(ins_w.synchrony) atol = 1.0e-12

        # Independent equal-variance patches: φ ≈ 1 / n
        rng = Xoshiro(202610)
        X_ind = 10.0 .+ randn(rng, 4000, 4)
        phi_ind = loreau_synchrony(X_ind)
        @test 0.20 <= phi_ind <= 0.30
        ins_ind = spatial_insurance_index(X_ind)
        @test ins_ind.cv_buffering_ratio ≈ 1.0 / sqrt(phi_ind) atol = 1.0e-12

        # Constant trajectories -> NaN synchrony
        @test isnan(loreau_synchrony(fill(3.0, 20, 2)))
    end

    @testset "dispersal_rescue_window — bounded intermediate-dispersal rescue" begin
        # Two-patch strong-Allee metapopulation under anti-phase periodic stress:
        #   dx_k/dt = x_k * (r - m_k(t) - q*x_k) - a*x_k/(h + x_k) + d*(x_{3-k} - x_k)
        # Isolated (d=0) collapses during peak stress; intermediate d rescues persistence via
        # asynchronous source-sink spatial insurance; excessive d re-synchronises patches and
        # triggers metacommunity Allee collapse!
        function sim_two_patch_allee(d::Float64)
            dt = 0.05
            n_steps = 6000
            burn = 4000
            x1 = 0.9
            x2 = 0.9
            out = Matrix{Float64}(undef, n_steps - burn, 2)
            # At d = 0: peak stress pushes each isolated patch below the Allee threshold.
            # At d -> Inf: uniform mixing exposes both patches to lethal mean stress (m0 = 0.55),
            # triggering synchronised Allee collapse.
            # At intermediate d: the low-stress refuge patch thrives and rescues the stressed
            # patch via asynchronous source-sink spatial insurance.
            for step in 1:n_steps
                t = (step - 1) * dt
                s1 = 0.55 * sin(0.12 * t)
                m1 = 0.55 + s1
                m2 = 0.55 - s1
                f1 = x1 * (0.90 - m1 - 0.50 * x1) - 0.16 * x1 / (0.20 + x1) + d * (x2 - x1)
                f2 = x2 * (0.90 - m2 - 0.50 * x2) - 0.16 * x2 / (0.20 + x2) + d * (x1 - x2)
                x1 = max(0.0, x1 + dt * f1)
                x2 = max(0.0, x2 + dt * f2)
                if step > burn
                    out[step - burn, 1] = x1
                    out[step - burn, 2] = x2
                end
            end
            return out
        end

        d_grid = [0.0, 0.01, 0.05, 0.15, 0.40, 1.0, 2.0]
        win = dispersal_rescue_window(sim_two_patch_allee, d_grid; persistence_threshold = 0.05)
        @test win isa DispersalRescueWindow
        @test length(win.d_grid) == length(d_grid)
        @test win.low_dispersal_collapse
        @test win.high_dispersal_collapse
        @test win.is_bounded_window
        @test any(win.persisted)
        @test isfinite(win.d_min) && win.d_min > 0.0
        @test isfinite(win.d_max) && win.d_max < d_grid[end]
        @test isfinite(win.d_optimal_abundance)
        @test win.peak_abundance > 0.05
        # Verify spatial insurance buffering inside rescue window
        @test isfinite(win.peak_buffering_ratio) && win.peak_buffering_ratio > 1.2

        # Explicit bounded-window NamedTuple test (verifying both low & high collapse detection)
        nt_sim(d) = if d < 0.02 || d > 0.50
            (; mean_abundance = 1.0e-6, synchrony = d > 0.50 ? 0.995 : NaN)
        else
            phi = 0.05 + 0.4 * ((d - 0.02) / 0.48)^2
            (; mean_abundance = 0.20 * sin(pi * (d - 0.02) / 0.48) + 0.05, synchrony = phi)
        end
        win_nt = dispersal_rescue_window(
            nt_sim, [0.0, 0.01, 0.05, 0.15, 0.30, 0.45, 0.80, 1.50];
            persistence_threshold = 0.01
        )
        @test win_nt.low_dispersal_collapse
        @test win_nt.high_dispersal_collapse
        @test win_nt.is_bounded_window
        @test win_nt.d_min == 0.05
        @test win_nt.d_max == 0.45
        @test win_nt.d_min <= win_nt.d_optimal_abundance <= win_nt.d_max
        @test win_nt.peak_buffering_ratio > 3.0

        # All-extinct edge case
        win_ext = dispersal_rescue_window(d -> zeros(10, 2), [0.0, 0.1, 0.5])
        @test !any(win_ext.persisted)
        @test !win_ext.is_bounded_window
        @test isnan(win_ext.d_min)
        @test isnan(win_ext.d_max)
    end
end
