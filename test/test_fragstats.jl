@testset "FRAGSTATS patch, class, and landscape pattern metrics" begin
    # ------------------------------------------------------------------
    # 1. Exact analytical checks on simple rasters
    # ------------------------------------------------------------------
    # 4x4 homogeneous single-class grid (16 cells of class 1)
    hom = ones(Int, 4, 4)
    pm_h = patch_metrics(hom; directions = 8, cell_size = 10.0)
    @test length(pm_h) == 1
    @test pm_h[1].n_cells == 16
    @test isapprox(pm_h[1].area, 1600.0; atol = 1.0e-12)
    @test isapprox(pm_h[1].perimeter, 160.0; atol = 1.0e-12)
    @test isapprox(pm_h[1].shape, 1.0; atol = 1.0e-12)
    @test isapprox(pm_h[1].frac, 1.0; atol = 1.0e-12)

    cm_h = class_metrics(hom; directions = 8, cell_size = 10.0)
    @test length(cm_h) == 1
    @test isapprox(cm_h[1].pland, 100.0; atol = 1.0e-12)
    @test cm_h[1].np == 1
    @test isapprox(cm_h[1].lpi, 100.0; atol = 1.0e-12)
    @test isapprox(cm_h[1].te, 0.0; atol = 1.0e-12)
    @test isapprox(cm_h[1].ai, 100.0; atol = 1.0e-12)
    @test isapprox(cm_h[1].cohesion, 100.0; atol = 1.0e-12)
    @test isapprox(cm_h[1].division, 0.0; atol = 1.0e-12)
    @test isapprox(cm_h[1].mesh, 1600.0; atol = 1.0e-12)

    lm_h = landscape_metrics(hom; directions = 8, cell_size = 10.0)
    @test lm_h.pr == 1
    @test isapprox(lm_h.shdi, 0.0; atol = 1.0e-12)
    @test isapprox(lm_h.sidi, 0.0; atol = 1.0e-12)
    @test isapprox(lm_h.shei, 0.0; atol = 1.0e-12)
    @test isnan(lm_h.contag)

    # ------------------------------------------------------------------
    # 2. Rook (4-neighbour) vs Queen (8-neighbour) diagonal checker contrast
    # ------------------------------------------------------------------
    chk = [
        1 2 1 2;
        2 1 2 1;
        1 2 1 2;
        2 1 2 1
    ]
    cm_c4 = class_metrics(chk; directions = 4, cell_size = 1.0)
    cm_c8 = class_metrics(chk; directions = 8, cell_size = 1.0)
    # Under 4-neighbour, every cell is an isolated patch (NP = 8 per class)
    @test cm_c4[1].np == 8 && cm_c4[2].np == 8
    @test isapprox(cm_c4[1].ai, 0.0; atol = 1.0e-12)
    # Under 8-neighbour, diagonals connect each class into 1 single patch (NP = 1)
    @test cm_c8[1].np == 1 && cm_c8[2].np == 1
    @test isapprox(cm_c8[1].lpi, 50.0; atol = 1.0e-12)

    lm_c = landscape_metrics(chk; directions = 4, cell_size = 1.0)
    @test lm_c.pr == 2
    @test isapprox(lm_c.shdi, log(2.0); atol = 1.0e-12)
    @test isapprox(lm_c.sidi, 0.5; atol = 1.0e-12)
    @test isapprox(lm_c.shei, 1.0; atol = 1.0e-12)
    # Total internal edges on 4x4 checkerboard: 4*3 horizontal + 4*3 vertical = 24
    @test isapprox(lm_c.te, 24.0; atol = 1.0e-12)
    # Checkerboard has zero like-adjacencies (p_12 = p_21 = 0.5) => CONTAG = 50.0%
    @test isapprox(lm_c.contag, 50.0; atol = 1.0e-12)
    # Test alternate :raster shape_method and :marginal contag_method explicitly
    pm_ras = patch_metrics([1 1 2; 1 2 2]; directions = 4, shape_method = :raster)
    @test all(r -> r.shape >= 1.0, pm_ras)
    lm_marg = landscape_metrics(chk; directions = 4, contag_method = :marginal)
    @test isapprox(lm_marg.contag, 50.0; atol = 1.0e-12)

    # ------------------------------------------------------------------
    # 3. Nodata handling & hectare unit scaling
    # ------------------------------------------------------------------
    g_na = [1 1 0; 1 2 2; 0 2 2]
    cm_na = class_metrics(
        g_na; directions = 4, cell_size = 100.0, area_unit = :hectares,
        nodata = 0
    )
    @test length(cm_na) == 2
    @test isapprox(cm_na[1].ca, 3.0; atol = 1.0e-12)  # 3 cells * 1 ha
    @test isapprox(cm_na[2].ca, 4.0; atol = 1.0e-12)  # 4 cells * 1 ha
    @test isapprox(cm_na[1].pland + cm_na[2].pland, 100.0; atol = 1.0e-12)

    @test occursin("LandscapeMetricsResult", sprint(show, MIME("text/plain"), lm_c))
end
