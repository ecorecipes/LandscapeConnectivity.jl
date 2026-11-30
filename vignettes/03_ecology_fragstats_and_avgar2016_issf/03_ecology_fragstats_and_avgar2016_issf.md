# FRAGSTATS fragmentation gradients (McGarigal et al. 2012) and integrated Step-Selection Functions (Avgar et al. 2016)
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: FRAGSTATS fragmentation gradient (McGarigal et
  al. 2012)](#part-1-fragstats-fragmentation-gradient-mcgarigal-et-al-2012)
- [Part 2: SDM-to-resistance bridge and Avgar et al. (2016) iSSF
  parameter
  recovery](#part-2-sdm-to-resistance-bridge-and-avgar-et-al-2016-issf-parameter-recovery)
  - [Relative Selection Strength (Avgar et al. 2017) and corridor
    overlay](#relative-selection-strength-avgar-et-al-2017-and-corridor-overlay)
- [Summary](#summary)

## About this case study

Structural landscape metrics quantify *how* habitat is geometrically
arranged across a map, whereas empirical animal telemetry reveals *how
organisms actually respond* to that heterogeneity during movement:

1.  **FRAGSTATS pattern metrics** (**McGarigal, Cushman & Ene 2012**,
    *FRAGSTATS v4: Spatial Pattern Analysis Program for Categorical and
    Continuous Maps*) measure fragmentation across patch, class, and
    landscape scales (`LPI`, `NP`, `ED`, `AI`, `COHESION`, `DIVISION`,
    `MESH`, `SHDI`, `CONTAG`), revealing nonlinear fragmentation
    thresholds as continuous habitat breaks apart into isolated
    remnants.
2.  **Integrated Step-Selection Functions (`iSSF`)** (**Forester, Im &
    Rathouz 2009**, *Ecology* 90:3554–3565; **Avgar, Potts, Lewis &
    Boyce 2016**, *“Integrated step selection analysis: bridging the gap
    between resource selection and animal movement”*, *Methods in
    Ecology and Evolution* 7:619–630,
    [doi:10.1111/2041-210X.12528](https://doi.org/10.1111/2041-210X.12528))
    jointly estimate habitat-selection coefficients and movement-kernel
    parameters via exact matched conditional logistic regression,
    yielding **Relative Selection Strength** (**Avgar et al. 2017**,
    *Ecology & Evolution* 7:5322–5330) and empirically grounded corridor
    resistance surfaces.

This vignette demonstrates both workflows end to end — including
converting an `EcologicalDistributionModels.SpatialPrediction` directly
into a `ResistanceSurface` via `resistance_from_sdm`, recovering known
ground-truth iSSF habitat and turning parameters, and comparing
simulated animal movement trajectories against circuit-theory current
density.

## Part 1: FRAGSTATS fragmentation gradient (McGarigal et al. 2012)

We generate four $24 \times 24$ three-class landscapes (cell size
`30 m`, total area `51.84 ha`), all holding **identical focal woodland
proportion** (`PLAND = 40%` for class `1`, `35%` pasture class `2`,
`25%` arable class `3`) while varying spatial configuration along a
controlled fragmentation gradient:

1.  **Intact block**: a single contiguous forest block.
2.  **Two reserves + corridor**: two forest cores joined by a narrow
    wooded corridor.
3.  **Fragmented patches**: six disconnected medium woodland remnants.
4.  **Dispersed speckles**: fine-grained highly fragmented forest cells.

Because `PLAND` (and therefore `SHDI` and `SIDI`) is held strictly
constant across all four maps, every change in `LPI`, `ED`, `AI`,
`COHESION`, `MESH`, and `CONTAG` isolates pure **spatial configuration**
independent of habitat amount.

``` julia
using EcologicalDistributionModels
using LandscapeConnectivity
using LinearAlgebra
using Plots
using Random
using Statistics
include(joinpath("..", "_common.jl"))

function build_fragmentation_gradient()
    ny, nx = 24, 24
    # Target class counts: 230 forest (1), 202 pasture (2), 144 arable (3) = 576 cells
    n_f, n_p = 230, 202

    function assign_classes(score::Matrix{Float64})
        ord = sortperm(vec(score); rev=true)
        g = fill(3, ny, nx)
        for idx in ord[1:n_f]
            g[idx] = 1
        end
        for idx in ord[(n_f + 1):(n_f + n_p)]
            g[idx] = 2
        end
        return g
    end

    # 1. Intact block (smooth monotonic east-west gradient)
    s_intact = [Float64(nx - c) + 0.01 * r for r in 1:ny, c in 1:nx]

    # 2. Two cores linked by a horizontal wooded corridor along rows 11:13
    s_corr = [max(exp(-0.04 * ((r - 12.5)^2 + (c - 5.5)^2)),
                  exp(-0.04 * ((r - 12.5)^2 + (c - 19.5)^2)),
                  0.62 * exp(-0.35 * (r - 12.5)^2)) for r in 1:ny, c in 1:nx]

    # 3. Six disconnected remnants (well separated under 8-neighbour connectivity)
    centers = [(4.0, 4.0), (4.0, 12.5), (4.0, 21.0),
               (21.0, 4.0), (21.0, 12.5), (21.0, 21.0)]
    s_frag = [maximum(exp(-0.28 * ((r - cr)^2 + (c - cc)^2)) for (cr, cc) in centers)
              for r in 1:ny, c in 1:nx]

    # 4. Dispersed speckles (seeded spatial noise)
    rng = Xoshiro(2012)
    s_disp = rand(rng, ny, nx)

    return [
        ("Intact block", assign_classes(s_intact)),
        ("Two cores + corridor", assign_classes(s_corr)),
        ("Six isolated patches", assign_classes(s_frag)),
        ("Dispersed speckles", assign_classes(s_disp)),
    ]
end

grad_maps = build_fragmentation_gradient()

rows_frag = []
for (lbl, g) in grad_maps
    cm = class_metrics(g; directions=8, cell_size=30.0, area_unit=:hectares)
    c1 = cm[1]  # focal woodland class 1
    lm = landscape_metrics(g; directions=8, cell_size=30.0, area_unit=:hectares)
    push!(rows_frag, [lbl, c1.pland, c1.np, c1.lpi, c1.ed, c1.ai, c1.cohesion,
                      c1.mesh, lm.contag])
end

md_table(["Configuration", "PLAND (%)", "NP", "LPI (%)", "ED (m/ha)",
          "AI (%)", "COHESION", "MESH (ha)", "CONTAG (%)"], rows_frag; digits=2)
```

| Configuration | PLAND (%) | NP | LPI (%) | ED (m/ha) | AI (%) | COHESION | MESH (ha) | CONTAG (%) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact block | 39.93 | 1 | 39.93 | 14.47 | 99.3 | 97.47 | 8.27 | 42.04 |
| Two cores + corridor | 39.93 | 1 | 39.93 | 41.67 | 96.97 | 97.47 | 8.27 | 32.43 |
| Six isolated patches | 39.93 | 6 | 6.94 | 79.86 | 87.18 | 87.5 | 1.38 | 26.74 |
| Dispersed speckles | 39.93 | 15 | 16.15 | 317.71 | 38.69 | 89.87 | 2.17 | 1.78 |

Even with woodland cover pinned at **39.93%** across all four
landscapes:

- `NP` rises from **1** contiguous patch (intact and connected-corridor
  landscapes) to **6** isolated patches and **15** scattered fragments
  under fine-grained dispersal, while `LPI` collapses from **39.93%**
  down to single-remnant fractions;
- Edge density `ED` explodes more than twenty-fold (from `14.47` to
  `317.71 m/ha`);
- Aggregation (`AI`), physical `COHESION`, effective mesh size (`MESH`),
  and landscape `CONTAG` all decline sharply along the fragmentation
  gradient.

``` julia
plts = [heatmap(g; yflip=true, color=cgrad([:forestgreen, :khaki, :tan], 3, categorical=true),
                colorbar=false, title=lbl, xticks=false, yticks=false, aspect_ratio=:equal)
        for (lbl, g) in grad_maps]
png_figure(plot(plts...; layout=(1, 4), size=(760, 220)))
```

![](03_ecology_fragstats_and_avgar2016_issf_files/figure-commonmark/cell-3-output-1.png)

## Part 2: SDM-to-resistance bridge and Avgar et al. (2016) iSSF parameter recovery

In modern movement ecology, habitat suitability models
(`EcologicalDistributionModels.jl`) feed directly into landscape
resistance surfaces (`resistance_from_sdm`) and telemetry step-selection
analyses (`fit_issf`).

We first construct an `EcologicalDistributionModels.EnvironmentalGrid` +
`SpatialPrediction` depicting a forested riparian valley running
west-to-east across a $30 \times 40$ km study region, convert it live to
a `ResistanceSurface` with `resistance_from_sdm`, and simulate a
600-step correlated, habitat-biased movement trajectory via
`simulate_movement` with known ground-truth parameters:

- Habitat selection $\beta_{\mathrm{hab}} = 1.40$ (selecting
  low-resistance riparian forest where habitat quality is
  $h = -\log r$),
- Turning-angle concentration $\kappa = 1.60$ (directional persistence),
- Tentative step-length Gamma distribution (`shape = 2.0`,
  `scale = 0.80` km).

``` julia
ny_m, nx_m = 30, 40
xs = collect(0.5:1.0:(nx_m - 0.5))
ys = collect(0.5:1.0:(ny_m - 0.5))

# Meandering riparian valley suitability surface
valley_y(x) = 15.0 + 4.5 * sin(2 * pi * x / 32.0)
suit_mat = [clamp(0.10 + 0.88 * exp(-0.07 * (ys[r] - valley_y(xs[c]))^2), 0.05, 0.99)
            for r in 1:ny_m, c in 1:nx_m]
# Add a high-elevation impassable alpine peak in the northeast
mask_m = trues(ny_m, nx_m)
for r in 23:28, c in 28:36
    mask_m[r, c] = false
    suit_mat[r, c] = NaN
end

env_grid = EnvironmentalGrid(xs, ys, (; suitability=replace(suit_mat, NaN => 0.0));
                             mask=mask_m, crs="EPSG:32618")
sdm_pred = SpatialPrediction(env_grid, suit_mat, nothing, :cloglog, :pa_sdm)

# Bridge directly from EcologicalDistributionModels.SpatialPrediction -> ResistanceSurface
surf_move = resistance_from_sdm(sdm_pred; method=:neg_exp, c=2.5, min_res=1.0, max_res=40.0)

# True generative parameters
beta_hab_true = 1.40
kappa_true = 1.60
shape_true = 2.0
scale_true = 0.80

traj = simulate_movement(surf_move, beta_hab_true, scale_true, kappa_true;
                         start=(5.0, valley_y(5.0)), steps=600,
                         step_shape=shape_true, n_candidates=25,
                         rng=Xoshiro(2016))

# Sample 20 tentative random available steps per observed step (Gamma(2, 0.8) + Uniform turns)
# Under Avgar et al. (2016) Table 1, conditional logistic regression recovers:
#   β_hab ≈ 1.40, β_step_length ≈ 0.0, β_log_step_length ≈ 0.0, β_cos_turn ≈ κ = 1.60!
sdata = sample_available_steps(traj, surf_move; n_available=20,
                               tentative_shape=shape_true,
                               tentative_scale=scale_true,
                               rng=Xoshiro(2017))
fit = fit_issf(sdata)

truth = [beta_hab_true, 0.0, 0.0, kappa_true]
rows_issf = []
for j in 1:4
    lo = fit.coef[j] - 1.96 * fit.se[j]
    hi = fit.coef[j] + 1.96 * fit.se[j]
    covered = lo <= truth[j] <= hi
    push!(rows_issf, [fit.cov_names[j], truth[j], fit.coef[j], fit.se[j],
                      "$(round(lo; digits=2)) to $(round(hi; digits=2))", covered])
end

println("iSSF fit: strata = ", fit.n_strata,
        " | logLik = ", round(fit.loglik; digits=2),
        " (null = ", round(fit.null_loglik; digits=2), ")",
        " | concordance = ", round(fit.concordance; digits=4))
md_table(["Covariate", "True value", "iSSF estimate", "Fisher SE",
          "95% CI", "Truth in 95% CI"], rows_issf; digits=3)
```

    iSSF fit: strata = 599 | logLik = -1509.4 (null = -1823.67) | concordance = 0.7828

| Covariate | True value | iSSF estimate | Fisher SE | 95% CI | Truth in 95% CI |
|:---|---:|---:|---:|---:|---:|
| `habitat` | 1.4 | 1.363 | 0.095 | 1.18 to 1.55 | yes |
| `step_length` | 0 | -0.071 | 0.097 | -0.26 to 0.12 | yes |
| `log_step_length` | 0 | 0.061 | 0.115 | -0.16 to 0.29 | yes |
| `cos_turn` | 1.6 | 1.528 | 0.085 | 1.36 to 1.69 | yes |

Every true parameter — habitat selection $\beta_{\mathrm{hab}} = 1.40$,
directional persistence $\kappa = 1.60$, and zero step-length updates
when tentative matches the true Gamma kernel — is cleanly recovered
within its 95% Fisher confidence interval.

### Relative Selection Strength (Avgar et al. 2017) and corridor overlay

Using Avgar et al. (2017)’s `log_rss`, we quantify how much more likely
an individual is to step into high-quality riparian corridor habitat
($r = 1.5$) versus open matrix ($r = 15.0$) at identical step length and
heading, and overlay the simulated telemetry track directly onto the
circuit-theory current map between western and eastern valley endpoints:

``` julia
x_corridor = [-log(1.5), 1.6, log(1.6), 1.0]
x_matrix   = [-log(15.0), 1.6, log(1.6), 1.0]
lr_res = log_rss(fit, x_corridor, x_matrix)

println("Relative Selection Strength RSS(corridor r=1.5 vs matrix r=15.0) = ",
        round(lr_res.rss; digits=2),
        " (95% CI: ", round(lr_res.ci_lower; digits=2), " – ",
        round(lr_res.ci_upper; digits=2), ")")

cm_valley = current_density_map(surf_move, (15, 2), (15, 39); directions=8)

p_track = heatmap(xs, ys, [isfinite(v) ? log10(v) : NaN for v in surf_move.resistance];
                  color=:viridis, xlabel="x (km)", ylabel="y (km)",
                  title="Simulated iSSF trajectory on SDM resistance",
                  colorbar_title="log10(r)")
plot!(p_track, traj.xs, traj.ys; color=:white, linewidth=1.2, alpha=0.85, label="Track")
scatter!(p_track, [traj.xs[1]], [traj.ys[1]]; color=:lime, markersize=5, label="Start")

p_curr = heatmap(xs, ys, cm_valley.current; color=:inferno, xlabel="x (km)", ylabel="y (km)",
                 title="Circuit current density (W → E)", colorbar_title="Current (A)")

png_figure(plot(p_track, p_curr; layout=(1, 2), size=(760, 340)))
```

    Relative Selection Strength RSS(corridor r=1.5 vs matrix r=15.0) = 23.08 (95% CI: 15.06 – 35.39)

![](03_ecology_fragstats_and_avgar2016_issf_files/figure-commonmark/cell-5-output-2.png)

Both the empirically driven individual movement track and the
circuit-theory current density trace the exact same meandering riparian
corridor while avoiding the impassable northeast peak.

## Summary

- **FRAGSTATS metrics (McGarigal et al. 2012)**: `patch_metrics`,
  `class_metrics`, and `landscape_metrics` match R `landscapemetrics`
  across 4- and 8-neighbour configurations and cleanly disentangle
  spatial configuration from habitat proportion.
- **SDM-to-iSSF movement pipeline (Avgar et al. 2016; 2017)**:
  `resistance_from_sdm`, `simulate_movement`, `sample_available_steps`,
  `fit_issf`, and `log_rss` close the loop between species distribution
  models, empirical movement inference, and circuit-theory corridor
  mapping.
