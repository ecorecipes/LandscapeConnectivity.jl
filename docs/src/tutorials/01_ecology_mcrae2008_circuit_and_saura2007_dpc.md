# Circuit-theory pinch-points (McRae et al. 2008) and stepping-stone habitat availability (Saura & Pascual-Hortal 2007; Saura & Rubio 2010)
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Nonlinear suitability-to-resistance transforms (Keeley et
  al. 2016)](#part-1-nonlinear-suitability-to-resistance-transforms-keeley-et-al-2016)
- [Part 2: Circuit-theory pinch-points vs. least-cost corridors (McRae
  et
  al. 2008)](#part-2-circuit-theory-pinch-points-vs-least-cost-corridors-mcrae-et-al-2008)
  - [Exact Kron reduction and `ResilienceCore` coarsening
    certificates](#exact-kron-reduction-and-resiliencecore-coarsening-certificates)
- [Part 3: Habitat availability and stepping-stone decomposition (Saura
  & Pascual-Hortal 2007; Saura & Rubio
  2010)](#part-3-habitat-availability-and-stepping-stone-decomposition-saura--pascual-hortal-2007-saura--rubio-2010)
- [Summary](#summary)

## About this case study

Two complementary frameworks dominate functional landscape connectivity
analysis:

1.  **Circuit theory** (**McRae, Dickson, Keitt & Shah 2008**, *“Using
    circuit theory to model connectivity in ecology, evolution, and
    conservation”*, *Ecology* 89:2712–2724,
    [doi:10.1890/07-1861.1](https://doi.org/10.1890/07-1861.1)), which
    models dispersing individuals as random walkers on a resistor
    network so that multiple parallel corridors reduce effective
    resistance $R_{\mathrm{eff}}$ and narrow bottlenecks stand out as
    high-current **pinch-points**.
2.  **Habitat availability indices** (**Saura & Pascual-Hortal 2007**,
    *Landscape and Urban Planning* 83:91–103; **Saura & Rubio 2010**,
    *Ecography* 33:523–537), which integrate intrapatch habitat area
    with interpatch dispersal into the Probability of Connectivity
    ($\mathrm{PC}$) and decompose each patch’s removal importance
    identically into three nonnegative ecological roles:

$$\mathrm{dPC}_k = \mathrm{dPC}_{\mathrm{intra}, k} + \mathrm{dPC}_{\mathrm{flux}, k} + \mathrm{dPC}_{\mathrm{connector}, k}.$$

This case study reproduces both landmark analyses live in
`LandscapeConnectivity.jl`, including Keeley et al. (2016) nonlinear
suitability-to-resistance transformations, least-cost corridors versus
circuit current pinch-points, exact Schur-complement (Kron) reduction and
`ResilienceCore` coarsening certificates, and a stepping-stone network
in which a tiny corridor patch (under 2% of total habitat area) holds
the highest connector importance in the entire landscape.

## Part 1: Nonlinear suitability-to-resistance transforms (Keeley et al. 2016)

Before solving least-cost or circuit equations, habitat suitability
$h \in [0, 1]$ must be mapped onto movement resistance
$r \in [r_{\min}, r_{\max}]$. **Keeley, Beier & Gagnon (2016)**
(*Landscape Ecology* 31:2151–2162) showed that dispersing wildlife
frequently move readily through moderate-suitability matrix while
avoiding only the poorest habitats, so concave negative-exponential
transforms outperform linear rescaling:

$$R_{\mathrm{neg\_exp}}(h) = r_{\max} - (r_{\max} - r_{\min}) \frac{1 - e^{-c h}}{1 - e^{-c}}.$$

``` julia
using LandscapeConnectivity
using LinearAlgebra
using Plots
using Random
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))

h_grid = collect(0.0:0.02:1.0)
H_mat = reshape(h_grid, :, 1)

curves = [
    ("Linear", :linear, 1.0),
    ("Neg. exp (c = 2)", :neg_exp, 2.0),
    ("Neg. exp (c = 6)", :neg_exp, 6.0),
    ("Power (c = 3)", :power, 3.0),
    ("Inverse (linear conductance)", :inverse, 1.0),
]

plt_keeley = plot(; xlabel="Habitat suitability h", ylabel="Movement resistance r(h)",
                  title="Keeley et al. (2016) suitability-to-resistance curves",
                  ylims=(0, 105))
for (lbl, meth, cval) in curves
    rs = suitability_to_resistance(H_mat; method=meth, c=cval, min_res=1.0, max_res=100.0)
    plot!(plt_keeley, h_grid, vec(rs.resistance); label=lbl)
end
png_figure(plt_keeley)
```

![](01_ecology_mcrae2008_circuit_and_saura2007_dpc_files/figure-commonmark/cell-2-output-1.png)

At moderate suitability ($h = 0.5$), linear rescaling assigns resistance
$50.5$, whereas the negative-exponential transform with $c = 6$ assigns
resistance only $5.7$ — a nine-fold reduction in perceived dispersal
cost across secondary habitat.

## Part 2: Circuit-theory pinch-points vs. least-cost corridors (McRae et al. 2008)

We construct a $25 \times 31$ heterogeneous landscape linking a western
core reserve to an eastern core reserve across a high-resistance
agricultural/urban matrix ($r = 60$), comparing three corridor
configurations:

1.  **Single pinched corridor**: one northern low-resistance corridor
    ($r = 1.5$) with a single-cell bottleneck pinch-point surrounded by
    impassable highway barriers (`Inf`).
2.  **Dual parallel corridors**: adding a second wider southern corridor
    ($r = 2.0$, slightly longer so the northern route remains the unique
    least-cost path).
3.  **Unpinched widened corridor**: widening the northern bottleneck
    from 1 cell to 3 cells.

A fundamental insight of McRae et al. (2008) is that adding the parallel
southern corridor leaves the **least-cost distance strictly unchanged**
(because shortest paths ignore redundant routes), yet **substantially
lowers effective resistance $R_{\mathrm{eff}}$** and relieves current
concentration at the northern pinch-point.

``` julia
function build_mcrae_landscape(; add_south_corridor::Bool=false,
                               widen_north_pinch::Bool=false)
    ny, nx = 25, 31
    R = fill(60.0, ny, nx)

    # Western and eastern core habitat blocks
    R[5:21, 1:5] .= 1.0
    R[5:21, 27:31] .= 1.0

    # Northern corridor (rows 7:9) with an impassable barrier wall at cols 15:17
    R[7:9, 5:27] .= 1.5
    R[1:12, 15:17] .= Inf
    if widen_north_pinch
        R[7:9, 15:17] .= 1.5
    else
        # Single-cell narrow pinch-point at row 8!
        R[8, 15:17] .= 1.5
    end

    # Optional parallel southern corridor (slightly longer path, rows 18:20)
    if add_south_corridor
        R[18:20, 5:27] .= 2.2
        R[15:21, 5:7] .= 2.2
        R[15:21, 25:27] .= 2.2
    end

    return ResistanceSurface(R; cell_size=1.0)
end

src_cell = (13, 3)
tgt_cell = (13, 29)

s_single = build_mcrae_landscape(; add_south_corridor=false, widen_north_pinch=false)
s_dual   = build_mcrae_landscape(; add_south_corridor=true,  widen_north_pinch=false)
s_wide   = build_mcrae_landscape(; add_south_corridor=false, widen_north_pinch=true)

scenarios = [
    ("Single pinched corridor", s_single),
    ("Dual parallel corridors", s_dual),
    ("Widened northern bottleneck", s_wide),
]

rows_mcrae = []
maps = Dict{String,Any}()
for (label, surf) in scenarios
    lc = least_cost_distance(surf, src_cell, tgt_cell; directions=8)
    cm = current_density_map(surf, src_cell, tgt_cell; directions=8)
    comm = commute_distance(surf, src_cell, tgt_cell; directions=8)
    pinch_curr = cm.current[8, 16]
    maps[label] = (surf=surf, cm=cm, lcc=least_cost_corridor(surf, src_cell, tgt_cell; directions=8))
    push!(rows_mcrae, [label, lc, cm.effective_resistance, comm, pinch_curr])
end

md_table(["Landscape configuration", "Least-cost D_LC", "Effective R_eff",
          "Commute distance", "Pinch-point current (A)"], rows_mcrae; digits=3)
```

| Landscape configuration | Least-cost D_LC | Effective R_eff | Commute distance | Pinch-point current (A) |
|:---|---:|---:|---:|---:|
| Single pinched corridor | 42.435 | 7.891 | 9544.942 | 0.801 |
| Dual parallel corridors | 42.435 | 4.326 | 5945.97 | 0.428 |
| Widened northern bottleneck | 41.192 | 5.631 | 6981.287 | 0.362 |

Look closely at rows 1 and 2 of the table:

- Adding the southern parallel corridor leaves $D_{\mathrm{LC}}$
  **identical** (`42.435`), yet cuts effective resistance
  $R_{\mathrm{eff}}$ from `7.891` to `4.326` (a 45% drop!) and nearly
  halves current density at the northern pinch-point (`0.801 A` down to
  `0.428 A`), directly quantifying corridor redundancy.
- Widening the bottleneck (row 3) reduces both effective resistance
  (`5.631`) and per-cell pinch current (`0.362 A`) by distributing flow
  across three parallel cells instead of one.

Let us visualise the resistance surface, the least-cost corridor swath,
the pairwise circuit current density map, and the wall-to-wall
omnidirectional current map side by side on the dual-corridor landscape:

``` julia
dual_info = maps["Dual parallel corridors"]
omni_dual = omnidirectional_current_map(s_dual; directions=8, boundary_pairs=:cardinal)

R_vis = [isfinite(v) ? log10(v) : NaN for v in s_dual.resistance]
lcc_vis = [isfinite(v) ? min(v, 40.0) : NaN for v in dual_info.lcc.corridor]

p1 = heatmap(R_vis; yflip=true, color=:viridis, title="log10(Resistance) + barriers",
             xlabel="x", ylabel="y", colorbar_title="log10(r)")
p2 = heatmap(lcc_vis; yflip=true, color=:plasma, title="Least-cost corridor (excess cost)",
             xlabel="x", ylabel="y", colorbar_title="Δcost")
p3 = heatmap(dual_info.cm.current; yflip=true, color=:inferno,
             title="Circuit current density (1 A)", xlabel="x", ylabel="y",
             colorbar_title="Current (A)")
p4 = heatmap(omni_dual.current; yflip=true, color=:inferno,
             title="Omnidirectional current map", xlabel="x", ylabel="y",
             colorbar_title="Mean A")

png_figure(plot(p1, p2, p3, p4; layout=(2, 2), size=(760, 560)))
```

![](01_ecology_mcrae2008_circuit_and_saura2007_dpc_files/figure-commonmark/cell-4-output-1.png)

The least-cost corridor highlights the single shortest route, whereas
the circuit current map simultaneously illuminates **both** active
corridors and pinpoints the critical single-cell choke point at
`(row = 8, col = 16)` where current spikes sharply.

### Exact Kron reduction and `ResilienceCore` coarsening certificates

Large landscapes can be tiled into `OpenResistanceNetwork` blocks,
reduced exactly to their boundary terminals via
`schur_complement_network` (exact Schur-complement / Kron reduction), or coarsened spatially
with certified effective-resistance bounds via
`ResilienceCore.CoarseningBound`:

``` julia
# Build an 8x8 fine sub-landscape and compare exact Kron reduction vs 2x spatial coarsening
rng = Xoshiro(2008)
S_fine = [clamp(0.15 + 0.75 * exp(-0.18 * (r - 4.5)^2) + 0.1 * rand(rng), 0.02, 0.99)
          for r in 1:8, c in 1:8]
rs_fine = suitability_to_resistance(S_fine; method=:neg_exp, c=3.0, min_res=1.0, max_res=50.0)
rs_coarse = coarsen_resistance(rs_fine, 2; aggregation=:harmonic)

onet = open_network_from_surface(rs_fine; name=:corridor_tile, directions=4,
                                 ports=(:west, :east))
knet = schur_complement_network(onet)

cb_kron = resistance_coarsening_bound(onet, knet)
cb_spatial = resistance_coarsening_bound(rs_fine, rs_coarse,
                                         [((4, 1), (4, 8)), ((1, 1), (8, 8))];
                                         directions=4)

md_table(["Model reduction", "Nodes (before → after)", "Method", "Max ΔR_eff bound"],
         [["Exact Kron reduction (Schur complement)",
           "$(length(onet.node_names)) → $(length(knet.node_names))",
           cb_kron.method, cb_kron.error_bound],
          ["2× harmonic spatial coarsening",
           "$(n_cells(rs_fine)) → $(n_cells(rs_coarse))",
           cb_spatial.method, cb_spatial.error_bound]]; digits=6)
```

| Model reduction | Nodes (before → after) | Method | Max ΔR_eff bound |
|:---|---:|---:|---:|
| Exact Kron reduction (Schur complement) | 64 → 16 | `lumping` | 0 |
| 2× harmonic spatial coarsening | 64 → 16 | `aggregation` | 3.411688 |

Exact Kron reduction shrinks the 64-node tile to its 16 boundary
terminals with **zero** effective-resistance error (`~1e-15`), whereas
2× raster coarsening incurs a strictly quantified `CoarseningBound`.

## Part 3: Habitat availability and stepping-stone decomposition (Saura & Pascual-Hortal 2007; Saura & Rubio 2010)

We now construct a 10-patch woodland network inspired by **Saura & Rubio
(2010)** (*Ecography* 33:523–537), comprising a western cluster (patches
`W1`–`W4`), an eastern cluster (`E1`–`E4`), a peripheral isolated patch
(`Iso`), and a single tiny central **stepping stone** (`Step`, area =
2.0 ha out of 160 ha total habitat) bridging the gap between the two
clusters.

``` julia
patch_names = [:W1, :W2, :W3, :W4, :Step, :E1, :E2, :E3, :E4, :Iso]
areas = [26.0, 18.0, 22.0, 14.0, 2.0, 24.0, 19.0, 17.0, 12.0, 6.0]
coords = [
    0.0  2.0;   # W1
    0.8  3.6;   # W2
    1.8  2.1;   # W3 (western bridgehead)
    1.0  0.5;   # W4
    3.6  2.0;   # Step (tiny stepping stone!)
    5.4  2.1;   # E1 (eastern bridgehead)
    6.4  3.6;   # E2
    7.1  1.9;   # E3
    6.2  0.4;   # E4
    3.5  6.2;   # Iso (isolated northern patch)
]

# Realistic dispersal kernel across hostile open matrix: individuals can cross up to
# max_distance = 2.6 km directly (p = exp(-0.35 d)), so crossing the 3.6 km open gap
# between W3 and E1 directly is impossible without stepping through `Step` (1.8 + 1.8 km).
D_hab = [hypot(coords[i, 1] - coords[j, 1], coords[i, 2] - coords[j, 2])
         for i in 1:10, j in 1:10]
net_hab = habitat_network_from_distances(areas, D_hab; alpha=0.35, max_distance=2.6,
                                         total_landscape_area=400.0,
                                         patch_names=patch_names, binary_threshold=0.40)

iic_val = integral_index_of_connectivity(net_hab)
pc_val = probability_of_connectivity(net_hab)
imp = patch_importance_dpc(net_hab)

# Verify exact 3-fraction additive identity across all 10 patches
max_identity_err = maximum(abs.(imp.dpc .- (imp.dpc_intra .+ imp.dpc_flux .+ imp.dpc_connector)))

println("IIC = ", round(iic_val; digits=5),
        " | PC = ", round(pc_val; digits=5),
        " | max |dPC - (intra + flux + conn)| = ", max_identity_err)

rows_dpc = [[imp.patch_names[i], imp.areas[i], imp.dpc[i], imp.dpc_intra[i],
             imp.dpc_flux[i], imp.dpc_connector[i]] for i in imp.ranking]

md_table(["Patch", "Area (ha)", "Total dPC (%)", "dPC_intra (%)",
          "dPC_flux (%)", "dPC_connector (%)"], rows_dpc; digits=2)
```

    IIC = 0.06325 | PC = 0.05693 | max |dPC - (intra + flux + conn)| = 0.0

| Patch  | Area (ha) | Total dPC (%) | dPC_intra (%) | dPC_flux (%) | dPC_connector (%) |
|:-------|----------:|--------------:|--------------:|-------------:|------------------:|
| `W3`   |        22 |          37.8 |          5.31 |        22.23 |             10.26 |
| `E1`   |        24 |         37.34 |          6.32 |        21.98 |              9.04 |
| `W1`   |        26 |         28.44 |          7.42 |        21.02 |                 0 |
| `Step` |         2 |         18.77 |          0.04 |          2.4 |             16.33 |
| `W2`   |        18 |         18.43 |          3.56 |        14.87 |                 0 |
| `E2`   |        19 |            18 |          3.96 |        14.04 |                 0 |
| `E3`   |        17 |         17.58 |          3.17 |        14.36 |              0.05 |
| `W4`   |        14 |         14.08 |          2.15 |        11.93 |                 0 |
| `E4`   |        12 |          10.9 |          1.58 |         9.32 |                 0 |
| `Iso`  |         6 |           0.4 |           0.4 |            0 |                 0 |

Look at the stepping stone `Step`:

- It contains just **2.0 ha** (1.25% of total habitat), so its
  intrapatch contribution $\mathrm{dPC}_{\mathrm{intra}}$ is practically
  **zero** and its direct flux $\mathrm{dPC}_{\mathrm{flux}}$ is tiny.
- Yet because removing `Step` severs every multi-step dispersal pathway
  between the entire western cluster (`W1`–`W4`) and eastern cluster
  (`E1`–`E4`), its connector fraction
  $\mathrm{dPC}_{\mathrm{connector}}$ is the **single highest in the
  landscape** — lifting a 2 ha patch above patches ten times its size!
  Prioritising purely by patch area would discard `Step` last,
  collapsing cross-landscape connectivity; `patch_importance_dpc`
  identifies its exact structural role immediately.

``` julia
ord = imp.ranking
lbls = String.(imp.patch_names[ord])
M_dpc = hcat(imp.dpc_intra[ord], imp.dpc_flux[ord], imp.dpc_connector[ord])

plt_dpc = grouped_bars(lbls, ["dPC_intra", "dPC_flux", "dPC_connector"], M_dpc;
                       ylabel="Importance (% of PC)",
                       title="Saura & Rubio (2010) three-fraction dPC decomposition",
                       size=(700, 380))
png_figure(plt_dpc)
```

![](01_ecology_mcrae2008_circuit_and_saura2007_dpc_files/figure-commonmark/cell-7-output-1.png)

## Summary

- **Circuit theory vs. least-cost modelling (McRae et al. 2008)**:
  `effective_resistance` and `current_density_map` quantify
  multi-pathway corridor redundancy and expose narrow movement
  pinch-points invisible to `least_cost_distance` alone.
- **Exact Kron reduction**: `schur_complement_network` preserves every
  pairwise boundary effective resistance to floating-point precision,
  while `resistance_coarsening_bound` certifies raster aggregation error
  in `ResilienceCore`.
- **Habitat availability decomposition (Saura & Rubio 2010)**:
  `patch_importance_dpc` separates internal habitat providers
  (`dPC_intra`), dispersal hubs (`dPC_flux`), and irreplaceable stepping
  stones (`dPC_connector`) with an exact additive identity.
