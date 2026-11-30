# Cross-language validation against R and Python

Independent numerical cross-validation of `LandscapeConnectivity.jl` against:

1. **R** (`R version 4.6.0 (2026-04-24)`):
   - **`gdistance` 1.6.5** (`costDistance`, `accCost`, `passage(..., theta = 0, totalNet = "net")`, and `transitionMatrix` commute-time distances across 4/8 directions, arithmetic/harmonic conductance, non-unit cell resolution, and `NA`/`Inf` barrier walls).
   - **`landscapemetrics` 2.2.1** (patch-level `AREA`, `PERIM`, `PARA`, `SHAPE`, `FRAC`; class-level `CA`, `PLAND`, `NP`, `PD`, `LPI`, `TE`, `ED`, `AI`, `COHESION`, `DIVISION`, `MESH`; landscape-level `PR`, `SHDI`, `SIDI`, `SHEI`, `CONTAG`, `LPI`, `TE`, `ED`, `DIVISION`, `MESH`, under both 4- and 8-neighbour rules).
   - **`igraph` 2.3.4** (weighted shortest paths with disconnected components and tropical `-log(p)` maximum-product dispersal probabilities $p^*_{ij}$).
   - **`survival` 3.8.6** (`clogit(..., method = "exact")`: conditional logistic iSSF coefficients, asymptotic SEs, full Fisher covariance matrix, null and fitted log-likelihoods, AIC, and matched-stratum concordance).
2. **Python** (`Python 3.9.6`, `numpy` 2.0.2, `scipy` 1.13.1):
   - Independent `scipy.linalg` / `scipy.sparse.csgraph` implementations of Moore–Penrose Laplacian effective resistance $R_{\mathrm{eff}}$, commute-time distance, Kirchhoff node voltages & currents, Baez–Fong Kron/Schur complement gluing, Saura & Pascual-Hortal (2007) / Saura & Rubio (2010) `IIC`/`PC`/`dPC_intra`/`dPC_flux`/`dPC_connector`, Cote et al. (2009) `DCI_d`/`DCI_p` and exact budget-constrained barrier removal, and Hanski & Ovaskainen (2000) $\lambda_M$, dominant eigenvector $v$, $V_i = \lambda_M v_i^2$, exact removal drops, and IFM fixed-point equilibria $p^*$.

The scripts in this directory write provenance-stamped JSON fixtures into
`test/fixtures/validation/`; `test/test_validation.jl` reads only those JSON fixtures so
`Pkg.test()` stays 100% pure Julia with zero R or Python runtime dependency.

**Licence boundary:** `gdistance`, `landscapemetrics`, `igraph`, and `survival` are
licensed under GPL / LGPL, whereas `LandscapeConnectivity.jl` is licensed under the MIT
licence. Zero R or C source code is copied or translated; only public API numerical
outputs are compared through the fixture JSON files.

## What is compared

| Quantity | Reference | Script | Fixture |
|:--|:--|:--|:--|
| Least-cost distance (4/8-dir, arithmetic/harmonic, non-unit resolution, barriers), least-cost corridor, net random-walk current map (`passage(theta=0)`), commute-time distance | R `gdistance` 1.6.5 (`raster` 3.6.32) | `validation/connectivity_reference.R` | `test/fixtures/validation/r_connectivity_reference.json` |
| Weighted shortest paths & tropical max-product paths $p^*_{ij}$ | R `igraph` 2.3.4 | `validation/connectivity_reference.R` | `test/fixtures/validation/r_connectivity_reference.json` |
| Patch, class & landscape FRAGSTATS metrics (4- and 8-neighbour, 30 m cells, hectares) | R `landscapemetrics` 2.2.1 (`terra` 1.9.60) | `validation/connectivity_reference.R` | `test/fixtures/validation/r_connectivity_reference.json` |
| Exact conditional logistic iSSF (`coef`, `SE`, `vcov`, `logLik`, `AIC`, `concordance`) | R `survival::clogit` 3.8.6 | `validation/connectivity_reference.R` | `test/fixtures/validation/r_connectivity_reference.json` |
| Circuit $R_{\mathrm{eff}}$, commute time, node voltage & current, Baez–Fong Kron/Schur gluing, Saura `IIC`/`PC`/`dPC`, Cote `DCI_d`/`DCI_p`/exact optimal barrier removal, Hanski $\lambda_M$/$V_i$/$p^*$ | Python `numpy` 2.0.2 / `scipy` 1.13.1 | `validation/scipy_connectivity_reference.py` | `test/fixtures/validation/scipy_connectivity_reference.json` |

## Versions used

- **R**: `R version 4.6.0 (2026-04-24)`, `gdistance` 1.6.5, `landscapemetrics` 2.2.1, `igraph` 2.3.4, `survival` 3.8.6, `raster` 3.6.32, `terra` 1.9.60, `jsonlite` 2.0.0.
- **Python**: Python 3.9.6, `numpy` 2.0.2, `scipy` 1.13.1.
- **Julia**: Julia 1.13.4, `LandscapeConnectivity.jl` 0.1.0, `ForwardDiff` 1.5.0, `Graphs` 1.15.0, `Optim` 2.3.2.

## How to reproduce

From the package root:

```sh
Rscript validation/connectivity_reference.R
python3 validation/scipy_connectivity_reference.py
julia +1.13 --project -e 'using Pkg; Pkg.test()'
```

## Results

### 1. R reference packages versus `LandscapeConnectivity.jl`

| Benchmark | `LandscapeConnectivity.jl` | R reference | Max abs. diff | Notes |
|:--|--:|--:|--:|:--|
| `gdistance` 8-dir `:arithmetic` least-cost (`(1,1) → (6,6)`) | 13.883435 | 13.883435 | 4.30e-13 | `costDistance` + `geoCorrection("c")` |
| `gdistance` 8-dir `:arithmetic` commute-time (`(1,1) → (6,6)`) | 178.553867 | 178.553867 | 9.66e-13 | `vol(G) * R_eff` on `transitionMatrix(tr_r)` |
| `gdistance` 8-dir `:harmonic` least-cost (`(1,1) → (6,6)`) | 14.346804 | 14.346804 | 4.55e-13 | Circuitscape average-resistance edge rule |
| `gdistance` 8-dir `:harmonic` commute-time (`(1,1) → (6,6)`) | 182.772099 | 182.772099 | 9.09e-13 | exact across all 25 node pairs |
| `gdistance` 4-dir `:harmonic` least-cost (`(1,1) → (6,6)`) | 17.900000 | 17.900000 | 3.55e-15 | rook neighbourhood |
| `gdistance` 4-dir `:harmonic` commute-time (`(1,1) → (6,6)`) | 242.258003 | 242.258003 | 1.93e-12 | exact across all 25 node pairs |
| `gdistance` 8-dir `cell_size = 10` least-cost / commute | 143.468037 / 182.772099 | 143.468037 / 182.772099 | 4.55e-13 / 1.14e-12 | scale-invariant commute time verified |
| `gdistance::accCost` corridor (`(1,1) → (6,6)`) | min 14.346804 | min 14.346804 | 4.97e-13 | all 36 corridor cells |
| `gdistance::passage(theta=0, totalNet="net")` | $R_{\mathrm{eff}} = 3.120680$ | net current map | 5.03e-14 | exact McRae (2008) Kirchhoff current match |
| `gdistance` barrier wall (`NA` → `Inf`) least-cost | 14.346804 | 14.346804 | 4.55e-13 | 5 blocked cells across row 4 |
| `igraph` tropical max-product paths $p^*_{ij}$ (7 patches) | 7×7 matrix | 7×7 matrix | 1.11e-16 | exact Viterbi–tropical equivalence |
| `igraph` irregular conductance shortest paths (incl. `Inf`) | 7×7 matrix | 7×7 matrix | 3.34e-13 | isolated node 7 matches `Inf` |
| `landscapemetrics` 8-dir class metrics (11 metrics × 3 classes) | `CA`…`MESH` | `lsm_c_*` | 3.69e-13 | `cell_size = 30 m`, `area_unit = :hectares` |
| `landscapemetrics` 8-dir patch metrics (`AREA`, `PERIM`, `SHAPE`, `FRAC`) | all patches | `lsm_p_*` | 4.81e-13 | `shape_method = :continuous` |
| `landscapemetrics` 8-dir landscape metrics (10 metrics) | `SHDI = 1.098369`, `CONTAG = 4.393032` | `lsm_l_*` | 2.45e-13 | `contag_method = :adjacency` |
| `landscapemetrics` 4-dir patch/class/landscape metrics | all metrics | `lsm_*` (`directions = 4`) | 4.81e-13 | rook neighbourhood |
| `survival::clogit` iSSF (60 strata × 10 rows, 4 covariates) | `logLik = -107.463255`, `conc = 0.794444` | `logLik = -107.463255`, `conc = 0.794444` | `coef 7.22e-13`, `SE 1.33e-13`, `ll 1.08e-12`, `conc 4.44e-14` | exact conditional MLE & Fisher SEs |

### 2. Python `numpy` 2.0.2 / `scipy` 1.13.1 versus `LandscapeConnectivity.jl`

| Benchmark | `LandscapeConnectivity.jl` | Python `scipy` | Max abs. diff |
|:--|--:|--:|--:|
| Circuit effective resistance $R_{\mathrm{eff}}$ (5×5 pinch-point, 5 nodes) | 5×5 matrix | `scipy.linalg.pinv(L)` | 7.11e-15 |
| Circuit commute-time distance $\operatorname{vol}(G) R_{\mathrm{eff}}$ | 5×5 matrix | `vol * R_eff` | 5.12e-13 |
| Kirchhoff node current density & voltages (1 A solve) | 25 nodes | `scipy.linalg.solve` | 1.33e-15 / 1.78e-15 |
| Baez–Fong Kron reduction + gluing (two 3×3 tiles) | 6×6 boundary $R_{\mathrm{eff}}$ | Schur complement | 4.44e-15 |
| Saura `IIC` & `PC` (8-patch stepping-stone network) | `0.130201` / `0.187427` | `0.130201` / `0.187427` | 0.0 / 2.78e-17 |
| Saura `dPC`, `dPC_intra`, `dPC_flux`, `dPC_connector` | 8 patches | `csgraph.shortest_path` | 2.40e-14 |
| Cote river `DCI_d` & `DCI_p` (10 reaches, 5 barriers) | `9.601537` / `30.929954` | `9.601537` / `30.929954` | 0.0 / 0.0 |
| Cote exact budget-constrained optimal barrier removal (`B = 9.0`) | `62.480364` (`[1, 2]`) | `62.480364` (`[1, 2]`) | 1.42e-14 |
| Hanski metapopulation capacity $\lambda_M$ & patch values $V_i$ | `29.356319` | `29.356319` | 1.07e-14 / 2.75e-14 |
| Hanski IFM equilibrium $p^*$ (`δ = 0.25 λ_M`, `0.70 λ_M`, `1.25 λ_M`) | 8 patches | fixed-point solver | 1.44e-13 / 1.56e-12 / 0.0 |

## Convention findings and fixes discovered by cross-validation

1. **FRAGSTATS `SHAPE` index (`shape_method = :continuous` vs `:raster`)**:
   Cross-validation against `landscapemetrics 2.2.1` revealed that `lsm_p_shape` uses the
   McGarigal & Marks (1995) continuous square benchmark $0.25 \, P_p / \sqrt{A_p}$ (matching
   to `4.81e-13`), whereas FRAGSTATS 4.2 also defines a discrete raster minimum-perimeter
   denominator $P_{\mathrm{cells}} / \min P(n_p)$. `patch_metrics` supports both via
   `shape_method = :continuous` (default) and `shape_method = :raster`.
2. **FRAGSTATS `CONTAG` index (`contag_method = :adjacency` vs `:marginal`)**:
   `landscapemetrics::lsm_l_contag` computes joint ordered-adjacency probabilities directly
   from the empirical double-count adjacency matrix $p_{ik} = g_{ik} / \sum_{a,b} g_{ab}$
   (matching to `2.45e-13`), which differs slightly on small grids from weighting
   conditional adjacencies by cell-proportion marginals $P_i g_{ik} / \sum_b g_{ib}$
   because boundary cells have fewer cardinal neighbours. `landscape_metrics` supports
   both via `contag_method = :adjacency` (default) and `contag_method = :marginal`.
3. **Upstream R 4.6 / `gdistance 1.6.5` `commuteDistance` bug**:
   Under R 4.6.0 + `gdistance 1.6.5` + `igraph 2.3.4`, `gdistance::commuteDistance` raises
   an internal `subscript out of bounds` error in `.rD`. The validation script therefore
   verifies `gdistance::costDistance`, `gdistance::accCost`, and
   `gdistance::passage(..., theta = 0, totalNet = "net")` directly, and evaluates exact
   commute-time distance on `gdistance::transitionMatrix(tr_r)` via `MASS::ginv(L)` (with
   a second completely independent check in Python `scipy.linalg.pinv(L)`). Both agree
   with `LandscapeConnectivity.commute_distance` to `< 2e-12`.
4. **SciPy `csgraph.shortest_path` dense zero-weight pitfall**:
   In `scipy.sparse.csgraph`, an entry `0.0` in a dense array denotes an absent edge rather
   than a zero-weight edge (`-log(1.0) = 0.0` for unobstructed river reaches). Passing
   `csgraph.csgraph_from_dense(W_log, null_value=np.inf)` resolved the pitfall so Python
   and Julia agree to `0.0` on both `DCI_d` and `DCI_p`.
