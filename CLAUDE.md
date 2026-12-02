# LandscapeConnectivity.jl

Landscape connectivity, circuit theory, habitat availability, dendritic river networks,
FRAGSTATS pattern metrics, spatially realistic metapopulations, and integrated
step-selection functions in Julia 1.13 for the `ecorecipes` ecosystem.

## Place in the ecosystem

`LandscapeConnectivity.jl` is the Catlab-free spatial-connectivity core of the `ecorecipes`
ecosystem (zero clash with `Circuitscape.jl`, `Omniscape.jl`, `NeutralLandscapes.jl`, or
`MetapopulationDynamics.jl`).

- Hard dependencies: `EcologicalInterfaces` (via `[sources]` GitHub URL), `ForwardDiff`,
  `Graphs`, `LogExpFunctions`, `Optim`, `SpecialFunctions`, `Tables`, and Julia standard
  libraries (`LinearAlgebra`, `Logging`, `Random`, `SparseArrays`, `Statistics`).
- Weak-dependency extensions (`ext/`):
  - `ResilienceCore` → `LandscapeConnectivityResilienceCoreExt`
    (`ResilienceCore.ProjectionMatrix(::MetapopulationLandscape)`, `derivation_events`,
    `derivation_ledger`, `coarsening_bound`, `resistance_coarsening_bound`).
  - `DecisionAnalysis` → `LandscapeConnectivityDecisionAnalysisExt`
    (`connectivity_decision_problem`).
  - `ConservationPlanning` → `LandscapeConnectivityConservationPlanningExt`
    (`as_connectivity_penalty`).
  - `EcologicalDistributionModels` → `LandscapeConnectivityEDMExt`
    (`resistance_from_sdm`).
- A planned `CategoricalLandscapeConnectivity.jl` companion lifts Lawvere least-cost
  metrics, Baez–Fong open resistor networks (`OpenResistanceNetwork`,
  `schur_complement_network`, `glue_resistance_networks`), river DAG cospans, and Hanski
  patch-inclusion morphisms into structured/decorated cospans (`docs/src/categorical.md`).

## Invariants that must not be broken

- **Strictly Catlab-free (ADR 0009)**: zero `Catlab`, `GATlab`, or `ACSets` in `[deps]`,
  `[weakdeps]`, `[extras]`, `docs/`, or `vignettes/`. Never define or export `:compose`,
  `:otimes`, `:id`, `:mcopy`, `:delete`, `:braid`, `:dom`, `:codom`, `:regret`, or
  `:regrets` (enforced by `test/test_docstrings.jl` and `test/test_algebraic_laws.jl`).
- **Keep every `[sources]` entry a GitHub URL** (except `{path = ".."}` in `docs/` and
  `vignettes/` for the package itself).
- **Zero precompilation method overwrites**: public extension stubs dispatch via
  `Base.get_extension(LandscapeConnectivity, ...)` and throw
  `MissingConnectivityExtensionError` when unloaded.
- **Immutability**: `ResistanceSurface`, `OpenResistanceNetwork`, `HabitatNetwork`,
  `RiverNetwork`, `MetapopulationLandscape`, `StepData`, and all result structs are
  immutable and copy caller arrays on construction.
- **Baez–Fong Kron-reduction functoriality**: `schur_complement_network` preserves every
  boundary pairwise effective resistance identically, and
  `Kron(glue(A, B)) == Kron(glue(Kron(A), Kron(B)))`.
- **Exact Saura & Rubio (2010) 3-way identity**:
  `dPC_k == dPC_intra,k + dPC_flux,k + dPC_connector,k` with all three fractions `>= 0`.
- **No `Core.Box` closures**: no method in `LandscapeConnectivity` may box a captured
  variable (enforced by `test/test_docstrings.jl`).
- **Deterministic randomness**: all stochastic simulations (`simulate_ifm`,
  `simulate_movement`, `sample_available_steps`, `parameter_draws`) use seeded
  `Random.Xoshiro`.
- **Typed exceptions (ADR 0013)**: domain errors raise concrete subtypes of
  `ConnectivityError`; invalid arguments raise `ArgumentError`; never call bare
  `error(...)`.

## Cross-language validation

- `validation/connectivity_reference.R` (R `gdistance` 1.6.5, `landscapemetrics` 2.2.1,
  `igraph` 2.3.4, `survival` 3.8.6) and `validation/scipy_connectivity_reference.py`
  (Python `numpy` 2.0.2 / `scipy` 1.13.1) generate provenance-stamped JSON fixtures under
  `test/fixtures/validation/`.
- `test/test_validation.jl` reads only those JSON fixtures, so `Pkg.test()` requires
  neither R nor Python. Never copy GPL R source code into the package; compare numerical
  outputs only (see `validation/README.md`).

## Commands

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl [--check]
julia +1.13 --project=docs docs/make.jl --no-deploy
```

## Style

Formatted with `Runic.jl` (`julia +1.13 --project=@runic -m Runic --inplace .`); `snake_case` functions, `CamelCase` types, leading
underscore for internals; British spelling in prose and American in identifiers; no emojis.
Every exported name owned by `LandscapeConnectivity` has a docstring
(`test/test_docstrings.jl`) and appears in `docs/src/api/*.md` (strict Documenter build).
