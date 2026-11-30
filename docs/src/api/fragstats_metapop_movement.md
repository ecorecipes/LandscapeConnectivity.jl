# FRAGSTATS, Metapopulations and Movement (iSSF)

```@meta
CurrentModule = LandscapeConnectivity
```

## FRAGSTATS Pattern Metrics (McGarigal et al. 2012)

```@docs
PatchMetricRow
ClassMetricRow
LandscapeMetricsResult
label_patches
patch_metrics
class_metrics
landscape_metrics
```

## Spatially Realistic Metapopulations (Hanski 1994; Hanski & Ovaskainen 2000)

```@docs
MetapopulationLandscape
MetapopulationCapacity
MetapopulationEquilibrium
IFMSimulation
metapopulation_capacity
patch_removal_capacity
metapopulation_persists
ifm_equilibrium
simulate_ifm
```

## Integrated Step-Selection Functions and Movement Simulation (Avgar et al. 2016)

```@docs
StepData
ISSFResult
MovementTrajectory
fit_issf
rss
log_rss
simulate_movement
sample_available_steps
```
