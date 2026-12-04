# Ecosystem Interfaces, Extensions and Exceptions

```@meta
CurrentModule = LandscapeConnectivity
```

## `EcologicalInterfaces` Interventions and Management Problems

```@docs
BarrierRemovalAction
CorridorRestorationAction
PatchProtectionAction
ConnectivityManagementProblem
```

## Weak-Dependency Extension Entry Points

```@docs
connectivity_decision_problem
as_connectivity_penalty
resistance_from_sdm
resistance_coarsening_bound
resistance_surface_from_raster
resistance_surface_to_raster
```

## Typed Exception Hierarchy

```@docs
ConnectivityError
ResistanceDomainError
GraphTopologyError
MovementModelError
MissingConnectivityExtensionError
```
