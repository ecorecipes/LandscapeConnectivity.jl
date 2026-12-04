# Ecosystem adapters (EcologicalInterfaces verbs, typed management interventions),
# zero-overwrite weak-dependency extension stubs (Base.get_extension), Tables.jl interfaces,
# and plain-text Base.show formatting.

# ==============================================================================
# 1. Typed Connectivity Management Interventions (EcologicalInterfaces)
# ==============================================================================

"""
    BarrierRemovalAction(name, barriers; passability_up=1.0, passability_down=1.0, cost=nothing)

An `EcologicalInterfaces.AbstractEcologicalAction` representing removal or fishway retrofit
of specified `barriers` (edge indices or barrier names) on a [`RiverNetwork`](@ref).
"""
struct BarrierRemovalAction <: AbstractEcologicalAction
    name::Symbol
    barriers::Vector{Any}
    passability_up::Float64
    passability_down::Float64
    cost::Union{Nothing, Float64}

    function BarrierRemovalAction(
            name::Union{Symbol, AbstractString},
            barriers::AbstractVector;
            passability_up::Real = 1.0,
            passability_down::Real = 1.0,
            cost::Union{Nothing, Real} = nothing
        )
        pu = Float64(passability_up)
        pd = Float64(passability_down)
        (isfinite(pu) && 0.0 <= pu <= 1.0) ||
            throw(ArgumentError("passability_up must lie in [0, 1], got $passability_up"))
        (isfinite(pd) && 0.0 <= pd <= 1.0) ||
            throw(ArgumentError("passability_down must lie in [0, 1], got $passability_down"))
        cf = if cost === nothing
            nothing
        else
            v = Float64(cost)
            (isfinite(v) && v >= 0.0) ||
                throw(ArgumentError("cost must be finite and nonnegative, got $cost"))
            v
        end
        return new(Symbol(name), collect(Any, barriers), pu, pd, cf)
    end
end

"""
    CorridorRestorationAction(name, cells, new_resistance; cost=0.0)

An `EcologicalInterfaces.AbstractEcologicalAction` representing wildlife corridor
restoration on a [`ResistanceSurface`](@ref) that reduces cell resistances at `cells`
(linear indices or `(row, col)` tuples) to `new_resistance` (scalar or per-cell vector).
"""
struct CorridorRestorationAction <: AbstractEcologicalAction
    name::Symbol
    cells::Vector{Any}
    new_resistance::Vector{Float64}
    cost::Float64

    function CorridorRestorationAction(
            name::Union{Symbol, AbstractString},
            cells::AbstractVector,
            new_resistance::Union{Real, AbstractVector{<:Real}};
            cost::Real = 0.0
        )
        nc = length(cells)
        res_vec = if new_resistance isa Real
            v = Float64(new_resistance)
            (!isnan(v) && v > 0.0) ||
                throw(ArgumentError("new_resistance must lie in (0, Inf], got $new_resistance"))
            fill(v, nc)
        else
            length(new_resistance) == nc ||
                throw(ArgumentError("new_resistance length $(length(new_resistance)) != $nc cells"))
            out = Vector{Float64}(undef, nc)
            for i in 1:nc
                v = Float64(new_resistance[i])
                (!isnan(v) && v > 0.0) ||
                    throw(ArgumentError("new_resistance[$i] must lie in (0, Inf], got $(new_resistance[i])"))
                out[i] = v
            end
            out
        end
        cf = Float64(cost)
        (isfinite(cf) && cf >= 0.0) ||
            throw(ArgumentError("cost must be finite and nonnegative, got $cost"))
        return new(Symbol(name), collect(Any, cells), res_vec, cf)
    end
end

"""
    PatchProtectionAction(name, area_multipliers; cost=0.0)

An `EcologicalInterfaces.AbstractEcologicalAction` scaling patch areas on a
[`HabitatNetwork`](@ref) or [`MetapopulationLandscape`](@ref) (for example protecting or
enlarging habitat patches, or modelling patch loss with multipliers `< 1`).
"""
struct PatchProtectionAction <: AbstractEcologicalAction
    name::Symbol
    area_multipliers::Vector{Float64}
    cost::Float64

    function PatchProtectionAction(
            name::Union{Symbol, AbstractString},
            area_multipliers::AbstractVector{<:Real};
            cost::Real = 0.0
        )
        isempty(area_multipliers) &&
            throw(ArgumentError("area_multipliers must be non-empty"))
        am = Vector{Float64}(undef, length(area_multipliers))
        for i in eachindex(area_multipliers)
            v = Float64(area_multipliers[i])
            (isfinite(v) && v > 0.0) ||
                throw(ArgumentError("area_multipliers[$i] must be finite and positive, got $(area_multipliers[i])"))
            am[i] = v
        end
        cf = Float64(cost)
        (isfinite(cf) && cf >= 0.0) ||
            throw(ArgumentError("cost must be finite and nonnegative, got $cost"))
        return new(Symbol(name), am, cf)
    end
end

# ==============================================================================
# 2. ConnectivityManagementProblem & EcologicalInterfaces Adapter Verbs
# ==============================================================================

"""
    ConnectivityManagementProblem(target;
                                  focal_pairs=nothing, mode=:diadromous,
                                  directions=8, combine=:harmonic,
                                  delta=1.0, action=no_intervention,
                                  parameters=NamedTuple())

Immutable decision-ready connectivity management problem wrapping a [`RiverNetwork`](@ref),
[`ResistanceSurface`](@ref), [`HabitatNetwork`](@ref), or [`MetapopulationLandscape`](@ref),
implementing all six `EcologicalInterfaces` adapter verbs (`with_parameters`,
`apply_action`, `simulate`, `outcome`, `parameter_draws`, `draw_weights`) without depending
on `DecisionAnalysis.jl`.
"""
struct ConnectivityManagementProblem{T, A, P <: NamedTuple}
    target::T
    focal_pairs::Union{Nothing, Vector{Tuple{Int, Int}}}
    mode::Symbol
    directions::Int
    combine::Symbol
    delta::Float64
    action::A
    parameters::P

    function ConnectivityManagementProblem(
            target::T;
            focal_pairs = nothing,
            mode::Symbol = :diadromous,
            directions::Int = 8,
            combine::Symbol = :harmonic,
            delta::Real = 1.0,
            action::A = no_intervention,
            parameters::P = NamedTuple()
        ) where {
            T, A,
            P <: NamedTuple,
        }
        (
            target isa RiverNetwork || target isa ResistanceSurface ||
                target isa HabitatNetwork || target isa MetapopulationLandscape
        ) ||
            throw(ArgumentError("target must be RiverNetwork, ResistanceSurface, HabitatNetwork, or MetapopulationLandscape"))
        fp = if focal_pairs === nothing
            nothing
        else
            out = Tuple{Int, Int}[]
            for pair in focal_pairs
                if target isa ResistanceSurface
                    push!(
                        out,
                        (_resolve_cell(target, pair[1]), _resolve_cell(target, pair[2]))
                    )
                else
                    push!(out, (Int(pair[1]), Int(pair[2])))
                end
            end
            out
        end
        df = Float64(delta)
        (isfinite(df) && df >= 0.0) ||
            throw(ArgumentError("delta must be finite and nonnegative, got $delta"))
        return new{T, A, P}(target, fp, mode, directions, combine, df, action, parameters)
    end
end

function _apply_params_to_target(r::RiverNetwork, θ::NamedTuple)
    pup = copy(r.passability_up)
    pdown = copy(r.passability_down)
    bcosts = copy(r.barrier_costs)
    if haskey(θ, :passability_up)
        pup = Float64.(collect(θ.passability_up))
    end
    if haskey(θ, :passability_down)
        pdown = Float64.(collect(θ.passability_down))
    end
    if haskey(θ, :passability_scale)
        sc = Float64(θ.passability_scale)
        pup .= clamp.(pup .* sc, 0.0, 1.0)
        pdown .= clamp.(pdown .* sc, 0.0, 1.0)
    end
    if haskey(θ, :barrier_costs)
        bcosts = Float64.(collect(θ.barrier_costs))
    end
    return RiverNetwork(
        r.lengths, r.edges; reach_names = r.reach_names, outlet = r.outlet,
        passability_up = pup, passability_down = pdown,
        barrier_names = r.barrier_names, barrier_costs = bcosts
    )
end

function _apply_params_to_target(s::ResistanceSurface, θ::NamedTuple)
    R = copy(s.resistance)
    if haskey(θ, :resistance)
        R = Matrix{Float64}(θ.resistance)
    elseif haskey(θ, :resistance_multiplier)
        m = Float64(θ.resistance_multiplier)
        m > 0.0 || throw(ArgumentError("resistance_multiplier must be positive, got $m"))
        @inbounds for i in eachindex(R)
            isfinite(R[i]) && (R[i] *= m)
        end
    elseif haskey(θ, :resistance_power)
        pw = Float64(θ.resistance_power)
        pw > 0.0 || throw(ArgumentError("resistance_power must be positive, got $pw"))
        @inbounds for i in eachindex(R)
            isfinite(R[i]) && (R[i] = R[i]^pw)
        end
    end
    return ResistanceSurface(
        R; dx = s.dx, dy = s.dy, origin = s.origin, crs = s.crs,
        orientation = s.orientation
    )
end

function _apply_params_to_target(net::HabitatNetwork, θ::NamedTuple)
    areas = haskey(θ, :areas) ? Float64.(collect(θ.areas)) : copy(net.areas)
    P = copy(net.dispersal_probs)
    if haskey(θ, :dispersal_power)
        pw = Float64(θ.dispersal_power)
        pw > 0.0 || throw(ArgumentError("dispersal_power must be positive, got $pw"))
        @inbounds for idx in eachindex(P)
            P[idx] = P[idx]^pw
        end
        for i in axes(P, 1)
            P[i, i] = 1.0
        end
    elseif haskey(θ, :dispersal_probs)
        P = Matrix{Float64}(θ.dispersal_probs)
    end
    al = max(net.total_landscape_area, sum(areas))
    return HabitatNetwork(
        areas, P; total_landscape_area = al, patch_names = net.patch_names,
        binary_threshold = net.binary_threshold
    )
end

function _apply_params_to_target(mp::MetapopulationLandscape, θ::NamedTuple)
    alpha_new = haskey(θ, :alpha) ? Float64(θ.alpha) : mp.alpha
    areas_new = haskey(θ, :areas) ? Float64.(collect(θ.areas)) : copy(mp.areas)
    return MetapopulationLandscape(
        areas_new, mp.distances; alpha = alpha_new,
        zeta_em = mp.zeta_em, zeta_im = mp.zeta_im,
        self_colonization = mp.self_colonization,
        patch_names = mp.patch_names
    )
end

function EcologicalInterfaces.with_parameters(
        prob::ConnectivityManagementProblem,
        θ::NamedTuple
    )
    new_target = _apply_params_to_target(prob.target, θ)
    new_delta = haskey(θ, :delta) ? Float64(θ.delta) : prob.delta
    new_mode = haskey(θ, :mode) ? Symbol(θ.mode) : prob.mode
    return ConnectivityManagementProblem(
        new_target; focal_pairs = prob.focal_pairs,
        mode = new_mode, directions = prob.directions,
        combine = prob.combine, delta = new_delta,
        action = prob.action,
        parameters = merge(prob.parameters, θ)
    )
end

function EcologicalInterfaces.apply_action(
        prob::ConnectivityManagementProblem,
        ::NoIntervention
    )
    return prob
end

function EcologicalInterfaces.apply_action(
        prob::ConnectivityManagementProblem,
        action::AbstractEcologicalAction
    )
    return ConnectivityManagementProblem(
        prob.target; focal_pairs = prob.focal_pairs,
        mode = prob.mode, directions = prob.directions,
        combine = prob.combine, delta = prob.delta,
        action = action, parameters = prob.parameters
    )
end

function _resolve_river_action_cost(r::RiverNetwork, a::BarrierRemovalAction)
    a.cost !== nothing && return a.cost
    bmap = Dict{Symbol, Int}(nm => k for (k, nm) in enumerate(r.barrier_names))
    tot = 0.0
    for b in a.barriers
        idx = b isa Integer ? Int(b) : get(bmap, Symbol(b), 0)
        (1 <= idx <= length(r.edges)) && (tot += r.barrier_costs[idx])
    end
    return tot
end

function EcologicalInterfaces.simulate(
        prob::ConnectivityManagementProblem{RiverNetwork};
        rng::AbstractRNG = Xoshiro(1)
    )
    _ = rng # deterministic river evaluation
    r = prob.target
    a = prob.action
    cost = 0.0
    n_rem = 0
    r_eff = if a isa NoIntervention
        r
    elseif a isa BarrierRemovalAction
        cost = _resolve_river_action_cost(r, a)
        n_rem = length(a.barriers)
        isempty(a.barriers) ? r :
            remove_barriers(
                r, a.barriers; passability_up = a.passability_up,
                passability_down = a.passability_down
            )
    else
        throw(ArgumentError("unsupported action type $(typeof(a)) for RiverNetwork"))
    end
    dci = dendritic_connectivity_index(r_eff; mode = prob.mode)
    dci_p = dendritic_connectivity_index(r_eff; mode = :potamodromous)
    dci_d = dendritic_connectivity_index(r_eff; mode = :diadromous)
    return (;
        river = r_eff, dci, dci_diadromous = dci_d, dci_potamodromous = dci_p,
        restoration_cost = cost, n_barriers_removed = Float64(n_rem),
    )
end

function EcologicalInterfaces.simulate(
        prob::ConnectivityManagementProblem{ResistanceSurface};
        rng::AbstractRNG = Xoshiro(1)
    )
    _ = rng
    s = prob.target
    a = prob.action
    cost = 0.0
    s_eff = if a isa NoIntervention
        s
    elseif a isa CorridorRestorationAction
        cost = a.cost
        R = copy(s.resistance)
        for (i, cell) in enumerate(a.cells)
            idx = _resolve_cell(s, cell)
            R[idx] = a.new_resistance[i]
        end
        ResistanceSurface(
            R; dx = s.dx, dy = s.dy, origin = s.origin, crs = s.crs,
            orientation = s.orientation
        )
    else
        throw(ArgumentError("unsupported action type $(typeof(a)) for ResistanceSurface"))
    end
    pairs_use = if prob.focal_pairs !== nothing && !isempty(prob.focal_pairs)
        prob.focal_pairs
    else
        ny, nx = size(s_eff.resistance)
        Tuple{Int, Int}[(cell_index(s_eff, 1, 1), cell_index(s_eff, ny, nx))]
    end
    W = conductance_graph(s_eff; directions = prob.directions, combine = prob.combine)
    r_vals = Float64[effective_resistance(W, u, v) for (u, v) in pairs_use]
    lc_vals = Float64[least_cost_distance(W, u, v) for (u, v) in pairs_use]
    cond_vals = Float64[isfinite(r) && r > 0.0 ? 1.0 / r : 0.0 for r in r_vals]
    return (;
        surface = s_eff, mean_effective_resistance = mean(r_vals),
        mean_least_cost = mean(lc_vals), mean_conductance = mean(cond_vals),
        restoration_cost = cost,
    )
end

function EcologicalInterfaces.simulate(
        prob::ConnectivityManagementProblem{HabitatNetwork};
        rng::AbstractRNG = Xoshiro(1)
    )
    _ = rng
    net = prob.target
    a = prob.action
    cost = 0.0
    net_eff = if a isa NoIntervention
        net
    elseif a isa PatchProtectionAction
        length(a.area_multipliers) == length(net.areas) ||
            throw(ArgumentError("PatchProtectionAction length mismatch"))
        cost = a.cost
        new_areas = net.areas .* a.area_multipliers
        al = max(net.total_landscape_area, sum(new_areas))
        HabitatNetwork(
            new_areas, net.dispersal_probs; total_landscape_area = al,
            patch_names = net.patch_names, binary_threshold = net.binary_threshold
        )
    else
        throw(ArgumentError("unsupported action type $(typeof(a)) for HabitatNetwork"))
    end
    pc = probability_of_connectivity(net_eff)
    iic = integral_index_of_connectivity(net_eff)
    return (; network = net_eff, pc, iic, restoration_cost = cost)
end

function EcologicalInterfaces.simulate(
        prob::ConnectivityManagementProblem{MetapopulationLandscape};
        rng::AbstractRNG = Xoshiro(1)
    )
    _ = rng
    mp = prob.target
    a = prob.action
    cost = 0.0
    mp_eff = if a isa NoIntervention
        mp
    elseif a isa PatchProtectionAction
        length(a.area_multipliers) == length(mp.areas) ||
            throw(ArgumentError("PatchProtectionAction length mismatch"))
        cost = a.cost
        MetapopulationLandscape(
            mp.areas .* a.area_multipliers, mp.distances;
            alpha = mp.alpha, zeta_em = mp.zeta_em, zeta_im = mp.zeta_im,
            self_colonization = mp.self_colonization,
            patch_names = mp.patch_names
        )
    else
        throw(ArgumentError("unsupported action type $(typeof(a)) for MetapopulationLandscape"))
    end
    eq = ifm_equilibrium(mp_eff, prob.delta)
    return (;
        metapopulation = mp_eff, lambda_m = eq.lambda_m,
        weighted_occupancy = eq.weighted_occupancy, mean_occupancy = eq.mean_occupancy,
        persists = eq.persists ? 1.0 : 0.0, restoration_cost = cost,
    )
end

function EcologicalInterfaces.outcome(
        ::ConnectivityManagementProblem{RiverNetwork},
        sol::NamedTuple
    )
    return (;
        dci = sol.dci, dci_diadromous = sol.dci_diadromous,
        dci_potamodromous = sol.dci_potamodromous,
        restoration_cost = sol.restoration_cost,
        n_barriers_removed = sol.n_barriers_removed,
    )
end

function EcologicalInterfaces.outcome(
        ::ConnectivityManagementProblem{ResistanceSurface},
        sol::NamedTuple
    )
    return (;
        mean_effective_resistance = sol.mean_effective_resistance,
        mean_least_cost = sol.mean_least_cost, mean_conductance = sol.mean_conductance,
        restoration_cost = sol.restoration_cost,
    )
end

function EcologicalInterfaces.outcome(
        ::ConnectivityManagementProblem{HabitatNetwork},
        sol::NamedTuple
    )
    return (; pc = sol.pc, iic = sol.iic, restoration_cost = sol.restoration_cost)
end

function EcologicalInterfaces.outcome(
        ::ConnectivityManagementProblem{MetapopulationLandscape},
        sol::NamedTuple
    )
    return (;
        lambda_m = sol.lambda_m, weighted_occupancy = sol.weighted_occupancy,
        mean_occupancy = sol.mean_occupancy, persists = sol.persists,
        restoration_cost = sol.restoration_cost,
    )
end

function EcologicalInterfaces.draw_weights(::ISSFResult; n_draws::Integer = 1000)
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    return fill(1.0 / nd, nd)
end

function EcologicalInterfaces.parameter_draws(
        fit::ISSFResult;
        n_draws::Integer = 1000,
        rng::AbstractRNG = Xoshiro(1)
    )
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    p = length(fit.coef)
    F = cholesky(Symmetric(fit.vcov); check = false)
    L = if issuccess(F)
        Matrix{Float64}(F.L)
    else
        ev = eigen(Symmetric(fit.vcov))
        ev.vectors * Diagonal(sqrt.(max.(0.0, ev.values)))
    end
    Z = randn(rng, p, nd)
    draws = fit.coef .+ L * Z
    syms = Tuple(fit.cov_names)
    cols = Tuple(Vector{Float64}(vec(view(draws, j, :))) for j in 1:p)
    return NamedTuple{syms}(cols)
end

# ==============================================================================
# 3. Zero-Overwrite Weak-Dependency Extension Stubs (Base.get_extension)
# ==============================================================================

"""
    connectivity_decision_problem(prob_or_model, actions, scenarios; kwargs...)

Convert a connectivity management problem (a [`RiverNetwork`](@ref),
[`ResistanceSurface`](@ref), [`HabitatNetwork`](@ref), [`MetapopulationLandscape`](@ref),
or [`ConnectivityManagementProblem`](@ref)) with candidate interventions and parameter
uncertainty scenarios into a `DecisionAnalysis.DecisionProblem`.

Requires `using DecisionAnalysis` (extension
`LandscapeConnectivityDecisionAnalysisExt`).
"""
function connectivity_decision_problem(args...; kwargs...)
    ext = Base.get_extension(
        LandscapeConnectivity,
        :LandscapeConnectivityDecisionAnalysisExt
    )
    ext === nothing &&
        throw(
        MissingConnectivityExtensionError(
            :connectivity_decision_problem,
            :DecisionAnalysis
        )
    )
    return ext._connectivity_decision_problem(args...; kwargs...)
end

"""
    as_connectivity_penalty(obj; kwargs...) -> SparseMatrixCSC{Float64,Int}

Export a [`RiverNetwork`](@ref), [`ResistanceSurface`](@ref), or [`HabitatNetwork`](@ref)
into a validated sparse `N × N` connectivity matrix directly consumable as
`connectivity_matrix` in `ConservationPlanning.ConservationProblem`.

Requires `using ConservationPlanning` (extension
`LandscapeConnectivityConservationPlanningExt`).
"""
function as_connectivity_penalty(args...; kwargs...)
    ext = Base.get_extension(
        LandscapeConnectivity,
        :LandscapeConnectivityConservationPlanningExt
    )
    ext === nothing &&
        throw(
        MissingConnectivityExtensionError(
            :as_connectivity_penalty,
            :ConservationPlanning
        )
    )
    return ext._as_connectivity_penalty(args...; kwargs...)
end

"""
    resistance_from_sdm(pred; method=:neg_exp, c=2.0, min_res=1.0, max_res=100.0,
                        normalize_suitability=true,
                        orientation=EcologicalInterfaces.spatial_orientation(pred.grid)) -> ResistanceSurface

Convert an `EcologicalDistributionModels.SpatialPrediction` into a
[`ResistanceSurface`](@ref) using Keeley et al. (2016) suitability-to-resistance
transformations, preserving spatial resolution, extent, CRS, orientation, and masked
barriers. When `orientation` differs from `spatial_orientation(pred.grid)` (for example
requesting `orientation = :north_up` from a `:south_up` `EnvironmentalGrid`), rows are
automatically reoriented via [`reorient_surface`](@ref).

Requires `using EcologicalDistributionModels` (extension
`LandscapeConnectivityEDMExt`).
"""
function resistance_from_sdm(args...; kwargs...)
    ext = Base.get_extension(LandscapeConnectivity, :LandscapeConnectivityEDMExt)
    ext === nothing &&
        throw(
        MissingConnectivityExtensionError(
            :resistance_from_sdm,
            :EcologicalDistributionModels
        )
    )
    return ext._resistance_from_sdm(args...; kwargs...)
end

"""
    resistance_coarsening_bound(fine, coarse, args...; kwargs...)

Construct a `ResilienceCore.CoarseningBound` certifying the exact effective-resistance
discrepancy between a fine and coarse [`ResistanceSurface`](@ref) (or between an
[`OpenResistanceNetwork`](@ref) and its Kron-reduced Schur complement).

Requires `using ResilienceCore` (extension `LandscapeConnectivityResilienceCoreExt`).
"""
function resistance_coarsening_bound(args...; kwargs...)
    ext = Base.get_extension(
        LandscapeConnectivity,
        :LandscapeConnectivityResilienceCoreExt
    )
    ext === nothing &&
        throw(
        MissingConnectivityExtensionError(
            :resistance_coarsening_bound,
            :ResilienceCore
        )
    )
    return ext._resistance_coarsening_bound(args...; kwargs...)
end

"""
    resistance_surface_from_raster(r; orientation = :south_up,
                                   crs = nothing,
                                   missing_as_barrier = true) -> ResistanceSurface

Convert a 2D `Rasters.AbstractRaster` carrying `X` and `Y` dimensions into an immutable
[`ResistanceSurface`](@ref), preserving cell spacing, lower-left spatial origin, CRS, and
physical North–South alignment under the requested `orientation` (`:south_up` or
`:north_up`).

When `missing_as_barrier = true` (default), `missing`, `missingval`, and `NaN` cells are
mapped to impassable `Inf` barriers.

Requires `using Rasters` (extension `LandscapeConnectivityRastersExt`).
"""
function resistance_surface_from_raster(args...; kwargs...)
    ext = Base.get_extension(
        LandscapeConnectivity,
        :LandscapeConnectivityRastersExt
    )
    ext === nothing &&
        throw(
        MissingConnectivityExtensionError(
            :resistance_surface_from_raster,
            :Rasters
        )
    )
    return ext._resistance_surface_from_raster(args...; kwargs...)
end

"""
    resistance_surface_to_raster(surf::ResistanceSurface;
                                 name = :resistance,
                                 barrier_as_nan = false) -> Rasters.Raster

Convert a [`ResistanceSurface`](@ref) into a 2D `Rasters.Raster` with strictly ascending
`X` and `Y` cell-centre coordinates, honouring `EcologicalInterfaces.spatial_orientation(surf)`
so that physical North and South remain aligned (automatically reversing rows when
`surf.orientation === :north_up`).

Requires `using Rasters` (extension `LandscapeConnectivityRastersExt`).
"""
function resistance_surface_to_raster(args...; kwargs...)
    ext = Base.get_extension(
        LandscapeConnectivity,
        :LandscapeConnectivityRastersExt
    )
    ext === nothing &&
        throw(
        MissingConnectivityExtensionError(
            :resistance_surface_to_raster,
            :Rasters
        )
    )
    return ext._resistance_surface_to_raster(args...; kwargs...)
end

# ==============================================================================
# 4. Tables.jl Interfaces
# ==============================================================================

Tables.istable(::Type{PatchImportance}) = true
Tables.rowaccess(::Type{PatchImportance}) = true
function Tables.rows(pi::PatchImportance)
    return [
        (;
            patch = pi.patch_names[i], area = pi.areas[i], dpc = pi.dpc[i],
            dpc_intra = pi.dpc_intra[i], dpc_flux = pi.dpc_flux[i],
            dpc_connector = pi.dpc_connector[i],
        ) for i in eachindex(pi.patch_names)
    ]
end

Tables.istable(::Type{BarrierPriority}) = true
Tables.rowaccess(::Type{BarrierPriority}) = true
function Tables.rows(bp::BarrierPriority)
    return [
        (;
            barrier = bp.barrier_names[i], edge_index = bp.edge_indices[i],
            cost = bp.costs[i], marginal_gain = bp.marginal_gain[i],
            gain_per_cost = bp.gain_per_cost[i],
            selected = (bp.edge_indices[i] in bp.selected_barriers),
        )
            for i in eachindex(bp.barrier_names)
    ]
end

Tables.istable(::Type{ISSFResult}) = true
Tables.rowaccess(::Type{ISSFResult}) = true
function Tables.rows(fit::ISSFResult)
    return [
        (;
            covariate = fit.cov_names[i], coef = fit.coef[i], se = fit.se[i],
            z = fit.z_values[i], p_value = fit.p_values[i],
        ) for i in eachindex(fit.coef)
    ]
end

Tables.istable(::Type{ResistanceSurface}) = true
Tables.rowaccess(::Type{ResistanceSurface}) = true
function Tables.rows(surf::ResistanceSurface)
    ny, nx = size(surf.resistance)
    ox, oy = surf.origin
    north_up = surf.orientation === :north_up
    rows = NamedTuple[]
    sizehint!(rows, ny * nx)
    for c in 1:nx, r in 1:ny
        y = north_up ? oy + (ny - r + 0.5) * surf.dy : oy + (r - 0.5) * surf.dy
        push!(
            rows,
            (;
                row = r, col = c, x = ox + (c - 0.5) * surf.dx, y = y,
                resistance = surf.resistance[r, c],
            )
        )
    end
    return rows
end

# ==============================================================================
# 5. Plain-Text Base.show Formatting (no emojis, <= 80 columns)
# ==============================================================================

function _fmt_num(x::Real; digits::Int = 4)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    return string(round(Float64(x); digits))
end

function _print_table(io::IO, headers::Vector{String}, rows::Vector{Vector{String}})
    ncol = length(headers)
    widths = [length(h) for h in headers]
    for r in rows, j in 1:ncol
        widths[j] = max(widths[j], length(r[j]))
    end
    print(io, "  ", rpad(headers[1], widths[1]))
    for j in 2:ncol
        print(io, "  ", lpad(headers[j], widths[j]))
    end
    println(io)
    print(io, "  ", repeat("-", widths[1]))
    for j in 2:ncol
        print(io, "  ", repeat("-", widths[j]))
    end
    for r in rows
        println(io)
        print(io, "  ", rpad(r[1], widths[1]))
        for j in 2:ncol
            print(io, "  ", lpad(r[j], widths[j]))
        end
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", s::ResistanceSurface)
    ny, nx = size(s.resistance)
    fin = filter(isfinite, vec(s.resistance))
    n_bar = length(s.resistance) - length(fin)
    lo, hi = isempty(fin) ? (NaN, NaN) : extrema(fin)
    println(
        io, "ResistanceSurface (", ny, " x ", nx, " cells, ", n_bar,
        " barriers; dx=", _fmt_num(s.dx; digits = 3), ", dy=", _fmt_num(s.dy; digits = 3),
        ", crs=", s.crs === nothing ? "none" : s.crs, ")"
    )
    print(
        io, "  finite resistance range: [", _fmt_num(lo; digits = 3), ", ",
        _fmt_num(hi; digits = 3), "], orientation=",
        s.orientation === nothing ? "none" : string(":", s.orientation)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", cm::CurrentMap)
    ny, nx = size(cm.current)
    println(
        io, "CurrentMap (", ny, " x ", nx, ", ", length(cm.sources), " source -> ",
        length(cm.targets), " target cell(s))"
    )
    print(
        io, "  R_eff = ", _fmt_num(cm.effective_resistance), ", max current = ",
        _fmt_num(maximum(cm.current))
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", net::OpenResistanceNetwork)
    pnames = sort!(collect(keys(net.terminals)))
    print(
        io, "OpenResistanceNetwork(:", net.name, ", ", length(net.node_names),
        " nodes, ", div(nnz(net.conductance), 2), " edges, ports=", pnames, ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", pi::PatchImportance)
    println(
        io, "PatchImportance (", length(pi.patch_names), " patches; PC = ",
        _fmt_num(pi.pc; digits = 5), ")"
    )
    top = pi.ranking[1:min(8, length(pi.ranking))]
    rows = [
        [
            String(pi.patch_names[i]), _fmt_num(pi.areas[i]; digits = 2),
            _fmt_num(pi.dpc[i]; digits = 2), _fmt_num(pi.dpc_intra[i]; digits = 2),
            _fmt_num(pi.dpc_flux[i]; digits = 2), _fmt_num(pi.dpc_connector[i]; digits = 2),
        ]
            for i in top
    ]
    _print_table(io, ["patch", "area", "dPC%", "intra%", "flux%", "conn%"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::RiverNetwork)
    n_bar = count(
        k -> r.passability_up[k] < 1.0 || r.passability_down[k] < 1.0,
        eachindex(r.edges)
    )
    print(
        io, "RiverNetwork (", length(r.lengths), " reaches, ", length(r.edges),
        " edges, ", n_bar, " barriers, outlet=:", r.reach_names[r.outlet],
        ", total_length=", _fmt_num(sum(r.lengths); digits = 2), ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", bp::BarrierPriority)
    println(
        io, "BarrierPriority (mode=:", bp.mode, ", method=:", bp.method,
        ", baseline DCI=", _fmt_num(bp.baseline_dci; digits = 2), ", achieved DCI=",
        _fmt_num(bp.achieved_dci; digits = 2), ")"
    )
    top = bp.single_ranking[1:min(8, length(bp.single_ranking))]
    rows = [
        [
            String(bp.barrier_names[i]), _fmt_num(bp.costs[i]; digits = 2),
            _fmt_num(bp.marginal_gain[i]; digits = 2),
            bp.edge_indices[i] in bp.selected_barriers ? "yes" : "-",
        ] for i in top
    ]
    _print_table(io, ["barrier", "cost", "dDCI", "selected"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", lm::LandscapeMetricsResult)
    println(
        io, "LandscapeMetricsResult (PR=", lm.pr, ", patches=", lm.n_patches,
        ", cells=", lm.n_cells, ", dir=", lm.directions, ", unit=:", lm.area_unit, ")"
    )
    print(
        io, "  SHDI=", _fmt_num(lm.shdi; digits = 3), ", SIDI=",
        _fmt_num(lm.sidi; digits = 3),
        ", CONTAG=", _fmt_num(lm.contag; digits = 2), ", LPI=", _fmt_num(lm.lpi; digits = 2),
        ", ED=", _fmt_num(lm.ed; digits = 3), ", MESH=", _fmt_num(lm.mesh; digits = 3)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", cap::MetapopulationCapacity)
    println(
        io, "MetapopulationCapacity (", length(cap.patch_names),
        " patches; lambda_M = ", _fmt_num(cap.lambda_m; digits = 4), ")"
    )
    top = cap.ranking[1:min(6, length(cap.ranking))]
    rows = [
        [
            String(cap.patch_names[i]), _fmt_num(cap.eigenvector[i]; digits = 4),
            _fmt_num(cap.patch_contributions[i]; digits = 4),
        ] for i in top
    ]
    _print_table(io, ["patch", "v_i", "V_i"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::ISSFResult)
    println(
        io, "ISSFResult (strata=", fit.n_strata, ", obs=", fit.n_obs,
        "; converged=", fit.converged, ")"
    )
    println(
        io, "  logLik = ", _fmt_num(fit.loglik; digits = 3), ", null = ",
        _fmt_num(fit.null_loglik; digits = 3), ", AIC = ", _fmt_num(fit.aic; digits = 2),
        ", concordance = ", _fmt_num(fit.concordance; digits = 4)
    )
    rows = [
        [
            String(fit.cov_names[i]), _fmt_num(fit.coef[i]; digits = 4),
            _fmt_num(fit.se[i]; digits = 4), _fmt_num(fit.z_values[i]; digits = 2),
            _fmt_num(fit.p_values[i]; digits = 4),
        ] for i in eachindex(fit.coef)
    ]
    _print_table(io, ["covariate", "coef", "SE", "z", "p"], rows)
    return nothing
end
