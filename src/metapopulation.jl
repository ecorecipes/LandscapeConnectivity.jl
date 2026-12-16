# Spatially realistic metapopulations (Hanski 1994; Hanski & Ovaskainen 2000,
# Nature 404:755-758; Ovaskainen & Hanski 2001): landscape matrix M, metapopulation
# capacity λ_M, patch persistence values V_i = λ_M v_i^2, exact IFM fixed-point
# equilibrium p^*, persistence threshold λ_M > δ = e/c, and seeded stochastic IFM.

"""
    MetapopulationLandscape(areas, distances;
                            alpha, exponent=1.0, zeta_em=exponent, zeta_im=exponent,
                            self_colonization=false, patch_names=nothing)

Immutable spatially realistic metapopulation landscape (Hanski & Ovaskainen 2000, *Nature*
404:755–758).

Constructs the `n × n` landscape matrix

```math
M_{ij} = \\exp(-\\alpha d_{ij}) \\, A_i^{\\zeta_{\\mathrm{im}}} A_j^{\\zeta_{\\mathrm{em}}}
```

for `i ≠ j` (and `M_{ii} = 0` unless `self_colonization = true`), where `A_i > 0` are patch
areas, `d_{ij} ≥ 0` are inter-patch distances, `alpha > 0` is the inverse mean dispersal
distance, `zeta_em` scales emigration with source patch area, and `zeta_im` scales local
extinction resistance with focal patch area (default `exponent = 1.0`, making `M`
symmetric).
"""
struct MetapopulationLandscape
    areas::Vector{Float64}
    distances::Matrix{Float64}
    alpha::Float64
    zeta_em::Float64
    zeta_im::Float64
    self_colonization::Bool
    patch_names::Vector{Symbol}
    matrix::Matrix{Float64}

    function MetapopulationLandscape(
            areas::AbstractVector{<:Real},
            distances::AbstractMatrix{<:Real};
            alpha::Real,
            exponent::Real = 1.0,
            zeta_em::Real = exponent,
            zeta_im::Real = exponent,
            self_colonization::Bool = false,
            patch_names::Union{Nothing, AbstractVector} = nothing
        )
        n = length(areas)
        n >= 1 ||
            throw(GraphTopologyError("MetapopulationLandscape requires at least one patch"))
        A = Vector{Float64}(undef, n)
        for i in 1:n
            v = Float64(areas[i])
            (isfinite(v) && v > 0.0) ||
                throw(ArgumentError("patch area[$i] must be finite and positive, got $(areas[i])"))
            A[i] = v
        end
        size(distances) == (n, n) ||
            throw(GraphTopologyError("distances has size $(size(distances)), expected ($n, $n)"))
        D = Matrix{Float64}(undef, n, n)
        for j in 1:n, i in 1:n
            v = Float64(distances[i, j])
            (!isnan(v) && v >= 0.0) ||
                throw(ArgumentError("distances[$i, $j] must be nonnegative, got $(distances[i, j])"))
            D[i, j] = v
        end
        af = Float64(alpha)
        (isfinite(af) && af > 0.0) ||
            throw(ArgumentError("alpha must be finite and positive, got $alpha"))
        zem = Float64(zeta_em)
        zim = Float64(zeta_im)
        (isfinite(zem) && zem >= 0.0) ||
            throw(ArgumentError("zeta_em must be finite and nonnegative, got $zeta_em"))
        (isfinite(zim) && zim >= 0.0) ||
            throw(ArgumentError("zeta_im must be finite and nonnegative, got $zeta_im"))

        pnames = if patch_names === nothing
            Symbol[Symbol(:patch_, i) for i in 1:n]
        else
            length(patch_names) == n ||
                throw(GraphTopologyError("patch_names has length $(length(patch_names)), expected $n"))
            out = Symbol[Symbol(x) for x in patch_names]
            allunique(out) || throw(GraphTopologyError("patch_names must be distinct"))
            out
        end

        M = Matrix{Float64}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            if i == j && !self_colonization
                M[i, j] = 0.0
            else
                d = D[i, j]
                M[i, j] = isinf(d) ? 0.0 : exp(-af * d) * (A[i]^zim) * (A[j]^zem)
            end
        end
        return new(A, D, af, zem, zim, self_colonization, pnames, M)
    end
end

"""
    MetapopulationCapacity

Immutable spectral summary returned by [`metapopulation_capacity`](@ref).

Fields:
- `lambda_m::Float64`: metapopulation capacity `λ_M` (leading Perron–Frobenius eigenvalue
  of the landscape matrix `M`).
- `eigenvector::Vector{Float64}`: unit-`ℓ₂`-norm nonnegative dominant right eigenvector `v`.
- `left_eigenvector::Vector{Float64}`: nonnegative dominant left eigenvector `u` (equals
  `eigenvector` when `M` is symmetric).
- `patch_contributions::Vector{Float64}`: Hanski & Ovaskainen (2000) patch persistence
  values `V_i = λ_M * v_i^2` (generalised to `λ_M u_i v_i / (u' v)` when `M` is
  asymmetric), satisfying `∑ V_i == λ_M`.
- `patch_names::Vector{Symbol}`: patch labels.
- `ranking::Vector{Int}`: patch indices ordered by decreasing `patch_contributions`.
"""
struct MetapopulationCapacity
    lambda_m::Float64
    eigenvector::Vector{Float64}
    left_eigenvector::Vector{Float64}
    patch_contributions::Vector{Float64}
    patch_names::Vector{Symbol}
    ranking::Vector{Int}
end

function _dominant_perron(M::Matrix{Float64})
    n = size(M, 1)
    if n == 1
        lam = max(0.0, M[1, 1])
        v = Float64[1.0]
        return lam, v, copy(v)
    end
    if norm(M, Inf) == 0.0
        v = fill(1.0 / sqrt(Float64(n)), n)
        return 0.0, v, copy(v)
    end
    is_sym = norm(M - transpose(M), Inf) <= 1.0e-11 * max(1.0, norm(M, Inf))
    if is_sym
        Ms = 0.5 .* (M .+ transpose(M))
        F = eigen(Symmetric(Ms))
        idx = argmax(F.values)
        lam = max(0.0, Float64(F.values[idx]))
        v = Float64.(F.vectors[:, idx])
        if sum(v) < 0.0
            v .= .-v
        end
        @inbounds for i in eachindex(v)
            abs(v[i]) < 1.0e-13 && (v[i] = 0.0)
            v[i] < 0.0 && (v[i] = abs(v[i]))
        end
        nv = norm(v)
        nv > 0.0 && (v ./= nv)
        return lam, v, copy(v)
    else
        F = eigen(M)
        # Perron-Frobenius: dominant eigenvalue is real and maximal in modulus
        idx = argmax(real.(F.values))
        lam = max(0.0, Float64(real(F.values[idx])))
        v = Float64.(real.(F.vectors[:, idx]))
        if sum(v) < 0.0
            v .= .-v
        end
        @inbounds for i in eachindex(v)
            abs(v[i]) < 1.0e-13 && (v[i] = 0.0)
            v[i] < 0.0 && (v[i] = abs(v[i]))
        end
        nv = norm(v)
        nv > 0.0 && (v ./= nv)

        Ft = eigen(Matrix(transpose(M)))
        idx_l = argmax(real.(Ft.values))
        u = Float64.(real.(Ft.vectors[:, idx_l]))
        if sum(u) < 0.0
            u .= .-u
        end
        @inbounds for i in eachindex(u)
            abs(u[i]) < 1.0e-13 && (u[i] = 0.0)
            u[i] < 0.0 && (u[i] = abs(u[i]))
        end
        nu = norm(u)
        nu > 0.0 && (u ./= nu)
        return lam, v, u
    end
end

"""
    metapopulation_capacity(mp::MetapopulationLandscape) -> MetapopulationCapacity

Compute the **metapopulation capacity** `λ_M` (leading Perron–Frobenius eigenvalue of the
landscape matrix `M`), its dominant eigenvector `v`, and patch-level persistence
contributions `V_i = λ_M v_i^2` (Hanski & Ovaskainen 2000, *Nature* 404:755–758).
"""
function metapopulation_capacity(mp::MetapopulationLandscape)
    lam, v, u = _dominant_perron(mp.matrix)
    uv = dot(u, v)
    V = if uv > 1.0e-15
        Float64[lam * u[i] * v[i] / uv for i in eachindex(v)]
    else
        Float64[lam * v[i]^2 for i in eachindex(v)]
    end
    ranking = sortperm(V; rev = true)
    return MetapopulationCapacity(lam, v, u, V, copy(mp.patch_names), ranking)
end

"""
    patch_removal_capacity(mp::MetapopulationLandscape) -> Vector{Float64}

Compute the exact reduction `Δλ_{M, k} = λ_M - λ_M^{(-k)}` in metapopulation capacity
caused by removing each patch `k` individually.
"""
function patch_removal_capacity(mp::MetapopulationLandscape)
    n = length(mp.areas)
    lam0, _, _ = _dominant_perron(mp.matrix)
    drops = Vector{Float64}(undef, n)
    if n == 1
        drops[1] = lam0
        return drops
    end
    for k in 1:n
        keep = Int[i for i in 1:n if i != k]
        M_sub = mp.matrix[keep, keep]
        lam_k, _, _ = _dominant_perron(M_sub)
        drops[k] = max(0.0, lam0 - lam_k)
    end
    return drops
end

"""
    metapopulation_persists(mp::MetapopulationLandscape, delta::Real) -> Bool

Return `true` iff the Hanski & Ovaskainen (2000) persistence condition `λ_M > δ = e / c`
holds.
"""
function metapopulation_persists(mp::MetapopulationLandscape, delta::Real)
    d = Float64(delta)
    (isfinite(d) && d >= 0.0) ||
        throw(ArgumentError("delta = e / c must be finite and nonnegative, got $delta"))
    return metapopulation_capacity(mp).lambda_m > d
end

"""
    MetapopulationEquilibrium

Immutable fixed-point occupancy summary returned by [`ifm_equilibrium`](@ref).

Fields:
- `occupancy::Vector{Float64}`: equilibrium occupancy probabilities `p_i^* ∈ [0, 1]`.
- `weighted_occupancy::Float64`: area-weighted metapopulation occupancy
  `∑ A_i p_i^* / ∑ A_i`.
- `mean_occupancy::Float64`: unweighted mean patch occupancy `mean(p^*)`.
- `persists::Bool`: whether `λ_M > δ`.
- `lambda_m::Float64`: metapopulation capacity `λ_M`.
- `delta::Float64`: extinction-to-colonisation ratio `δ = e / c`.
- `residual::Float64`: maximum fixed-point residual `max_i |p_i^* - (M p^*)_i / (δ + (M p^*)_i)|`.
- `iterations::Int`: number of iterations performed.
- `converged::Bool`: whether `residual <= tol`.
"""
struct MetapopulationEquilibrium
    occupancy::Vector{Float64}
    weighted_occupancy::Float64
    mean_occupancy::Float64
    persists::Bool
    lambda_m::Float64
    delta::Float64
    residual::Float64
    iterations::Int
    converged::Bool
end

function _ifm_fixed_point_residual(M::Matrix{Float64}, p::Vector{Float64}, delta::Float64)
    mp = M * p
    rmax = 0.0
    @inbounds for i in eachindex(p)
        v = mp[i]
        rhs = (delta == 0.0 && v == 0.0) ? 0.0 : v / (delta + v)
        rmax = max(rmax, abs(p[i] - rhs))
    end
    return rmax
end

"""
    ifm_equilibrium(mp::MetapopulationLandscape, delta::Real;
                    tol=1e-12, maxiter=50_000) -> MetapopulationEquilibrium

Solve the spatially realistic metapopulation equilibrium equation (Hanski & Ovaskainen
2000; Ovaskainen & Hanski 2001):

```math
p_i^* = \\frac{\\sum_j M_{ij} p_j^*}{\\delta + \\sum_j M_{ij} p_j^*}, \\qquad \\delta = \\frac{e}{c}.
```

Returns `p^* = 0` immediately when `λ_M ≤ δ`, and computes the unique maximal nonnegative
fixed point via monotone fixed-point iteration with safeguarded Newton polishing when
`λ_M > δ`.
"""
function ifm_equilibrium(
        mp::MetapopulationLandscape, delta::Real;
        tol::Real = 1.0e-12, maxiter::Int = 50_000
    )
    d = Float64(delta)
    (isfinite(d) && d >= 0.0) ||
        throw(ArgumentError("delta must be finite and nonnegative, got $delta"))
    tf = Float64(tol)
    (isfinite(tf) && tf > 0.0) || throw(ArgumentError("tol must be positive, got $tol"))
    maxiter >= 1 || throw(ArgumentError("maxiter must be >= 1, got $maxiter"))

    n = length(mp.areas)
    M = mp.matrix
    cap = metapopulation_capacity(mp)
    lam = cap.lambda_m
    persists = lam > d

    if !persists
        p_zero = zeros(Float64, n)
        return MetapopulationEquilibrium(p_zero, 0.0, 0.0, false, lam, d, 0.0, 0, true)
    end
    if d == 0.0
        p_one = Float64[sum(view(M, i, :)) > 0.0 ? 1.0 : 0.0 for i in 1:n]
        res0 = _ifm_fixed_point_residual(M, p_one, 0.0)
        w_occ = dot(mp.areas, p_one) / sum(mp.areas)
        return MetapopulationEquilibrium(
            p_one, w_occ, mean(p_one), true, lam, d, res0, 1,
            res0 <= tf
        )
    end

    # Monotone Picard from p = 1 converges monotonically from above to the exact maximal
    # fixed point (Ovaskainen & Hanski 2001). Once close, apply safeguarded Newton steps.
    p = ones(Float64, n)
    p_next = Vector{Float64}(undef, n)
    mp_vec = Vector{Float64}(undef, n)
    iters = 0
    res = Inf

    for it in 1:maxiter
        iters = it
        mul!(mp_vec, M, p)
        diff_max = 0.0
        @inbounds for i in 1:n
            v = mp_vec[i]
            val = v / (d + v)
            diff_max = max(diff_max, abs(val - p[i]))
            p_next[i] = val
        end
        p .= p_next
        res = diff_max
        res <= tf && break

        # Safeguarded Newton polish on positive support every 25 iterations once near solution
        if it >= 25 && it % 25 == 0 && res < 1.0e-2
            mul!(mp_vec, M, p)
            F_vec = Vector{Float64}(undef, n)
            J = Matrix{Float64}(undef, n, n)
            @inbounds for i in 1:n
                denom = d + mp_vec[i]
                F_vec[i] = p[i] - mp_vec[i] / denom
                coef = d / (denom * denom)
                for j in 1:n
                    J[i, j] = (i == j ? 1.0 : 0.0) - coef * M[i, j]
                end
            end
            F_lu = lu(J; check = false)
            if issuccess(F_lu)
                step = F_lu \ F_vec
                cand = p .- step
                if all(x -> -1.0e-14 <= x <= 1.0 + 1.0e-14, cand)
                    cand_clamped = clamp.(cand, 0.0, 1.0)
                    res_cand = _ifm_fixed_point_residual(M, cand_clamped, d)
                    if res_cand < res && sum(cand_clamped) > 1.0e-12
                        p .= cand_clamped
                        res = res_cand
                        res <= tf && break
                    end
                end
            end
        end
    end

    final_res = _ifm_fixed_point_residual(M, p, d)
    conv = final_res <= tf
    conv ||
        @warn "ifm_equilibrium did not reach tolerance $tf within $maxiter iterations (residual=$final_res)"
    w_occ = dot(mp.areas, p) / sum(mp.areas)
    return MetapopulationEquilibrium(
        p, w_occ, mean(p), true, lam, d, final_res, iters,
        conv
    )
end

"""
    IFMSimulation

Immutable trajectory returned by [`simulate_ifm`](@ref).

Fields:
- `occupancy_history::BitMatrix`: `(steps + 1) × n` binary patch occupancy trajectory
  (row 1 is `t = 0`).
- `fraction_occupied::Vector{Float64}`: fraction of patches occupied at each step.
- `area_weighted_occupancy::Vector{Float64}`: area-weighted fraction occupied at each step.
- `extinct::Bool`: whether the metapopulation reached zero occupancy by the final step.
- `c::Float64`: colonisation rate parameter.
- `e::Float64`: extinction rate parameter.
"""
struct IFMSimulation
    occupancy_history::BitMatrix
    fraction_occupied::Vector{Float64}
    area_weighted_occupancy::Vector{Float64}
    extinct::Bool
    c::Float64
    e::Float64
end

"""
    simulate_ifm(mp::MetapopulationLandscape, c::Real, e::Real;
                 steps=100, initial=nothing, rescue=false,
                 rng=Xoshiro(1)) -> IFMSimulation

Simulate the stochastic discrete-time Incidence Function Model (Hanski 1994) on `mp` using
seeded `rng`.

At each step `t`:
- Patch connectivity is `S_i = ∑_j exp(-α d_{ij}) A_j^{ζ_em} x_j` (excluding `j = i` unless
  `mp.self_colonization` is `true`).
- Colonisation probability of an empty patch is `P_col,i = 1 - exp(-c S_i)`.
- Extinction probability of an occupied patch is `P_ext,i = 1 - exp(-e / A_i^{ζ_im})`,
  optionally multiplied by `(1 - P_col,i)` when `rescue = true`.
"""
function simulate_ifm(
        mp::MetapopulationLandscape, c::Real, e::Real;
        steps::Integer = 100,
        initial::Union{Nothing, AbstractVector{Bool}} = nothing,
        rescue::Bool = false,
        rng::AbstractRNG = Xoshiro(1)
    )
    cf = Float64(c)
    ef = Float64(e)
    (isfinite(cf) && cf >= 0.0) ||
        throw(ArgumentError("colonisation rate c must be finite and nonnegative, got $c"))
    (isfinite(ef) && ef >= 0.0) ||
        throw(ArgumentError("extinction rate e must be finite and nonnegative, got $e"))
    T = Int(steps)
    T >= 1 || throw(ArgumentError("steps must be >= 1, got $steps"))

    n = length(mp.areas)
    state = if initial === nothing
        trues(n)
    else
        length(initial) == n ||
            throw(ArgumentError("initial occupancy length $(length(initial)) != $n patches"))
        BitVector(initial)
    end

    # Precompute kernel K[i, j] = exp(-alpha * d_ij) * A_j^zeta_em
    K = Matrix{Float64}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        if i == j && !mp.self_colonization
            K[i, j] = 0.0
        else
            d = mp.distances[i, j]
            K[i, j] = isinf(d) ? 0.0 : exp(-mp.alpha * d) * (mp.areas[j]^mp.zeta_em)
        end
    end
    ext_base = Float64[1.0 - exp(-ef / (mp.areas[i]^mp.zeta_im)) for i in 1:n]
    total_area = sum(mp.areas)

    hist = BitMatrix(undef, T + 1, n)
    frac_occ = Vector{Float64}(undef, T + 1)
    area_occ = Vector{Float64}(undef, T + 1)

    cur = copy(state)
    nxt = BitVector(undef, n)
    hist[1, :] .= cur
    frac_occ[1] = count(cur) / n
    area_occ[1] = sum(mp.areas[i] for i in 1:n if cur[i]; init = 0.0) / total_area

    for t in 1:T
        @inbounds for i in 1:n
            S_i = 0.0
            for j in 1:n
                cur[j] && (S_i += K[i, j])
            end
            p_col = 1.0 - exp(-cf * S_i)
            u = rand(rng)
            if cur[i]
                p_ext = rescue ? ext_base[i] * (1.0 - p_col) : ext_base[i]
                nxt[i] = u >= p_ext
            else
                nxt[i] = u < p_col
            end
        end
        cur .= nxt
        hist[t + 1, :] .= cur
        frac_occ[t + 1] = count(cur) / n
        area_occ[t + 1] = sum(mp.areas[i] for i in 1:n if cur[i]; init = 0.0) / total_area
    end

    return IFMSimulation(hist, frac_occ, area_occ, count(cur) == 0, cf, ef)
end

# ------------------------------------------------------------------------------
# Loreau & de Mazancourt (2008) Synchrony, Portfolio Spatial Insurance &
# Dispersal Rescue-Window Diagnostics
# ------------------------------------------------------------------------------

function _orient_patch_matrix(X::AbstractMatrix{<:Real}, dims::Int)
    dims in (1, 2) || throw(ArgumentError("dims must be 1 (time × patches) or 2 (patches × time), got $dims"))
    M = dims == 1 ? Matrix{Float64}(X) : Matrix{Float64}(transpose(X))
    T, n = size(M)
    T >= 2 || throw(ArgumentError("need at least 2 time steps to compute temporal variance, got $T"))
    n >= 1 || throw(ArgumentError("need at least 1 patch/species column, got $n"))
    all(isfinite, M) || throw(ArgumentError("trajectory matrix X must contain only finite values"))
    return M
end

function _apply_patch_weights(M::Matrix{Float64}, weights)
    weights === nothing && return M
    n = size(M, 2)
    length(weights) == n ||
        throw(DimensionMismatch("weights length ($(length(weights))) must match number of patches ($n)"))
    w = Float64[Float64(x) for x in weights]
    all(x -> isfinite(x) && x >= 0.0, w) ||
        throw(ArgumentError("weights must be finite and nonnegative"))
    any(>(0.0), w) || throw(ArgumentError("at least one weight must be positive"))
    out = similar(M)
    @inbounds for j in 1:n
        wj = w[j]
        for t in axes(M, 1)
            out[t, j] = wj * M[t, j]
        end
    end
    return out
end

"""
    loreau_synchrony(X::AbstractMatrix{<:Real}; dims::Int = 1, weights = nothing) -> Float64

Compute the Loreau & de Mazancourt (2008, *Am. Nat.* 172:E48–E66) community/metapopulation
synchrony index

```math
\\varphi = \\frac{\\sigma_T^2}{\\left(\\sum_{i=1}^{n} \\sigma_i\\right)^2} \\in [0, 1],
```

where ``X_T(t) = \\sum_i w_i X_i(t)`` is the aggregate (regional/community) trajectory,
``\\sigma_T^2 = \\operatorname{Var}(X_T)``, and ``\\sigma_i = \\sqrt{\\operatorname{Var}(w_i X_i)}``.

By default (`dims = 1`), rows of `X` are time steps (`T ≥ 2`) and columns are patches or
species (`n ≥ 1`); pass `dims = 2` if rows are patches and columns are time steps.

- `φ = 1.0` indicates perfect in-phase synchrony across patches.
- `φ = 0.0` indicates complete compensatory anti-phase asynchrony (`σ_T = 0`).
- For `n` independent equal-variance patches, `𝔼[φ] ≈ 1 / n`.
- Returns `NaN` when all patches are temporally constant (`∑ σ_i == 0`).
"""
function loreau_synchrony(
        X::AbstractMatrix{<:Real};
        dims::Int = 1,
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    M = _apply_patch_weights(_orient_patch_matrix(X, dims), weights)
    T, n = size(M)
    agg = Vector{Float64}(undef, T)
    @inbounds for t in 1:T
        s = 0.0
        for j in 1:n
            s += M[t, j]
        end
        agg[t] = s
    end
    var_tot = var(agg)
    sum_sd = 0.0
    for j in 1:n
        vj = var(view(M, :, j))
        sum_sd += sqrt(max(0.0, vj))
    end
    denom = sum_sd * sum_sd
    denom > 0.0 || return NaN
    return clamp(var_tot / denom, 0.0, 1.0)
end

"""
    SpatialInsuranceResult

Immutable spatial portfolio insurance summary returned by [`spatial_insurance_index`](@ref)
(Loreau & de Mazancourt 2008; Wang & Loreau 2014).

Fields:
- `synchrony::Float64`: Loreau synchrony ``\\varphi = \\sigma_T^2 / (\\sum_i \\sigma_i)^2 \\in [0, 1]``.
- `cv_buffering_ratio::Float64`: spatial portfolio CV buffering ratio
  `mean_local_cv / aggregate_cv`, satisfying the exact Wang–Loreau identity
  ``\\mathrm{CV}_\\alpha / \\mathrm{CV}_\\gamma = 1 / \\sqrt{\\varphi}`` whenever aggregate
  mean and variability are positive.
- `mean_local_cv::Float64`: biomass-weighted mean local coefficient of variation
  ``\\mathrm{CV}_\\alpha = \\sum_i (\\mu_i / \\mu_T) \\mathrm{CV}_i = (\\sum_i \\sigma_i) / \\mu_T``.
- `unweighted_local_cv::Float64`: unweighted arithmetic mean of finite local patch CVs
  ``\\sigma_i / \\mu_i``.
- `unweighted_buffering_ratio::Float64`: `unweighted_local_cv / aggregate_cv`.
- `aggregate_cv::Float64`: regional/metapopulation coefficient of variation
  ``\\mathrm{CV}_\\gamma = \\sigma_T / \\mu_T``.
- `aggregate_mean::Float64`: temporal mean of the aggregate trajectory ``\\mu_T``.
- `aggregate_std::Float64`: temporal standard deviation of the aggregate trajectory ``\\sigma_T``.
- `local_means::Vector{Float64}`: per-patch temporal means ``\\mu_i``.
- `local_stds::Vector{Float64}`: per-patch temporal standard deviations ``\\sigma_i``.
- `local_cvs::Vector{Float64}`: per-patch coefficients of variation ``\\sigma_i / \\mu_i``
  (`NaN` where ``\\mu_i \\le 0``).
- `n_patches::Int`: number of patches/species.
- `n_steps::Int`: number of time steps.
"""
struct SpatialInsuranceResult
    synchrony::Float64
    cv_buffering_ratio::Float64
    mean_local_cv::Float64
    unweighted_local_cv::Float64
    unweighted_buffering_ratio::Float64
    aggregate_cv::Float64
    aggregate_mean::Float64
    aggregate_std::Float64
    local_means::Vector{Float64}
    local_stds::Vector{Float64}
    local_cvs::Vector{Float64}
    n_patches::Int
    n_steps::Int
end

"""
    spatial_insurance_index(X::AbstractMatrix{<:Real};
                            dims::Int = 1, weights = nothing) -> SpatialInsuranceResult

Evaluate Loreau & de Mazancourt (2008) / Wang & Loreau (2014) spatial portfolio insurance
diagnostics on a patch-by-time abundance/biomass matrix `X` (`dims = 1`: `T × n` time by
patches; `dims = 2`: `n × T` patches by time).

Computes Loreau synchrony ``\\varphi = \\sigma_T^2 / (\\sum_i \\sigma_i)^2``, regional
coefficient of variation ``\\mathrm{CV}_\\gamma = \\sigma_T / \\mu_T``, biomass-weighted
local CV ``\\mathrm{CV}_\\alpha = (\\sum_i \\sigma_i) / \\mu_T``, and the portfolio
buffering ratio `cv_buffering_ratio = mean_local_cv / aggregate_cv` (identically equal to
`1 / sqrt(synchrony)` for positive-mean series).
"""
function spatial_insurance_index(
        X::AbstractMatrix{<:Real};
        dims::Int = 1,
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    M = _apply_patch_weights(_orient_patch_matrix(X, dims), weights)
    T, n = size(M)
    agg = Vector{Float64}(undef, T)
    @inbounds for t in 1:T
        s = 0.0
        for j in 1:n
            s += M[t, j]
        end
        agg[t] = s
    end

    agg_mean = mean(agg)
    agg_var = max(0.0, var(agg))
    agg_std = sqrt(agg_var)

    local_means = Vector{Float64}(undef, n)
    local_stds = Vector{Float64}(undef, n)
    local_cvs = Vector{Float64}(undef, n)
    sum_sd = 0.0
    cv_sum = 0.0
    cv_cnt = 0
    for j in 1:n
        col = view(M, :, j)
        μj = mean(col)
        sj = sqrt(max(0.0, var(col)))
        local_means[j] = μj
        local_stds[j] = sj
        sum_sd += sj
        if μj > 0.0
            cvj = sj / μj
            local_cvs[j] = cvj
            cv_sum += cvj
            cv_cnt += 1
        else
            local_cvs[j] = NaN
        end
    end

    denom = sum_sd * sum_sd
    phi = denom > 0.0 ? clamp(agg_var / denom, 0.0, 1.0) : NaN
    agg_cv = agg_mean > 0.0 ? (agg_std / agg_mean) : NaN
    w_local_cv = agg_mean > 0.0 ? (sum_sd / agg_mean) : NaN
    u_local_cv = cv_cnt > 0 ? (cv_sum / cv_cnt) : NaN

    cv_buf = if isfinite(w_local_cv) && isfinite(agg_cv) && agg_cv > 0.0
        w_local_cv / agg_cv
    elseif isfinite(w_local_cv) && w_local_cv > 0.0 && agg_cv == 0.0
        Inf
    else
        NaN
    end
    u_buf = if isfinite(u_local_cv) && isfinite(agg_cv) && agg_cv > 0.0
        u_local_cv / agg_cv
    elseif isfinite(u_local_cv) && u_local_cv > 0.0 && agg_cv == 0.0
        Inf
    else
        NaN
    end

    return SpatialInsuranceResult(
        phi, cv_buf, w_local_cv, u_local_cv, u_buf, agg_cv,
        agg_mean, agg_std, local_means, local_stds, local_cvs, n, T
    )
end

"""
    DispersalRescueWindow

Immutable summary of a dispersal-rate sweep returned by [`dispersal_rescue_window`](@ref),
identifying the intermediate-dispersal regime where Loreau spatial insurance rescues
metapopulation persistence before excessive dispersal re-synchronises patches.

Fields:
- `d_grid::Vector{Float64}`: sorted dispersal rates evaluated.
- `mean_abundance::Vector{Float64}`: mean patch abundance/biomass at each dispersal rate.
- `min_abundance::Vector{Float64}`: minimum observed patch abundance/biomass at each rate.
- `synchrony::Vector{Float64}`: Loreau synchrony ``\\varphi(d)`` at each rate.
- `cv_buffering_ratio::Vector{Float64}`: spatial insurance CV buffering ratio at each rate.
- `aggregate_cv::Vector{Float64}`: regional CV at each rate.
- `mean_local_cv::Vector{Float64}`: biomass-weighted local CV at each rate.
- `persisted::BitVector`: `true` where `mean_abundance[k] >= persistence_threshold`.
- `rescue_indices::Vector{Int}`: indices of the primary contiguous persisting rescue window
  containing `d_optimal_abundance`.
- `d_min::Float64`: lower bound of the rescue window (`NaN` if no rate persists).
- `d_max::Float64`: upper bound of the rescue window (`NaN` if no rate persists).
- `d_optimal_abundance::Float64`: dispersal rate maximising `mean_abundance` (`NaN` if none
  persists).
- `d_optimal_buffering::Float64`: persisting dispersal rate maximising `cv_buffering_ratio`
  (`NaN` if none).
- `peak_abundance::Float64`: maximum `mean_abundance` across `d_grid`.
- `peak_buffering_ratio::Float64`: maximum finite `cv_buffering_ratio` inside the persisting
  regime (`NaN` if none).
- `low_dispersal_collapse::Bool`: `true` if the lowest dispersal rate `d_grid[1]` fails to
  persist while a higher dispersal rate persists.
- `high_dispersal_collapse::Bool`: `true` if the highest dispersal rate `d_grid[end]` fails
  to persist while a lower dispersal rate persists (dispersal-induced synchronisation collapse).
- `is_bounded_window::Bool`: `low_dispersal_collapse && high_dispersal_collapse`, confirming
  a bounded intermediate-dispersal rescue window.
- `persistence_threshold::Float64`: abundance threshold used to classify persistence.
"""
struct DispersalRescueWindow
    d_grid::Vector{Float64}
    mean_abundance::Vector{Float64}
    min_abundance::Vector{Float64}
    synchrony::Vector{Float64}
    cv_buffering_ratio::Vector{Float64}
    aggregate_cv::Vector{Float64}
    mean_local_cv::Vector{Float64}
    persisted::BitVector
    rescue_indices::Vector{Int}
    d_min::Float64
    d_max::Float64
    d_optimal_abundance::Float64
    d_optimal_buffering::Float64
    peak_abundance::Float64
    peak_buffering_ratio::Float64
    low_dispersal_collapse::Bool
    high_dispersal_collapse::Bool
    is_bounded_window::Bool
    persistence_threshold::Float64
end

function _eval_rescue_point(
        res,
        dims::Int,
        weights::Union{Nothing, AbstractVector{<:Real}}
    )
    if res isa AbstractMatrix{<:Real}
        M = _orient_patch_matrix(res, dims)
        ins = spatial_insurance_index(M; dims = 1, weights = weights)
        return mean(M), minimum(M), ins.synchrony, ins.cv_buffering_ratio,
            ins.aggregate_cv, ins.mean_local_cv
    elseif res isa NamedTuple
        if haskey(res, :trajectory) && res.trajectory isa AbstractMatrix{<:Real}
            M = _orient_patch_matrix(res.trajectory, dims)
            ins = spatial_insurance_index(M; dims = 1, weights = weights)
            ma = haskey(res, :mean_abundance) ? Float64(res.mean_abundance) : mean(M)
            mn = haskey(res, :min_abundance) ? Float64(res.min_abundance) : minimum(M)
            return ma, mn, ins.synchrony, ins.cv_buffering_ratio,
                ins.aggregate_cv, ins.mean_local_cv
        else
            ma = if haskey(res, :mean_abundance)
                Float64(res.mean_abundance)
            elseif haskey(res, :biomass)
                Float64(res.biomass)
            else
                throw(
                    ArgumentError(
                        "sim_fn NamedTuple output must provide `:trajectory`, `:mean_abundance`, or `:biomass`"
                    )
                )
            end
            mn = haskey(res, :min_abundance) ? Float64(res.min_abundance) : ma
            phi = haskey(res, :synchrony) ? Float64(res.synchrony) : NaN
            buf = if haskey(res, :cv_buffering_ratio)
                Float64(res.cv_buffering_ratio)
            elseif haskey(res, :insurance_ratio)
                Float64(res.insurance_ratio)
            elseif isfinite(phi) && phi > 0.0
                1.0 / sqrt(phi)
            else
                NaN
            end
            acv = haskey(res, :aggregate_cv) ? Float64(res.aggregate_cv) : NaN
            lcv = haskey(res, :mean_local_cv) ? Float64(res.mean_local_cv) : NaN
            return ma, mn, phi, buf, acv, lcv
        end
    else
        throw(
            ArgumentError(
                "sim_fn(d) must return an AbstractMatrix{<:Real} or NamedTuple, got $(typeof(res))"
            )
        )
    end
end

"""
    dispersal_rescue_window(sim_fn, d_grid::AbstractVector{<:Real};
                            persistence_threshold::Real = 1.0e-3,
                            dims::Int = 1, weights = nothing) -> DispersalRescueWindow

Sweep dispersal rates `d ∈ d_grid` through a metacommunity simulator `sim_fn(d)` to diagnose
the Loreau spatial-insurance rescue window `[d_min, d_max]` — the bounded intermediate
dispersal regime where asynchronous source–sink rescue prevents Allee/stochastic collapse
before excessive dispersal re-synchronises patches (`φ → 1`) and collapses persistence.

`sim_fn(d)` may return either:
- a patch-by-time abundance matrix `X` (`dims = 1`: `T × n`; `dims = 2`: `n × T`), from
  which [`spatial_insurance_index`](@ref) and mean/minimum abundance are computed; or
- a `NamedTuple` containing `:trajectory` (a matrix) or precomputed summary fields
  (`:mean_abundance` or `:biomass`, plus optional `:min_abundance`, `:synchrony`,
  `:cv_buffering_ratio`, `:aggregate_cv`, `:mean_local_cv`).
"""
function dispersal_rescue_window(
        sim_fn,
        d_grid::AbstractVector{<:Real};
        persistence_threshold::Real = 1.0e-3,
        dims::Int = 1,
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    isempty(d_grid) && throw(ArgumentError("d_grid must be non-empty"))
    ds = sort!(Float64[Float64(d) for d in d_grid])
    all(x -> isfinite(x) && x >= 0.0, ds) ||
        throw(ArgumentError("d_grid entries must be finite and nonnegative"))
    thr = Float64(persistence_threshold)
    (isfinite(thr) && thr >= 0.0) ||
        throw(ArgumentError("persistence_threshold must be finite and nonnegative, got $persistence_threshold"))

    K = length(ds)
    mean_ab = Vector{Float64}(undef, K)
    min_ab = Vector{Float64}(undef, K)
    syncs = Vector{Float64}(undef, K)
    bufs = Vector{Float64}(undef, K)
    agg_cvs = Vector{Float64}(undef, K)
    loc_cvs = Vector{Float64}(undef, K)
    pers = BitVector(undef, K)

    for k in 1:K
        ma, mn, phi, buf, acv, lcv = _eval_rescue_point(sim_fn(ds[k]), dims, weights)
        mean_ab[k] = ma
        min_ab[k] = mn
        syncs[k] = phi
        bufs[k] = buf
        agg_cvs[k] = acv
        loc_cvs[k] = lcv
        pers[k] = isfinite(ma) && ma >= thr
    end

    peak_ab = maximum(mean_ab)
    any_pers = any(pers)
    if !any_pers
        return DispersalRescueWindow(
            ds, mean_ab, min_ab, syncs, bufs, agg_cvs, loc_cvs, pers,
            Int[], NaN, NaN, NaN, NaN, peak_ab, NaN,
            false, false, false, thr
        )
    end

    # Find optimal persisting dispersal rate by mean abundance, then expand contiguous window
    best_ab_idx = 0
    best_ab_val = -Inf
    for k in 1:K
        if pers[k] && mean_ab[k] > best_ab_val
            best_ab_val = mean_ab[k]
            best_ab_idx = k
        end
    end
    lo = best_ab_idx
    while lo > 1 && pers[lo - 1]
        lo -= 1
    end
    hi = best_ab_idx
    while hi < K && pers[hi + 1]
        hi += 1
    end
    win_idx = collect(lo:hi)

    best_buf_idx = 0
    best_buf_val = -Inf
    for k in 1:K
        if pers[k] && isfinite(bufs[k]) && bufs[k] > best_buf_val
            best_buf_val = bufs[k]
            best_buf_idx = k
        end
    end
    d_opt_buf = best_buf_idx > 0 ? ds[best_buf_idx] : NaN
    peak_buf = best_buf_idx > 0 ? best_buf_val : NaN

    low_col = !pers[1]
    high_col = !pers[K]
    return DispersalRescueWindow(
        ds, mean_ab, min_ab, syncs, bufs, agg_cvs, loc_cvs, pers,
        win_idx, ds[lo], ds[hi], ds[best_ab_idx], d_opt_buf,
        peak_ab, peak_buf, low_col, high_col, low_col && high_col, thr
    )
end
