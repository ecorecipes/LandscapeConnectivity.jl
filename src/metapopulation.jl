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

    function MetapopulationLandscape(areas::AbstractVector{<:Real},
                                     distances::AbstractMatrix{<:Real};
                                     alpha::Real,
                                     exponent::Real=1.0,
                                     zeta_em::Real=exponent,
                                     zeta_im::Real=exponent,
                                     self_colonization::Bool=false,
                                     patch_names::Union{Nothing,AbstractVector}=nothing)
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
    is_sym = norm(M - transpose(M), Inf) <= 1e-11 * max(1.0, norm(M, Inf))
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
            abs(v[i]) < 1e-13 && (v[i] = 0.0)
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
            abs(v[i]) < 1e-13 && (v[i] = 0.0)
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
            abs(u[i]) < 1e-13 && (u[i] = 0.0)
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
    V = if uv > 1e-15
        Float64[lam * u[i] * v[i] / uv for i in eachindex(v)]
    else
        Float64[lam * v[i]^2 for i in eachindex(v)]
    end
    ranking = sortperm(V; rev=true)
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
function ifm_equilibrium(mp::MetapopulationLandscape, delta::Real;
                         tol::Real=1e-12, maxiter::Int=50_000)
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
        return MetapopulationEquilibrium(p_one, w_occ, mean(p_one), true, lam, d, res0, 1,
                                         res0 <= tf)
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
        if it >= 25 && it % 25 == 0 && res < 1e-2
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
            F_lu = lu(J; check=false)
            if issuccess(F_lu)
                step = F_lu \ F_vec
                cand = p .- step
                if all(x -> -1e-14 <= x <= 1.0 + 1e-14, cand)
                    cand_clamped = clamp.(cand, 0.0, 1.0)
                    res_cand = _ifm_fixed_point_residual(M, cand_clamped, d)
                    if res_cand < res && sum(cand_clamped) > 1e-12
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
    return MetapopulationEquilibrium(p, w_occ, mean(p), true, lam, d, final_res, iters,
                                     conv)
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
function simulate_ifm(mp::MetapopulationLandscape, c::Real, e::Real;
                      steps::Integer=100,
                      initial::Union{Nothing,AbstractVector{Bool}}=nothing,
                      rescue::Bool=false,
                      rng::AbstractRNG=Xoshiro(1))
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
    area_occ[1] = sum(mp.areas[i] for i in 1:n if cur[i]; init=0.0) / total_area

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
        area_occ[t + 1] = sum(mp.areas[i] for i in 1:n if cur[i]; init=0.0) / total_area
    end

    return IFMSimulation(hist, frac_occ, area_occ, count(cur) == 0, cf, ef)
end
