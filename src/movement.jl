# Integrated Step-Selection Functions (iSSF; Forester et al. 2009; Avgar et al. 2016,
# Methods in Ecology & Evolution 7:619-630; Avgar et al. 2017 RSS) and biased/correlated
# random-walk movement simulation on ResistanceSurface.

"""
    StepData(stratum_id, used, covariates; cov_names=nothing)

Immutable matched case–control step dataset for integrated Step-Selection Function
([`fit_issf`](@ref)) estimation.

Fields:
- `stratum_id::Vector{Int}`: integer step-stratum identifier per row (length `N`). Each
  stratum must contain exactly one observed (`used == true`) step and at least one
  available (`used == false`) random step.
- `used::BitVector`: `true` for the observed step, `false` for available control steps.
- `covariates::Matrix{Float64}`: `N × p` finite design matrix of habitat and movement
  covariates (for example habitat quality, step length, log step length, cosine turning
  angle).
- `cov_names::Vector{Symbol}`: distinct covariate labels (length `p`).
"""
struct StepData
    stratum_id::Vector{Int}
    used::BitVector
    covariates::Matrix{Float64}
    cov_names::Vector{Symbol}

    function StepData(stratum_id::AbstractVector{<:Integer},
                      used::AbstractVector{Bool},
                      covariates::AbstractMatrix{<:Real};
                      cov_names::Union{Nothing,AbstractVector}=nothing)
        N = length(stratum_id)
        N >= 2 || throw(MovementModelError("StepData requires at least 2 rows"))
        length(used) == N ||
            throw(MovementModelError("used length $(length(used)) != stratum_id length $N"))
        Nr, p = size(covariates)
        Nr == N ||
            throw(MovementModelError("covariates has $Nr rows, expected $N"))
        p >= 1 || throw(MovementModelError("covariates must have at least 1 column"))

        sids = Int[Int(s) for s in stratum_id]
        ub = BitVector(used)
        X = Matrix{Float64}(undef, N, p)
        @inbounds for idx in eachindex(X)
            v = Float64(covariates[idx])
            isfinite(v) ||
                throw(MovementModelError("covariates contains non-finite value $v"))
            X[idx] = v
        end

        cnames = if cov_names === nothing
            Symbol[Symbol(:x_, j) for j in 1:p]
        else
            length(cov_names) == p ||
                throw(MovementModelError("cov_names has length $(length(cov_names)), expected $p"))
            out = Symbol[Symbol(x) for x in cov_names]
            allunique(out) || throw(MovementModelError("cov_names must be distinct"))
            out
        end

        # Validate matched case-control structure per stratum (1 used + >= 1 available)
        counts_tot = Dict{Int,Int}()
        counts_used = Dict{Int,Int}()
        for i in 1:N
            s = sids[i]
            counts_tot[s] = get(counts_tot, s, 0) + 1
            if ub[i]
                counts_used[s] = get(counts_used, s, 0) + 1
            end
        end
        for (s, tot) in counts_tot
            u = get(counts_used, s, 0)
            u == 1 ||
                throw(MovementModelError("stratum $s has $u used steps; matched iSSF requires exactly 1 used step per stratum"))
            tot >= 2 ||
                throw(MovementModelError("stratum $s has only $tot row(s); at least 1 available step is required"))
        end

        return new(sids, ub, X, cnames)
    end
end

"""
    ISSFResult

Immutable fitted conditional logistic regression result returned by [`fit_issf`](@ref),
implementing `Tables.jl` row access and `EcologicalInterfaces.parameter_draws`.

Fields:
- `coef::Vector{Float64}`: maximum conditional likelihood estimates `β̂`.
- `se::Vector{Float64}`: asymptotic standard errors from the exact observed Fisher Hessian.
- `vcov::Matrix{Float64}`: inverse observed Fisher information matrix `I(β̂)^{-1}`.
- `z_values::Vector{Float64}`: Wald `z`-statistics `β̂_j / SE_j`.
- `p_values::Vector{Float64}`: two-sided Wald `p`-values `erfc(|z_j| / √2)`.
- `cov_names::Vector{Symbol}`: covariate labels.
- `loglik::Float64`: conditional log-likelihood at `β̂`.
- `null_loglik::Float64`: null conditional log-likelihood at `β = 0`.
- `aic::Float64`: Akaike Information Criterion `-2 * loglik + 2 * p`.
- `concordance::Float64`: matched-stratum concordance statistic (matching `survival::clogit`).
- `n_strata::Int`: number of matched case–control strata.
- `n_obs::Int`: total number of rows (used + available steps).
- `ridge::Float64`: L2 regularisation penalty used during fitting (`0.0` for exact MLE).
- `converged::Bool`: whether the optimiser converged.
"""
struct ISSFResult
    coef::Vector{Float64}
    se::Vector{Float64}
    vcov::Matrix{Float64}
    z_values::Vector{Float64}
    p_values::Vector{Float64}
    cov_names::Vector{Symbol}
    loglik::Float64
    null_loglik::Float64
    aic::Float64
    concordance::Float64
    n_strata::Int
    n_obs::Int
    ridge::Float64
    converged::Bool
end

# Zero-Core.Box callable struct for ForwardDiff + Optim conditional logistic NLL
struct _ISSFNLL
    X::Matrix{Float64}
    strata_rows::Vector{Vector{Int}}
    used_row::Vector{Int}
    ridge::Float64
end

function (obj::_ISSFNLL)(beta::AbstractVector{T}) where {T}
    X = obj.X
    p = length(beta)
    nll = zero(T)
    for t in eachindex(obj.strata_rows)
        rows = obj.strata_rows[t]
        u_row = obj.used_row[t]
        m = length(rows)
        etas = Vector{T}(undef, m)
        eta_u = zero(T)
        @inbounds for k in 1:m
            r = rows[k]
            s = zero(T)
            for j in 1:p
                s += X[r, j] * beta[j]
            end
            etas[k] = s
            r == u_row && (eta_u = s)
        end
        nll += logsumexp(etas) - eta_u
    end
    if obj.ridge > 0.0
        pen = zero(T)
        for j in 1:p
            pen += beta[j] * beta[j]
        end
        nll += 0.5 * obj.ridge * pen
    end
    return nll
end

function _issf_grad!(G::Vector{Float64}, beta::Vector{Float64}, obj::_ISSFNLL)
    ForwardDiff.gradient!(G, obj, beta)
    return G
end

function _issf_hess!(H::Matrix{Float64}, beta::Vector{Float64}, obj::_ISSFNLL)
    ForwardDiff.hessian!(H, obj, beta)
    return H
end

function _build_strata_index(data::StepData)
    by_s = Dict{Int,Vector{Int}}()
    order = Int[]
    for (i, s) in enumerate(data.stratum_id)
        if !haskey(by_s, s)
            by_s[s] = Int[]
            push!(order, s)
        end
        push!(by_s[s], i)
    end
    strata_rows = Vector{Vector{Int}}(undef, length(order))
    used_row = Vector{Int}(undef, length(order))
    for (t, s) in enumerate(order)
        rows = by_s[s]
        strata_rows[t] = rows
        u_idx = 0
        for r in rows
            if data.used[r]
                u_idx = r
                break
            end
        end
        used_row[t] = u_idx
    end
    return strata_rows, used_row
end

"""
    fit_issf(data::StepData; ridge=0.0, tol=1e-10, maxiter=500) -> ISSFResult

Fit an **integrated Step-Selection Function** (Avgar et al. 2016; Forester et al. 2009) by
maximising the exact matched conditional logistic log-likelihood:

```math
\\ell(\\beta) = \\sum_{t=1}^{T} \\left(\\eta_{t,1} - \\log \\sum_{k \\in S_t} e^{\\eta_{t,k}}\\right),
\\qquad \\eta_{t,k} = x_{t,k}^\\top \\beta.
```

Exact gradients and observed Fisher Hessians are evaluated with `ForwardDiff` and optimised
via `Optim.NewtonTrustRegion` (with `LBFGS` fallback), yielding exact asymptotic standard
errors matching R `survival::clogit` (`method = "exact"`).
"""
function fit_issf(data::StepData;
                  ridge::Real=0.0,
                  tol::Real=1e-10,
                  maxiter::Int=500)
    lam = Float64(ridge)
    (isfinite(lam) && lam >= 0.0) ||
        throw(ArgumentError("ridge must be finite and nonnegative, got $ridge"))
    tf = Float64(tol)
    (isfinite(tf) && tf > 0.0) || throw(ArgumentError("tol must be positive, got $tol"))
    maxiter >= 1 || throw(ArgumentError("maxiter must be >= 1, got $maxiter"))

    strata_rows, used_row = _build_strata_index(data)
    p = size(data.covariates, 2)
    obj = _ISSFNLL(data.covariates, strata_rows, used_row, lam)

    beta0 = zeros(Float64, p)
    fg! = (G, b) -> _issf_grad!(G, b, obj)
    fh! = (H, b) -> _issf_hess!(H, b, obj)
    td = Optim.TwiceDifferentiable(obj, fg!, fh!, beta0)
    opts = Optim.Options(; g_tol=tf, iterations=maxiter)
    res = Optim.optimize(td, beta0, Optim.NewtonTrustRegion(), opts)
    beta_hat = Vector{Float64}(Optim.minimizer(res))
    conv = Optim.converged(res)

    if !conv
        res2 = Optim.optimize(obj, fg!, beta_hat, Optim.LBFGS(), opts; inplace=true)
        if Optim.minimum(res2) <= Optim.minimum(res)
            beta_hat = Vector{Float64}(Optim.minimizer(res2))
            conv = Optim.converged(res2)
        end
    end
    conv || @warn "fit_issf did not fully converge within $maxiter iterations"

    # Exact observed Fisher information at beta_hat
    H = ForwardDiff.hessian(obj, beta_hat)
    Hs = Symmetric(0.5 .* (H .+ transpose(H)))
    F = cholesky(Hs; check=false)
    vcov = if issuccess(F)
        Matrix{Float64}(inv(F))
    else
        # Check whether near-singular via eigendecomposition
        ev = eigen(Hs)
        if minimum(ev.values) <= 1e-12 * max(1.0, maximum(ev.values))
            throw(MovementModelError("singular observed Fisher information in fit_issf (collinear or within-stratum constant covariate); check covariates or set ridge > 0"))
        end
        Matrix{Float64}(inv(Hs))
    end
    vcov = 0.5 .* (vcov .+ transpose(vcov))
    se = Float64[sqrt(max(0.0, vcov[j, j])) for j in 1:p]
    zvals = Float64[se[j] > 0.0 ? beta_hat[j] / se[j] : NaN for j in 1:p]
    pvals = Float64[isfinite(z) ? erfc(abs(z) / sqrt(2.0)) : NaN for z in zvals]

    # Exact unpenalised conditional log-likelihood & null log-likelihood
    unpen_obj = _ISSFNLL(data.covariates, strata_rows, used_row, 0.0)
    ll = -unpen_obj(beta_hat)
    null_ll = -sum(rows -> log(Float64(length(rows))), strata_rows)
    aic_val = -2.0 * ll + 2.0 * p

    # Exact matched-stratum concordance
    eta = data.covariates * beta_hat
    n_concord = 0.0
    n_pairs = 0
    for t in eachindex(strata_rows)
        u_r = used_row[t]
        eu = eta[u_r]
        for r in strata_rows[t]
            r == u_r && continue
            n_pairs += 1
            er = eta[r]
            if eu > er + 1e-14
                n_concord += 1.0
            elseif abs(eu - er) <= 1e-14
                n_concord += 0.5
            end
        end
    end
    conc = n_pairs > 0 ? (n_concord / n_pairs) : NaN

    return ISSFResult(beta_hat, se, vcov, zvals, pvals, copy(data.cov_names), ll, null_ll,
                      aic_val, conc, length(strata_rows), length(data.used), lam, conv)
end

"""
    rss(fit::ISSFResult, x1::AbstractVector{<:Real}, x2::AbstractVector{<:Real}) -> Float64

Compute the **Relative Selection Strength** (Avgar et al. 2017, *Ecology & Evolution*
7:5322–5330) of habitat/step covariate profile `x1` relative to reference profile `x2`:

```math
\\mathrm{RSS}(x_1, x_2) = \\exp\\bigl((x_1 - x_2)^\\top \\hat{\\beta}\\bigr).
```
"""
function rss(fit::ISSFResult, x1::AbstractVector{<:Real}, x2::AbstractVector{<:Real})
    p = length(fit.coef)
    (length(x1) == p && length(x2) == p) ||
        throw(ArgumentError("x1 and x2 must have length $p matching fit.coef"))
    diff_x = Float64[Float64(x1[j]) - Float64(x2[j]) for j in 1:p]
    return exp(dot(diff_x, fit.coef))
end

"""
    log_rss(fit::ISSFResult, x1::AbstractVector{<:Real}, x2::AbstractVector{<:Real};
            z_crit=1.959963984540054)

Compute log Relative Selection Strength `(x1 - x2)' β̂`, its delta-method standard error
`√((x1 - x2)' Σ̂ (x1 - x2))`, point `rss`, and 95% Wald confidence interval on the RSS
scale.
"""
function log_rss(fit::ISSFResult, x1::AbstractVector{<:Real}, x2::AbstractVector{<:Real};
                 z_crit::Real=1.959963984540054)
    p = length(fit.coef)
    (length(x1) == p && length(x2) == p) ||
        throw(ArgumentError("x1 and x2 must have length $p matching fit.coef"))
    diff_x = Float64[Float64(x1[j]) - Float64(x2[j]) for j in 1:p]
    lr = dot(diff_x, fit.coef)
    v = max(0.0, dot(diff_x, fit.vcov * diff_x))
    se_lr = sqrt(v)
    zc = Float64(z_crit)
    return (; log_rss=lr, se=se_lr, rss=exp(lr), ci_lower=exp(lr - zc * se_lr),
            ci_upper=exp(lr + zc * se_lr))
end

# ------------------------------------------------------------------------------
# Pure-Julia Gamma (Marsaglia-Tsang) & von Mises (Best-Fisher) Samplers
# ------------------------------------------------------------------------------

function _rand_gamma(rng::AbstractRNG, shape::Float64, scale::Float64)
    if shape < 1.0
        return _rand_gamma(rng, shape + 1.0, scale) * (rand(rng)^(1.0 / shape))
    end
    d = shape - 1.0 / 3.0
    c = 1.0 / sqrt(9.0 * d)
    while true
        x = randn(rng)
        v = 1.0 + c * x
        v <= 0.0 && continue
        v = v * v * v
        u = rand(rng)
        x2 = x * x
        if u < 1.0 - 0.0331 * x2 * x2
            return d * v * scale
        end
        if log(u) < 0.5 * x2 + d * (1.0 - v + log(v))
            return d * v * scale
        end
    end
end

# Best & Fisher (1979) exact rejection sampler for von Mises(0, kappa)
function _rand_vonmises(rng::AbstractRNG, kappa::Float64)
    if kappa < 1e-8
        return (2.0 * rand(rng) - 1.0) * Float64(pi)
    end
    tau = 1.0 + sqrt(1.0 + 4.0 * kappa * kappa)
    rho = (tau - sqrt(2.0 * tau)) / (2.0 * kappa)
    r = (1.0 + rho * rho) / (2.0 * rho)
    while true
        u1 = rand(rng)
        z = cos(Float64(pi) * u1)
        f = (1.0 + r * z) / (r + z)
        c = kappa * (r - f)
        u2 = rand(rng)
        if u2 < c * (2.0 - c) || log(c / u2) + 1.0 - c >= 0.0
            u3 = rand(rng)
            theta = acos(clamp(f, -1.0, 1.0))
            return u3 > 0.5 ? theta : -theta
        end
    end
end

# Normalising constant of von Mises(0, kappa) via SpecialFunctions.besseli
function _vonmises_density(theta::Float64, kappa::Float64)
    return exp(kappa * cos(theta)) /
           (2.0 * Float64(pi) * besseli(0, kappa))
end

function _wrap_angle(a::Float64)
    return mod2pi(a + Float64(pi)) - Float64(pi)
end

function _lookup_surface_resistance(surf::ResistanceSurface, x::Float64, y::Float64)
    ext = EcologicalInterfaces.spatial_extent(surf)
    if x < ext.xmin || x >= ext.xmax || y < ext.ymin || y >= ext.ymax
        return Inf
    end
    ny, nx = size(surf.resistance)
    col = clamp(floor(Int, (x - ext.xmin) / surf.dx) + 1, 1, nx)
    row_south = clamp(floor(Int, (y - ext.ymin) / surf.dy) + 1, 1, ny)
    row = surf.orientation === :north_up ? (ny - row_south + 1) : row_south
    return surf.resistance[row, col]
end

"""
    MovementTrajectory

Immutable simulated individual movement trajectory returned by [`simulate_movement`](@ref).

Fields:
- `xs::Vector{Float64}`: continuous x-coordinates along the track (length `steps + 1`).
- `ys::Vector{Float64}`: continuous y-coordinates along the track (length `steps + 1`).
- `headings::Vector{Float64}`: step bearings in `[-π, π]` (length `steps`).
- `step_lengths::Vector{Float64}`: realised Euclidean step lengths (length `steps`).
- `turning_angles::Vector{Float64}`: realised turning angles in `[-π, π]` (length `steps`).
- `habitat_values::Vector{Float64}`: habitat quality `-log(r)` at each step endpoint
  (length `steps`).
- `step_data::Union{Nothing,StepData}`: optional matched case–control `StepData` recorded
  when `collect_steps = true`.
"""
struct MovementTrajectory
    xs::Vector{Float64}
    ys::Vector{Float64}
    headings::Vector{Float64}
    step_lengths::Vector{Float64}
    turning_angles::Vector{Float64}
    habitat_values::Vector{Float64}
    step_data::Union{Nothing,StepData}
end

"""
    simulate_movement(surf::ResistanceSurface, beta_hab::Real, step_scale::Real,
                      kappa::Real;
                      start, steps=200, step_shape=2.0, n_candidates=25,
                      initial_heading=0.0, collect_steps=false,
                      rng=Xoshiro(1)) -> MovementTrajectory

Simulate a biased, correlated random walk (Avgar et al. 2016 iSSF generative movement
model) on a [`ResistanceSurface`](@ref).

At each step, `n_candidates` candidate endpoints are drawn from a tentative
`Gamma(step_shape, step_scale)` step-length distribution and `vonMises(0, kappa)` turning
angle distribution (with `kappa = 0` giving uniform turns), filtered to passable cells
within the surface extent, and selected with softmax weights proportional to
`exp(beta_hab * (-log(r)))`, where `r` is cell resistance.

`start` may be a continuous `(x, y)` coordinate tuple within `spatial_extent(surf)`.
"""
function simulate_movement(surf::ResistanceSurface,
                           beta_hab::Real,
                           step_scale::Real,
                           kappa::Real;
                           start::Tuple{<:Real,<:Real},
                           steps::Integer=200,
                           step_shape::Real=2.0,
                           n_candidates::Integer=25,
                           initial_heading::Real=0.0,
                           collect_steps::Bool=false,
                           rng::AbstractRNG=Xoshiro(1))
    bh = Float64(beta_hab)
    sc = Float64(step_scale)
    sh = Float64(step_shape)
    kp = Float64(kappa)
    T = Int(steps)
    M = Int(n_candidates)
    isfinite(bh) || throw(ArgumentError("beta_hab must be finite, got $beta_hab"))
    (isfinite(sc) && sc > 0.0) ||
        throw(ArgumentError("step_scale must be finite and positive, got $step_scale"))
    (isfinite(sh) && sh > 0.0) ||
        throw(ArgumentError("step_shape must be finite and positive, got $step_shape"))
    (isfinite(kp) && kp >= 0.0) ||
        throw(ArgumentError("kappa must be finite and nonnegative, got $kappa"))
    T >= 1 || throw(ArgumentError("steps must be >= 1, got $steps"))
    M >= 2 || throw(ArgumentError("n_candidates must be >= 2, got $n_candidates"))

    x0 = Float64(start[1])
    y0 = Float64(start[2])
    isfinite(_lookup_surface_resistance(surf, x0, y0)) ||
        throw(MovementModelError("start position ($x0, $y0) lies outside surface extent or inside an impassable barrier"))

    # Touch _vonmises_density cleanly to confirm valid positive density for diagnostics
    _vonmises_density(0.0, kp) > 0.0 ||
        throw(MovementModelError("invalid von Mises concentration kappa = $kp"))

    xs = Vector{Float64}(undef, T + 1)
    ys = Vector{Float64}(undef, T + 1)
    headings = Vector{Float64}(undef, T)
    slens = Vector{Float64}(undef, T)
    turns = Vector{Float64}(undef, T)
    habs = Vector{Float64}(undef, T)

    xs[1] = x0
    ys[1] = y0
    cur_x = x0
    cur_y = y0
    cur_head = _wrap_angle(Float64(initial_heading))

    sids = Int[]
    used_vec = Bool[]
    cov_rows = Vector{NTuple{4,Float64}}()

    cand_x = Float64[]
    cand_y = Float64[]
    cand_sl = Float64[]
    cand_ta = Float64[]
    cand_hd = Float64[]
    cand_hab = Float64[]
    cand_lw = Float64[]

    for t in 1:T
        empty!(cand_x)
        empty!(cand_y)
        empty!(cand_sl)
        empty!(cand_ta)
        empty!(cand_hd)
        empty!(cand_hab)
        empty!(cand_lw)

        # Draw valid candidates inside domain and outside Inf barriers
        attempts = 0
        max_attempts = 10 * M
        scale_try = sc
        while length(cand_x) < M && attempts < max_attempts
            attempts += 1
            if attempts == 5 * M && isempty(cand_x)
                scale_try = 0.25 * sc
            end
            sl = _rand_gamma(rng, sh, scale_try)
            ta = _rand_vonmises(rng, kp)
            hd = _wrap_angle(cur_head + ta)
            nx_p = cur_x + sl * cos(hd)
            ny_p = cur_y + sl * sin(hd)
            r = _lookup_surface_resistance(surf, nx_p, ny_p)
            if isfinite(r)
                h = -log(r)
                push!(cand_x, nx_p)
                push!(cand_y, ny_p)
                push!(cand_sl, sl)
                push!(cand_ta, ta)
                push!(cand_hd, hd)
                push!(cand_hab, h)
                push!(cand_lw, bh * h)
            end
        end

        isempty(cand_x) &&
            throw(MovementModelError("trapped at step $t position ($cur_x, $cur_y): zero passable candidate steps found"))

        # Softmax selection via logsumexp
        lse = logsumexp(cand_lw)
        u = rand(rng)
        chosen = length(cand_x)
        cum = 0.0
        for k in eachindex(cand_lw)
            cum += exp(cand_lw[k] - lse)
            if u <= cum
                chosen = k
                break
            end
        end

        cur_x = cand_x[chosen]
        cur_y = cand_y[chosen]
        cur_head = cand_hd[chosen]

        xs[t + 1] = cur_x
        ys[t + 1] = cur_y
        headings[t] = cur_head
        slens[t] = cand_sl[chosen]
        turns[t] = cand_ta[chosen]
        habs[t] = cand_hab[chosen]

        if collect_steps && length(cand_x) >= 2
            for k in eachindex(cand_x)
                push!(sids, t)
                push!(used_vec, k == chosen)
                push!(cov_rows,
                      (cand_hab[k], cand_sl[k], log(max(cand_sl[k], 1e-12)),
                       cos(cand_ta[k])))
            end
        end
    end

    sd = if collect_steps && !isempty(sids)
        X = Matrix{Float64}(undef, length(sids), 4)
        for (i, row) in enumerate(cov_rows)
            X[i, 1] = row[1]
            X[i, 2] = row[2]
            X[i, 3] = row[3]
            X[i, 4] = row[4]
        end
        StepData(sids, used_vec, X;
                 cov_names=[:habitat, :step_length, :log_step_length, :cos_turn])
    else
        nothing
    end

    return MovementTrajectory(xs, ys, headings, slens, turns, habs, sd)
end

"""
    sample_available_steps(traj::MovementTrajectory, surf::ResistanceSurface;
                           n_available=15, tentative_shape=nothing,
                           tentative_scale=nothing, rng=Xoshiro(1)) -> StepData

Construct a matched case–control [`StepData`](@ref) dataset from an observed or simulated
[`MovementTrajectory`](@ref) by pairing each observed step with `n_available` tentative
random steps drawn from `Gamma(tentative_shape, tentative_scale)` and uniform turning
angles `(-π, π)` (Avgar et al. 2016).

If `tentative_shape` or `tentative_scale` is omitted, method-of-moments estimates from the
observed step lengths are used. Returns covariates `[:habitat, :step_length,
:log_step_length, :cos_turn]` so that [`fit_issf`](@ref) recovers both habitat selection
`β_hab` and movement-kernel updates (`κ`, `Δshape`, `Δrate`).
"""
function sample_available_steps(traj::MovementTrajectory,
                                surf::ResistanceSurface;
                                n_available::Integer=15,
                                tentative_shape::Union{Nothing,Real}=nothing,
                                tentative_scale::Union{Nothing,Real}=nothing,
                                rng::AbstractRNG=Xoshiro(1))
    m_av = Int(n_available)
    m_av >= 1 || throw(ArgumentError("n_available must be >= 1, got $n_available"))
    T = length(traj.step_lengths)
    T >= 2 || throw(MovementModelError("trajectory must have at least 2 steps"))

    mu_l = mean(traj.step_lengths)
    var_l = max(var(traj.step_lengths), 1e-6)
    sh = tentative_shape === nothing ? max(0.25, (mu_l * mu_l) / var_l) :
         Float64(tentative_shape)
    sc = tentative_scale === nothing ? max(1e-4, var_l / mu_l) : Float64(tentative_scale)
    (isfinite(sh) && sh > 0.0 && isfinite(sc) && sc > 0.0) ||
        throw(ArgumentError("tentative_shape and tentative_scale must be finite and positive"))

    sids = Int[]
    used_vec = Bool[]
    cov_rows = Vector{NTuple{4,Float64}}()

    # Start from step 2 so previous heading is defined cleanly
    for t in 2:T
        x_prev = traj.xs[t]
        y_prev = traj.ys[t]
        h_prev = traj.headings[t - 1]

        sl_obs = traj.step_lengths[t]
        ta_obs = _wrap_angle(traj.headings[t] - h_prev)
        hab_obs = traj.habitat_values[t]

        avail_rows = NTuple{4,Float64}[]
        attempts = 0
        while length(avail_rows) < m_av && attempts < 20 * m_av
            attempts += 1
            sl = _rand_gamma(rng, sh, sc)
            ta = (2.0 * rand(rng) - 1.0) * Float64(pi)
            hd = _wrap_angle(h_prev + ta)
            nx_p = x_prev + sl * cos(hd)
            ny_p = y_prev + sl * sin(hd)
            r = _lookup_surface_resistance(surf, nx_p, ny_p)
            if isfinite(r)
                push!(avail_rows, (-log(r), sl, log(max(sl, 1e-12)), cos(ta)))
            end
        end
        isempty(avail_rows) && continue

        push!(sids, t)
        push!(used_vec, true)
        push!(cov_rows, (hab_obs, sl_obs, log(max(sl_obs, 1e-12)), cos(ta_obs)))
        for row in avail_rows
            push!(sids, t)
            push!(used_vec, false)
            push!(cov_rows, row)
        end
    end

    isempty(sids) &&
        throw(MovementModelError("no valid matched strata could be sampled on surface"))

    X = Matrix{Float64}(undef, length(sids), 4)
    for (i, row) in enumerate(cov_rows)
        X[i, 1] = row[1]
        X[i, 2] = row[2]
        X[i, 3] = row[3]
        X[i, 4] = row[4]
    end
    return StepData(sids, used_vec, X;
                    cov_names=[:habitat, :step_length, :log_step_length, :cos_turn])
end
