# Resistance surfaces (AbstractSpatialDomain), Keeley et al. (2016) nonlinear
# suitability-to-resistance transforms, sparse conductance graphs, and exact sparse
# Dijkstra least-cost distance, paths, and corridors.

"""
    ResistanceSurface(resistance; cell_size=1.0, dx=cell_size, dy=cell_size,
                      origin=(0.0, 0.0), crs=nothing, orientation=nothing)

Immutable 2D landscape resistance grid implementing
`EcologicalInterfaces.AbstractSpatialDomain`.

Fields:
- `resistance::Matrix{Float64}`: `ny × nx` matrix of strictly positive resistances
  `r[row, col] ∈ (0, ∞]`, where `Inf` denotes an impassable barrier cell.
- `dx::Float64`: horizontal cell spacing (`> 0`).
- `dy::Float64`: vertical cell spacing (`> 0`).
- `origin::Tuple{Float64,Float64}`: `(xmin, ymin)` lower-left spatial origin of the raster.
- `crs::Union{Nothing,String}`: optional coordinate reference system identifier.
- `orientation::Union{Nothing,Symbol}`: optional vertical raster orientation convention
  (`:south_up`, `:north_up`, or `nothing` when unspecified).

Implements `EcologicalInterfaces.spatial_crs`, `spatial_extent`, `spatial_resolution`, and
`spatial_orientation`. Use [`reorient_surface`](@ref) to convert between `:south_up` and
`:north_up` orientations. Linear cell indices follow Julia column-major
`LinearIndices(size(resistance))`.
"""
struct ResistanceSurface <: EcologicalInterfaces.AbstractSpatialDomain
    resistance::Matrix{Float64}
    dx::Float64
    dy::Float64
    origin::Tuple{Float64,Float64}
    crs::Union{Nothing,String}
    orientation::Union{Nothing,Symbol}

    function ResistanceSurface(resistance::AbstractMatrix{<:Real};
                               cell_size::Real=1.0,
                               dx::Real=cell_size,
                               dy::Real=cell_size,
                               origin::Tuple{<:Real,<:Real}=(0.0, 0.0),
                               crs::Union{Nothing,AbstractString}=nothing,
                               orientation::Union{Nothing,Symbol}=nothing)
        ny, nx = size(resistance)
        (ny >= 1 && nx >= 1) ||
            throw(ResistanceDomainError(:resistance, size(resistance),
                                        "resistance matrix must be non-empty"))
        R = Matrix{Float64}(undef, ny, nx)
        @inbounds for j in 1:nx, i in 1:ny
            v = Float64(resistance[i, j])
            if isnan(v) || v <= 0.0
                throw(ResistanceDomainError(:resistance, v,
                                            "resistance[$i, $j] must lie in (0, Inf], got $v"))
            end
            R[i, j] = v
        end
        dx_f = Float64(dx)
        dy_f = Float64(dy)
        (isfinite(dx_f) && dx_f > 0.0) ||
            throw(ResistanceDomainError(:dx, dx, "dx must be finite and positive, got $dx"))
        (isfinite(dy_f) && dy_f > 0.0) ||
            throw(ResistanceDomainError(:dy, dy, "dy must be finite and positive, got $dy"))
        ox = Float64(origin[1])
        oy = Float64(origin[2])
        (isfinite(ox) && isfinite(oy)) ||
            throw(ResistanceDomainError(:origin, origin,
                                        "origin coordinates must be finite"))
        orientation in (nothing, :south_up, :north_up) ||
            throw(ArgumentError("orientation must be nothing, :south_up, or :north_up, got $(repr(orientation))"))
        crs_s = crs === nothing ? nothing : String(crs)
        return new(R, dx_f, dy_f, (ox, oy), crs_s, orientation)
    end
end

Base.size(s::ResistanceSurface) = size(s.resistance)
Base.size(s::ResistanceSurface, d::Integer) = size(s.resistance, d)

"""
    n_cells(surf::ResistanceSurface) -> Int

Return the total number of cells (`ny * nx`) in `surf`.
"""
n_cells(s::ResistanceSurface) = length(s.resistance)

"""
    cell_index(surf::ResistanceSurface, row::Integer, col::Integer) -> Int

Convert 1-based `(row, col)` grid coordinates into the column-major linear cell index of
`surf`, validating bounds.
"""
function cell_index(surf::ResistanceSurface, row::Integer, col::Integer)
    ny, nx = size(surf.resistance)
    (1 <= row <= ny && 1 <= col <= nx) ||
        throw(ResistanceDomainError(:cell, (row, col),
                                    "cell ($row, $col) out of bounds for ($ny, $nx) surface"))
    return Int((col - 1) * ny + row)
end

"""
    cell_coords(surf::ResistanceSurface, idx::Integer) -> Tuple{Int,Int}

Convert a 1-based column-major linear cell index `idx` into `(row, col)` coordinates on
`surf`.
"""
function cell_coords(surf::ResistanceSurface, idx::Integer)
    N = length(surf.resistance)
    (1 <= idx <= N) ||
        throw(ResistanceDomainError(:cell, idx,
                                    "cell index $idx out of bounds for 1:$N"))
    ny = size(surf.resistance, 1)
    ci = CartesianIndices((ny, size(surf.resistance, 2)))[Int(idx)]
    return (ci[1], ci[2])
end

function _resolve_cell(surf::ResistanceSurface, node::Integer)
    N = length(surf.resistance)
    (1 <= node <= N) ||
        throw(ResistanceDomainError(:node, node, "node index $node out of bounds 1:$N"))
    return Int(node)
end

function _resolve_cell(surf::ResistanceSurface, rc::Tuple{Integer,Integer})
    return cell_index(surf, rc[1], rc[2])
end

function _resolve_cell(surf::ResistanceSurface, ci::CartesianIndex{2})
    return cell_index(surf, ci[1], ci[2])
end

function Base.:(==)(a::ResistanceSurface, b::ResistanceSurface)
    return a.dx == b.dx && a.dy == b.dy && a.origin == b.origin && a.crs == b.crs &&
           a.orientation === b.orientation && a.resistance == b.resistance
end

function Base.hash(s::ResistanceSurface, h::UInt)
    return hash(s.orientation,
                hash(s.crs,
                     hash(s.origin, hash(s.dy, hash(s.dx, hash(s.resistance, h))))))
end

EcologicalInterfaces.spatial_crs(s::ResistanceSurface) = s.crs

function EcologicalInterfaces.spatial_extent(s::ResistanceSurface)
    ny, nx = size(s.resistance)
    xmin, ymin = s.origin
    return (; xmin, xmax=xmin + nx * s.dx, ymin, ymax=ymin + ny * s.dy)
end

function EcologicalInterfaces.spatial_resolution(s::ResistanceSurface)
    return (; dx=s.dx, dy=s.dy)
end

EcologicalInterfaces.spatial_orientation(s::ResistanceSurface) = s.orientation

"""
    reorient_surface(surf::ResistanceSurface, target::Symbol) -> ResistanceSurface

Return a new [`ResistanceSurface`](@ref) with `orientation = target` (`:south_up` or
`:north_up`), preserving `dx`, `dy`, `origin`, and `crs`.

- When switching between `:south_up` and `:north_up`, reverses the raster rows
  (`reverse(surf.resistance; dims=1)`) so that physical north–south coordinates remain
  aligned.
- When `surf.orientation === target`, returns a copy without reversing rows.
- When `surf.orientation === nothing` (previously unspecified), returns a copy tagged with
  `orientation = target` without reversing rows.
"""
function reorient_surface(surf::ResistanceSurface, target::Symbol)
    target in (:south_up, :north_up) ||
        throw(ArgumentError("target orientation must be :south_up or :north_up, got $(repr(target))"))
    needs_flip = (surf.orientation === :south_up && target === :north_up) ||
                 (surf.orientation === :north_up && target === :south_up)
    R = needs_flip ? reverse(surf.resistance; dims=1) : copy(surf.resistance)
    return ResistanceSurface(R; dx=surf.dx, dy=surf.dy, origin=surf.origin, crs=surf.crs,
                             orientation=target)
end

"""
    suitability_to_resistance(S::AbstractMatrix{<:Real};
                              method=:neg_exp, c=2.0, min_res=1.0, max_res=100.0,
                              cell_size=1.0, dx=cell_size, dy=cell_size,
                              origin=(0.0, 0.0), crs=nothing, orientation=nothing,
                              nan_as_barrier=true) -> ResistanceSurface

Transform a habitat suitability matrix `S` with finite entries in `[0, 1]` into a
[`ResistanceSurface`](@ref) using the nonlinear transformations of Keeley et al. (2016):

- `method = :neg_exp` (default): negative exponential
  `R(h) = r_max - (r_max - r_min) * (1 - exp(-c * h)) / (1 - exp(-c))` (taking the linear
  limit as `c -> 0+`).
- `method = :linear`: `R(h) = r_max - (r_max - r_min) * h`.
- `method = :power`: `R(h) = r_min + (r_max - r_min) * (1 - h)^c`.
- `method = :inverse`: exact linear-conductance hyperbolic transform
  `R(h) = (r_min * r_max) / (r_min + (r_max - r_min) * h)`.

All four methods map `h = 1` to `min_res` and `h = 0` to `max_res`. When
`nan_as_barrier = true`, `NaN` entries (for example masked cells from an SDM) map to
`Inf` impassable barriers.
"""
function suitability_to_resistance(S::AbstractMatrix{<:Real};
                                   method::Symbol=:neg_exp,
                                   c::Real=2.0,
                                   min_res::Real=1.0,
                                   max_res::Real=100.0,
                                   cell_size::Real=1.0,
                                   dx::Real=cell_size,
                                   dy::Real=cell_size,
                                   origin::Tuple{<:Real,<:Real}=(0.0, 0.0),
                                   crs::Union{Nothing,AbstractString}=nothing,
                                   orientation::Union{Nothing,Symbol}=nothing,
                                   nan_as_barrier::Bool=true)
    method in (:neg_exp, :linear, :power, :inverse) ||
        throw(ArgumentError("method must be :neg_exp, :linear, :power, or :inverse, got :$method"))
    rmin = Float64(min_res)
    rmax = Float64(max_res)
    (isfinite(rmin) && rmin > 0.0) ||
        throw(ArgumentError("min_res must be finite and positive, got $min_res"))
    (isfinite(rmax) && rmax >= rmin) ||
        throw(ArgumentError("max_res must be finite and >= min_res, got $max_res"))
    cf = Float64(c)
    (isfinite(cf) && cf > 0.0) ||
        throw(ArgumentError("shape parameter c must be finite and positive, got $c"))

    ny, nx = size(S)
    (ny >= 1 && nx >= 1) ||
        throw(ResistanceDomainError(:suitability, size(S),
                                    "suitability matrix must be non-empty"))
    R = Matrix{Float64}(undef, ny, nx)
    span = rmax - rmin
    denom_ne = method === :neg_exp ? -expm1(-cf) : 1.0

    @inbounds for j in 1:nx, i in 1:ny
        h = Float64(S[i, j])
        if isnan(h)
            if nan_as_barrier
                R[i, j] = Inf
                continue
            else
                throw(ResistanceDomainError(:suitability, h,
                                            "NaN suitability at ($i, $j) with nan_as_barrier=false"))
            end
        end
        (0.0 <= h <= 1.0) ||
            throw(ResistanceDomainError(:suitability, h,
                                        "suitability[$i, $j] must lie in [0, 1], got $h"))
        if method === :linear
            R[i, j] = rmax - span * h
        elseif method === :neg_exp
            if cf < 1e-8
                R[i, j] = rmax - span * h
            else
                R[i, j] = rmax - span * (-expm1(-cf * h) / denom_ne)
            end
        elseif method === :power
            R[i, j] = rmin + span * (1.0 - h)^cf
        else # :inverse
            R[i, j] = (rmin * rmax) / (rmin + span * h)
        end
    end
    return ResistanceSurface(R; dx, dy, origin, crs, orientation)
end

"""
    coarsen_resistance(surf::ResistanceSurface, factor::Integer;
                       aggregation=:harmonic) -> ResistanceSurface

Coarsen a [`ResistanceSurface`](@ref) by grouping non-overlapping `factor × factor` cell
blocks into a coarser grid of resolution `(factor * dx, factor * dy)`.

- `aggregation = :harmonic` (default): harmonic mean of block resistances (equivalent to
  arithmetic mean of conductances `1 / r`, preserving parallel flow conductance).
- `aggregation = :arithmetic`: arithmetic mean of finite block resistances.
- `aggregation = :geometric`: geometric mean of finite block resistances.
- `aggregation = :max`: maximum resistance in the block (conservative barrier preservation).

Blocks consisting entirely of `Inf` barriers remain `Inf`.
"""
function coarsen_resistance(surf::ResistanceSurface, factor::Integer;
                            aggregation::Symbol=:harmonic)
    f = Int(factor)
    f >= 1 || throw(ArgumentError("factor must be >= 1, got $factor"))
    aggregation in (:harmonic, :arithmetic, :geometric, :max) ||
        throw(ArgumentError("aggregation must be :harmonic, :arithmetic, :geometric, or :max, got :$aggregation"))
    ny, nx = size(surf.resistance)
    f == 1 && return surf
    (ny % f == 0 && nx % f == 0) ||
        throw(ResistanceDomainError(:factor, f,
                                    "surface size ($ny, $nx) must be divisible by factor $f"))
    cny = div(ny, f)
    cnx = div(nx, f)
    R_fine = surf.resistance
    R_coarse = Matrix{Float64}(undef, cny, cnx)
    for cj in 1:cnx, ci in 1:cny
        r0 = (ci - 1) * f + 1
        c0 = (cj - 1) * f + 1
        if aggregation === :harmonic
            g_sum = 0.0
            n_tot = f * f
            for j in c0:(c0 + f - 1), i in r0:(r0 + f - 1)
                v = R_fine[i, j]
                isfinite(v) && (g_sum += 1.0 / v)
            end
            R_coarse[ci, cj] = g_sum > 0.0 ? (n_tot / g_sum) : Inf
        elseif aggregation === :arithmetic
            s = 0.0
            n_fin = 0
            for j in c0:(c0 + f - 1), i in r0:(r0 + f - 1)
                v = R_fine[i, j]
                if isfinite(v)
                    s += v
                    n_fin += 1
                end
            end
            R_coarse[ci, cj] = n_fin > 0 ? (s / n_fin) : Inf
        elseif aggregation === :geometric
            ls = 0.0
            n_fin = 0
            for j in c0:(c0 + f - 1), i in r0:(r0 + f - 1)
                v = R_fine[i, j]
                if isfinite(v)
                    ls += log(v)
                    n_fin += 1
                end
            end
            R_coarse[ci, cj] = n_fin > 0 ? exp(ls / n_fin) : Inf
        else # :max
            mx = 0.0
            for j in c0:(c0 + f - 1), i in r0:(r0 + f - 1)
                mx = max(mx, R_fine[i, j])
            end
            R_coarse[ci, cj] = mx
        end
    end
    return ResistanceSurface(R_coarse; dx=surf.dx * f, dy=surf.dy * f, origin=surf.origin,
                             crs=surf.crs, orientation=surf.orientation)
end

"""
    conductance_graph(surf::ResistanceSurface;
                      directions=8, combine=:harmonic) -> SparseMatrixCSC{Float64,Int}

Construct the symmetric `N × N` sparse conductance adjacency matrix `W` (where
`N = n_cells(surf)`) on `surf`:

- `directions = 4` connects rook (cardinal) neighbours with distance `dx` or `dy`;
  `directions = 8` (default) adds queen (diagonal) neighbours with exact Euclidean distance
  `sqrt(dx^2 + dy^2)`.
- `combine = :harmonic` (default; Circuitscape average-resistance convention): edge
  resistance is `d_uv * (r_u + r_v) / 2`, so edge conductance is
  `W[u, v] = 2 / (d_uv * (r_u + r_v))`, the distance-adjusted harmonic mean of cell
  conductances `1 / r`.
- `combine = :arithmetic` (R `gdistance::transition(1/R, mean)` + `geoCorrection`
  convention): edge conductance is `W[u, v] = (1 / r_u + 1 / r_v) / (2 * d_uv)`.

Impassable barrier cells (`resistance == Inf`) receive zero incident conductance.
"""
function conductance_graph(surf::ResistanceSurface;
                           directions::Int=8,
                           combine::Symbol=:harmonic)
    directions in (4, 8) ||
        throw(ArgumentError("directions must be 4 or 8, got $directions"))
    combine in (:harmonic, :arithmetic) ||
        throw(ArgumentError("combine must be :harmonic or :arithmetic, got :$combine"))

    R = surf.resistance
    ny, nx = size(R)
    N = ny * nx
    dx = surf.dx
    dy = surf.dy
    dd = hypot(dx, dy)

    # Half-stencil offsets (each undirected edge visited once)
    offsets = if directions == 4
        ((1, 0, dy), (0, 1, dx))
    else
        ((1, 0, dy), (0, 1, dx), (1, 1, dd), (-1, 1, dd))
    end

    est = 2 * length(offsets) * N
    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    sizehint!(I_idx, est)
    sizehint!(J_idx, est)
    sizehint!(V_val, est)

    @inbounds for c in 1:nx, r in 1:ny
        ru = R[r, c]
        isfinite(ru) || continue
        u = (c - 1) * ny + r
        for (dr, dc, dist) in offsets
            r2 = r + dr
            c2 = c + dc
            (1 <= r2 <= ny && 1 <= c2 <= nx) || continue
            rv = R[r2, c2]
            isfinite(rv) || continue
            v = (c2 - 1) * ny + r2
            w = if combine === :harmonic
                2.0 / (dist * (ru + rv))
            else
                0.5 * (1.0 / ru + 1.0 / rv) / dist
            end
            if w > 0.0
                push!(I_idx, u)
                push!(J_idx, v)
                push!(V_val, w)
                push!(I_idx, v)
                push!(J_idx, u)
                push!(V_val, w)
            end
        end
    end
    return sparse(I_idx, J_idx, V_val, N, N)
end

# ------------------------------------------------------------------------------
# Exact sparse Dijkstra on a conductance matrix W (edge cost = 1 / W[u, v])
# ------------------------------------------------------------------------------

function _validate_conductance_matrix(W::AbstractMatrix{<:Real})
    n, m = size(W)
    n == m ||
        throw(GraphTopologyError("conductance matrix must be square, got size ($n, $m)"))
    n >= 1 || throw(GraphTopologyError("conductance matrix must be non-empty"))
    Ws = W isa SparseMatrixCSC{Float64,Int} ? W : sparse(Float64.(W))
    rv = rowvals(Ws)
    nz = nonzeros(Ws)
    for col in 1:n
        for ptr in nzrange(Ws, col)
            val = nz[ptr]
            row = rv[ptr]
            if row != col && (!isfinite(val) || val < 0.0)
                throw(GraphTopologyError("conductance entry W[$row, $col] = $val must be finite and nonnegative"))
            end
        end
    end
    return Ws
end

# Minimal allocation-free binary min-heap for exact Dijkstra on SparseMatrixCSC
function _heap_push!(keys::Vector{Float64}, vals::Vector{Int}, k::Float64, v::Int)
    push!(keys, k)
    push!(vals, v)
    i = length(keys)
    @inbounds while i > 1
        p = i >> 1
        if keys[p] <= keys[i]
            break
        end
        keys[p], keys[i] = keys[i], keys[p]
        vals[p], vals[i] = vals[i], vals[p]
        i = p
    end
    return nothing
end

function _heap_pop!(keys::Vector{Float64}, vals::Vector{Int})
    @inbounds begin
        k_top = keys[1]
        v_top = vals[1]
        n = length(keys)
        if n == 1
            pop!(keys)
            pop!(vals)
            return k_top, v_top
        end
        keys[1] = pop!(keys)
        vals[1] = pop!(vals)
        n -= 1
        i = 1
        while true
            l = i << 1
            l > n && break
            r = l + 1
            s = (r <= n && keys[r] < keys[l]) ? r : l
            if keys[i] <= keys[s]
                break
            end
            keys[i], keys[s] = keys[s], keys[i]
            vals[i], vals[s] = vals[s], vals[i]
            i = s
        end
        return k_top, v_top
    end
end

# Note: for symmetric W, column u of W holds all neighbours of u.
# For general (possibly asymmetric) W, transpose W once if needed; here W is conductance
# where W[u, v] is u -> v, so we traverse rows of W via W' (or W directly when symmetric).
function _dijkstra_from_conductance(W::SparseMatrixCSC{Float64,Int}, src::Int;
                                    symmetric::Bool=true,
                                    record_parents::Bool=false)
    n = size(W, 1)
    (1 <= src <= n) ||
        throw(ResistanceDomainError(:src, src, "source node $src out of bounds 1:$n"))
    Wt = symmetric ? W : SparseMatrixCSC{Float64,Int}(transpose(W))
    dists = fill(Inf, n)
    parents = record_parents ? zeros(Int, n) : Int[]
    dists[src] = 0.0
    hkeys = Float64[0.0]
    hvals = Int[src]
    rv = rowvals(Wt)
    nz = nonzeros(Wt)
    @inbounds while !isempty(hkeys)
        d_u, u = _heap_pop!(hkeys, hvals)
        d_u > dists[u] && continue
        for ptr in nzrange(Wt, u)
            v = rv[ptr]
            v == u && continue
            w = nz[ptr]
            w > 0.0 || continue
            cand = d_u + 1.0 / w
            if cand < dists[v]
                dists[v] = cand
                record_parents && (parents[v] = u)
                _heap_push!(hkeys, hvals, cand, v)
            end
        end
    end
    return dists, parents
end

"""
    LeastCostPath

Immutable result of [`least_cost_path`](@ref).

Fields:
- `cost::Float64`: minimum accumulated resistance-weighted path length (`Inf` if unreachable).
- `cells::Vector{Int}`: ordered linear cell indices from `source` to `target` (empty if unreachable).
- `coords::Vector{Tuple{Int,Int}}`: corresponding `(row, col)` coordinates on the surface.
- `source::Int`: linear index of the origin cell.
- `target::Int`: linear index of the destination cell.
"""
struct LeastCostPath
    cost::Float64
    cells::Vector{Int}
    coords::Vector{Tuple{Int,Int}}
    source::Int
    target::Int
end

"""
    LeastCostCorridor

Immutable result of [`least_cost_corridor`](@ref).

Fields:
- `corridor::Matrix{Float64}`: excess-cost surface `D_source + D_target - min_cost`
  (`0.0` along every shortest path, `Inf` on unreachable/barrier cells).
- `cost_from_source::Matrix{Float64}`: accumulated least-cost distance from `source`.
- `cost_from_target::Matrix{Float64}`: accumulated least-cost distance from `target`.
- `min_cost::Float64`: shortest least-cost distance between `source` and `target`.
- `source::Int`: linear index of the source cell.
- `target::Int`: linear index of the target cell.
"""
struct LeastCostCorridor
    corridor::Matrix{Float64}
    cost_from_source::Matrix{Float64}
    cost_from_target::Matrix{Float64}
    min_cost::Float64
    source::Int
    target::Int
end

"""
    least_cost_distance(surf::ResistanceSurface, src, dst;
                        directions=8, combine=:harmonic) -> Float64
    least_cost_distance(W::AbstractMatrix{<:Real}, src::Integer, dst::Integer) -> Float64

Compute the exact least-cost distance between `src` and `dst` via Dijkstra's algorithm on
the conductance graph (with edge traversal costs `1 / W[u, v]`). Nodes may be given as
linear indices or `(row, col)` tuples on a [`ResistanceSurface`](@ref). Returns `Inf` if
`src` and `dst` lie in disconnected components.
"""
function least_cost_distance(W::AbstractMatrix{<:Real}, src::Integer, dst::Integer)
    Ws = _validate_conductance_matrix(W)
    n = size(Ws, 1)
    s = Int(src)
    t = Int(dst)
    (1 <= s <= n) || throw(ResistanceDomainError(:src, src, "src $src out of bounds 1:$n"))
    (1 <= t <= n) || throw(ResistanceDomainError(:dst, dst, "dst $dst out of bounds 1:$n"))
    s == t && return 0.0
    is_sym = norm(Ws - transpose(Ws), Inf) <= 1e-12
    dists, _ = _dijkstra_from_conductance(Ws, s; symmetric=is_sym, record_parents=false)
    return dists[t]
end

function least_cost_distance(surf::ResistanceSurface, src, dst;
                             directions::Int=8, combine::Symbol=:harmonic)
    s = _resolve_cell(surf, src)
    t = _resolve_cell(surf, dst)
    if !isfinite(surf.resistance[s]) || !isfinite(surf.resistance[t])
        return Inf
    end
    s == t && return 0.0
    W = conductance_graph(surf; directions, combine)
    dists, _ = _dijkstra_from_conductance(W, s; symmetric=true, record_parents=false)
    return dists[t]
end

"""
    pairwise_least_cost_matrix(surf::ResistanceSurface, nodes;
                               directions=8, combine=:harmonic) -> Matrix{Float64}
    pairwise_least_cost_matrix(W::AbstractMatrix{<:Real},
                               nodes::AbstractVector{<:Integer}) -> Matrix{Float64}

Compute the `K × K` matrix of exact pairwise least-cost distances among `nodes`.
"""
function pairwise_least_cost_matrix(W::AbstractMatrix{<:Real},
                                    nodes::AbstractVector{<:Integer})
    Ws = _validate_conductance_matrix(W)
    n = size(Ws, 1)
    k = length(nodes)
    k >= 1 || throw(ArgumentError("nodes must be non-empty"))
    idx = Int[Int(v) for v in nodes]
    for v in idx
        (1 <= v <= n) || throw(ResistanceDomainError(:nodes, v, "node $v out of 1:$n"))
    end
    is_sym = norm(Ws - transpose(Ws), Inf) <= 1e-12
    D = Matrix{Float64}(undef, k, k)
    for i in 1:k
        dists, _ = _dijkstra_from_conductance(Ws, idx[i]; symmetric=is_sym,
                                              record_parents=false)
        for j in 1:k
            D[i, j] = i == j ? 0.0 : dists[idx[j]]
        end
    end
    return D
end

function pairwise_least_cost_matrix(surf::ResistanceSurface, nodes::AbstractVector;
                                    directions::Int=8, combine::Symbol=:harmonic)
    k = length(nodes)
    k >= 1 || throw(ArgumentError("nodes must be non-empty"))
    idx = Int[_resolve_cell(surf, v) for v in nodes]
    W = conductance_graph(surf; directions, combine)
    D = pairwise_least_cost_matrix(W, idx)
    # Mark self-distance of impassable barrier cells cleanly as 0.0 (standard metric)
    return D
end

"""
    least_cost_path(surf::ResistanceSurface, src, dst;
                    directions=8, combine=:harmonic) -> LeastCostPath

Find the exact minimum-cost path between `src` and `dst` on `surf` via Dijkstra's algorithm.
"""
function least_cost_path(surf::ResistanceSurface, src, dst;
                         directions::Int=8, combine::Symbol=:harmonic)
    s = _resolve_cell(surf, src)
    t = _resolve_cell(surf, dst)
    if !isfinite(surf.resistance[s]) || !isfinite(surf.resistance[t])
        return LeastCostPath(Inf, Int[], Tuple{Int,Int}[], s, t)
    end
    if s == t
        return LeastCostPath(0.0, Int[s], Tuple{Int,Int}[cell_coords(surf, s)], s, t)
    end
    W = conductance_graph(surf; directions, combine)
    dists, parents = _dijkstra_from_conductance(W, s; symmetric=true, record_parents=true)
    cost = dists[t]
    if !isfinite(cost)
        return LeastCostPath(Inf, Int[], Tuple{Int,Int}[], s, t)
    end
    path = Int[]
    cur = t
    while cur != 0
        push!(path, cur)
        cur == s && break
        cur = parents[cur]
    end
    reverse!(path)
    coords = Tuple{Int,Int}[cell_coords(surf, c) for c in path]
    return LeastCostPath(cost, path, coords, s, t)
end

"""
    least_cost_corridor(surf::ResistanceSurface, src, dst;
                        directions=8, combine=:harmonic) -> LeastCostCorridor

Compute the least-cost corridor surface `C = D_src + D_dst - min_cost` between `src` and
`dst` on `surf`. Cells lying on any shortest path have `C[r, c] == 0.0`; cells with
`C[r, c] <= τ` define the `τ`-excess-cost corridor swath.
"""
function least_cost_corridor(surf::ResistanceSurface, src, dst;
                             directions::Int=8, combine::Symbol=:harmonic)
    s = _resolve_cell(surf, src)
    t = _resolve_cell(surf, dst)
    ny, nx = size(surf.resistance)
    W = conductance_graph(surf; directions, combine)
    ds, _ = _dijkstra_from_conductance(W, s; symmetric=true, record_parents=false)
    dt, _ = _dijkstra_from_conductance(W, t; symmetric=true, record_parents=false)
    min_c = ds[t]
    Ds = reshape(ds, ny, nx)
    Dt = reshape(dt, ny, nx)
    C = Matrix{Float64}(undef, ny, nx)
    if !isfinite(min_c)
        fill!(C, Inf)
    else
        @inbounds for idx in eachindex(C)
            v = Ds[idx] + Dt[idx] - min_c
            C[idx] = isfinite(v) ? max(0.0, v) : Inf
        end
    end
    return LeastCostCorridor(C, Ds, Dt, min_c, s, t)
end
