# Circuit theory (McRae et al. 2008, Ecology 89:2712-2724), exact grounded-Laplacian
# effective resistance & commute-time distance, current density & omnidirectional pinch-point
# maps, and OpenResistanceNetwork boundary gluing & exact Kron reduction.

# ------------------------------------------------------------------------------
# Combinatorial Laplacian & connected components
# ------------------------------------------------------------------------------

function _check_symmetric_conductance(W::AbstractMatrix{<:Real})
    Ws = _validate_conductance_matrix(W)
    n = size(Ws, 1)
    # Zero out diagonal entries (self-loops carry zero potential difference)
    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    rv = rowvals(Ws)
    nz = nonzeros(Ws)
    sizehint!(I_idx, nnz(Ws))
    sizehint!(J_idx, nnz(Ws))
    sizehint!(V_val, nnz(Ws))
    for col in 1:n
        for ptr in nzrange(Ws, col)
            row = rv[ptr]
            row == col && continue
            v = nz[ptr]
            v > 0.0 || continue
            push!(I_idx, row)
            push!(J_idx, col)
            push!(V_val, v)
        end
    end
    Wc = sparse(I_idx, J_idx, V_val, n, n)
    if norm(Wc - transpose(Wc), Inf) > 1.0e-10 * max(1.0, norm(Wc, Inf))
        throw(GraphTopologyError("conductance matrix W must be symmetric for circuit-theory solves"))
    end
    # Exact symmetrisation against 1e-16 roundoff
    return 0.5 .* (Wc .+ SparseMatrixCSC{Float64, Int}(transpose(Wc)))
end

"""
    graph_laplacian(W::AbstractMatrix{<:Real}) -> SparseMatrixCSC{Float64,Int}

Construct the sparse combinatorial graph Laplacian `L = D - W` of a symmetric nonnegative
conductance matrix `W`, where `D[i, i] = ∑_{j ≠ i} W[i, j]` and diagonal entries of `W`
are ignored.
"""
function graph_laplacian(W::AbstractMatrix{<:Real})
    Wc = _check_symmetric_conductance(W)
    deg = vec(sum(Wc; dims = 2))
    return spdiagm(0 => deg) - Wc
end

function _positive_components(W::SparseMatrixCSC{Float64, Int})
    n = size(W, 1)
    g = Graphs.SimpleGraph(n)
    rv = rowvals(W)
    nz = nonzeros(W)
    for col in 1:n
        for ptr in nzrange(W, col)
            row = rv[ptr]
            if row < col && nz[ptr] > 0.0
                Graphs.add_edge!(g, row, col)
            end
        end
    end
    comps = Graphs.connected_components(g)
    comp_id = zeros(Int, n)
    for (cid, nodes) in enumerate(comps)
        for u in nodes
            comp_id[u] = cid
        end
    end
    return comps, comp_id
end

# Factorise SPD grounded Laplacian cleanly (Cholesky with LU fallback for extreme contrast)
function _factor_spd(A::SparseMatrixCSC{Float64, Int})
    S = Symmetric(A)
    F = cholesky(S; check = false)
    return issuccess(F) ? F : lu(A)
end

# ------------------------------------------------------------------------------
# Exact Effective Resistance & Commute-Time Distance
# ------------------------------------------------------------------------------

"""
    effective_resistance(W::AbstractMatrix{<:Real}, src::Integer, dst::Integer) -> Float64
    effective_resistance(surf::ResistanceSurface, src, dst;
                         directions=8, combine=:harmonic) -> Float64

Compute the exact pairwise effective resistance `R_eff(src, dst)` (McRae et al. 2008) by
solving the strictly positive-definite grounded combinatorial Laplacian system
`L_g v = e_src` (with `v[dst] = 0`).

Returns `0.0` when `src == dst` and `Inf` when `src` and `dst` lie in disconnected
components.
"""
function effective_resistance(W::AbstractMatrix{<:Real}, src::Integer, dst::Integer)
    Wc = _check_symmetric_conductance(W)
    n = size(Wc, 1)
    s = Int(src)
    t = Int(dst)
    (1 <= s <= n) || throw(ResistanceDomainError(:src, src, "src $src out of bounds 1:$n"))
    (1 <= t <= n) || throw(ResistanceDomainError(:dst, dst, "dst $dst out of bounds 1:$n"))
    s == t && return 0.0

    comps, comp_id = _positive_components(Wc)
    comp_id[s] == comp_id[t] || return Inf

    c_nodes = comps[comp_id[s]]
    L = graph_laplacian(Wc)
    keep = Int[u for u in c_nodes if u != t]
    pos_s = findfirst(==(s), keep)
    L_g = L[keep, keep]
    rhs = zeros(Float64, length(keep))
    rhs[pos_s] = 1.0
    v = _factor_spd(L_g) \ rhs
    return max(0.0, Float64(v[pos_s]))
end

function effective_resistance(
        surf::ResistanceSurface, src, dst;
        directions::Int = 8, combine::Symbol = :harmonic
    )
    s = _resolve_cell(surf, src)
    t = _resolve_cell(surf, dst)
    if !isfinite(surf.resistance[s]) || !isfinite(surf.resistance[t])
        return s == t ? 0.0 : Inf
    end
    s == t && return 0.0
    W = conductance_graph(surf; directions, combine)
    return effective_resistance(W, s, t)
end

"""
    pairwise_resistance_matrix(W::AbstractMatrix{<:Real},
                               nodes::AbstractVector{<:Integer}) -> Matrix{Float64}
    pairwise_resistance_matrix(surf::ResistanceSurface, nodes;
                               directions=8, combine=:harmonic) -> Matrix{Float64}

Compute the exact `K × K` symmetric matrix of pairwise effective resistances among `nodes`
using a single sparse Cholesky factorisation per connected component. Disconnected node
pairs receive `Inf`.
"""
function pairwise_resistance_matrix(
        W::AbstractMatrix{<:Real},
        nodes::AbstractVector{<:Integer}
    )
    Wc = _check_symmetric_conductance(W)
    n = size(Wc, 1)
    k = length(nodes)
    k >= 1 || throw(ArgumentError("nodes must be non-empty"))
    idx = Int[Int(u) for u in nodes]
    for u in idx
        (1 <= u <= n) || throw(ResistanceDomainError(:nodes, u, "node $u out of 1:$n"))
    end

    Rmat = fill(Inf, k, k)
    for i in 1:k
        Rmat[i, i] = 0.0
    end
    k == 1 && return Rmat

    comps, comp_id = _positive_components(Wc)
    L = graph_laplacian(Wc)

    # Group focal indices by connected component
    by_comp = Dict{Int, Vector{Int}}()
    for i in 1:k
        cid = comp_id[idx[i]]
        push!(get!(by_comp, cid, Int[]), i)
    end

    for (cid, focal_positions) in by_comp
        # Unique graph nodes among focal positions in this component
        unique_nodes = unique(Int[idx[p] for p in focal_positions])
        if length(unique_nodes) == 1
            for a in focal_positions, b in focal_positions
                Rmat[a, b] = 0.0
            end
            continue
        end
        c_nodes = comps[cid]
        ground = unique_nodes[end]
        keep = Int[u for u in c_nodes if u != ground]
        pos_in_keep = Dict{Int, Int}(u => i for (i, u) in enumerate(keep))
        L_g = L[keep, keep]
        F = _factor_spd(L_g)

        # Solve L_g * G_col = e_u for every focal node u != ground
        m_u = length(unique_nodes)
        G_sub = zeros(Float64, m_u, m_u)
        rhs = zeros(Float64, length(keep))
        for a in 1:(m_u - 1)
            pa = pos_in_keep[unique_nodes[a]]
            fill!(rhs, 0.0)
            rhs[pa] = 1.0
            sol = F \ rhs
            for b in 1:(m_u - 1)
                G_sub[b, a] = sol[pos_in_keep[unique_nodes[b]]]
            end
        end
        # Fill pairwise resistance via exact Green's identity: R(a, b) = G_aa + G_bb - 2 G_ab
        node_to_local = Dict{Int, Int}(u => i for (i, u) in enumerate(unique_nodes))
        for a_pos in focal_positions, b_pos in focal_positions
            la = node_to_local[idx[a_pos]]
            lb = node_to_local[idx[b_pos]]
            if la == lb
                Rmat[a_pos, b_pos] = 0.0
            else
                val = G_sub[la, la] + G_sub[lb, lb] - 2.0 * G_sub[la, lb]
                Rmat[a_pos, b_pos] = max(0.0, val)
            end
        end
    end
    # Exact symmetry
    for j in 1:k, i in (j + 1):k
        avg = 0.5 * (Rmat[i, j] + Rmat[j, i])
        Rmat[i, j] = avg
        Rmat[j, i] = avg
    end
    return Rmat
end

function pairwise_resistance_matrix(
        surf::ResistanceSurface, nodes::AbstractVector;
        directions::Int = 8, combine::Symbol = :harmonic
    )
    k = length(nodes)
    k >= 1 || throw(ArgumentError("nodes must be non-empty"))
    idx = Int[_resolve_cell(surf, u) for u in nodes]
    W = conductance_graph(surf; directions, combine)
    return pairwise_resistance_matrix(W, idx)
end

"""
    commute_distance(W::AbstractMatrix{<:Real}, src::Integer, dst::Integer) -> Float64
    commute_distance(surf::ResistanceSurface, src, dst;
                     directions=8, combine=:harmonic) -> Float64

Compute the exact random-walk commute-time distance `C(src, dst) = vol(G) * R_eff(src, dst)`
where `vol(G) = ∑_{u, v} W[u, v]` (Chandra et al. 1996; matching R
`gdistance::commuteDistance`).
"""
function commute_distance(W::AbstractMatrix{<:Real}, src::Integer, dst::Integer)
    Wc = _check_symmetric_conductance(W)
    vol = sum(Wc)
    r = effective_resistance(Wc, src, dst)
    return r == 0.0 ? 0.0 : (isinf(r) ? Inf : vol * r)
end

function commute_distance(
        surf::ResistanceSurface, src, dst;
        directions::Int = 8, combine::Symbol = :harmonic
    )
    s = _resolve_cell(surf, src)
    t = _resolve_cell(surf, dst)
    W = conductance_graph(surf; directions, combine)
    return commute_distance(W, s, t)
end

"""
    pairwise_commute_matrix(W::AbstractMatrix{<:Real},
                            nodes::AbstractVector{<:Integer}) -> Matrix{Float64}
    pairwise_commute_matrix(surf::ResistanceSurface, nodes;
                            directions=8, combine=:harmonic) -> Matrix{Float64}

Compute the exact `K × K` matrix of pairwise commute-time distances
`C[i, j] = vol(G) * R_eff(nodes[i], nodes[j])`.
"""
function pairwise_commute_matrix(
        W::AbstractMatrix{<:Real},
        nodes::AbstractVector{<:Integer}
    )
    Wc = _check_symmetric_conductance(W)
    vol = sum(Wc)
    R = pairwise_resistance_matrix(Wc, nodes)
    C = similar(R)
    @inbounds for idx in eachindex(R)
        v = R[idx]
        C[idx] = v == 0.0 ? 0.0 : (isinf(v) ? Inf : vol * v)
    end
    return C
end

function pairwise_commute_matrix(
        surf::ResistanceSurface, nodes::AbstractVector;
        directions::Int = 8, combine::Symbol = :harmonic
    )
    idx = Int[_resolve_cell(surf, u) for u in nodes]
    W = conductance_graph(surf; directions, combine)
    return pairwise_commute_matrix(W, idx)
end

# ------------------------------------------------------------------------------
# Current Density & Omnidirectional Pinch-Point Maps (McRae et al. 2008)
# ------------------------------------------------------------------------------

"""
    CurrentMap

Immutable result of [`current_density_map`](@ref).

Fields:
- `current::Matrix{Float64}`: `ny × nx` node current density map (1 A total current injected
  across `sources` and extracted at `targets`, revealing pinch-points and bottlenecks).
- `voltage::Matrix{Float64}`: `ny × nx` node voltage map (`0.0` at `targets`,
  `effective_resistance` at `sources`, `NaN` in disconnected/barrier regions).
- `effective_resistance::Float64`: effective resistance between the `sources` and `targets`
  electrodes (`Inf` if disconnected).
- `sources::Vector{Int}`: linear indices of source cells.
- `targets::Vector{Int}`: linear indices of target cells.
"""
struct CurrentMap
    current::Matrix{Float64}
    voltage::Matrix{Float64}
    effective_resistance::Float64
    sources::Vector{Int}
    targets::Vector{Int}
end

"""
    OmnidirectionalCurrentMap

Immutable result of [`omnidirectional_current_map`](@ref).

Fields:
- `current::Matrix{Float64}`: mean omnidirectional current density across all wall-to-wall
  or perimeter solves.
- `directional_maps::Dict{Symbol,Matrix{Float64}}`: individual directional current maps
  (for example `:north_south`, `:west_east`).
- `effective_resistances::Dict{Symbol,Float64}`: effective resistance for each solve.
"""
struct OmnidirectionalCurrentMap
    current::Matrix{Float64}
    directional_maps::Dict{Symbol, Matrix{Float64}}
    effective_resistances::Dict{Symbol, Float64}
end

function _resolve_node_set(surf::ResistanceSurface, spec)
    if spec isa Integer || spec isa Tuple{Integer, Integer} || spec isa CartesianIndex{2}
        return Int[_resolve_cell(surf, spec)]
    elseif spec isa AbstractVector
        isempty(spec) &&
            throw(ArgumentError("source/target node specification must be non-empty"))
        return unique(Int[_resolve_cell(surf, s) for s in spec])
    else
        throw(ArgumentError("node specification must be a cell index, (row, col) tuple, or vector thereof"))
    end
end

function _solve_circuit_current(
        W::SparseMatrixCSC{Float64, Int},
        sources::Vector{Int},
        targets::Vector{Int}
    )
    n = size(W, 1)
    S_set = Set{Int}(sources)
    T_set = Set{Int}(targets)
    isempty(intersect(S_set, T_set)) ||
        throw(GraphTopologyError("source and target node sets must be disjoint"))

    comps, comp_id = _positive_components(W)
    # Identify components containing BOTH at least one source and at least one target
    src_comps = Set{Int}(comp_id[u] for u in sources)
    tgt_comps = Set{Int}(comp_id[u] for u in targets)
    active_comps = intersect(src_comps, tgt_comps)

    V_raw = fill(NaN, n)
    if isempty(active_comps)
        return zeros(Float64, n), V_raw, Inf
    end

    L = graph_laplacian(W)
    # Set short-circuited unit voltage: v = 1 on active S, v = 0 on active T, solve on interior U
    active_nodes = Int[]
    for cid in active_comps
        append!(active_nodes, comps[cid])
    end
    active_S = Int[u for u in active_nodes if u in S_set]
    active_T = Int[u for u in active_nodes if u in T_set]
    active_U = Int[u for u in active_nodes if !(u in S_set) && !(u in T_set)]

    for u in active_S
        V_raw[u] = 1.0
    end
    for u in active_T
        V_raw[u] = 0.0
    end

    if !isempty(active_U)
        L_UU = L[active_U, active_U]
        rhs = -Vector{Float64}(L[active_U, active_S] * ones(Float64, length(active_S)))
        v_U = _factor_spd(L_UU) \ rhs
        for (i, u) in enumerate(active_U)
            V_raw[u] = clamp(Float64(v_U[i]), 0.0, 1.0)
        end
    end

    # Total current exiting S at unit potential difference: I_unit = ∑_{u ∈ S} (L v)_u
    # = ∑_{u ∈ S, v ∉ S} W[u, v] * (1 - v_v)
    rv = rowvals(W)
    nz = nonzeros(W)
    I_unit = 0.0
    for u in active_S
        for ptr in nzrange(W, u)
            v = rv[ptr]
            w = nz[ptr]
            if w > 0.0 && isfinite(V_raw[v])
                I_unit += w * (V_raw[u] - V_raw[v])
            end
        end
    end

    if I_unit <= 0.0 || !isfinite(I_unit)
        return zeros(Float64, n), fill(NaN, n), Inf
    end

    R_eff = 1.0 / I_unit
    # Rescale voltages so total injected current is exactly 1.0 A (v_S = R_eff, v_T = 0)
    V = fill(NaN, n)
    for u in active_nodes
        V[u] = V_raw[u] * R_eff
    end

    # Exact Kirchhoff node current density:
    # For each node u: net external current i_ext[u] = ∑_v W[u, v] (V[u] - V[v]);
    # total branch flow magnitude sum_abs[u] = ∑_v W[u, v] |V[u] - V[v]|;
    # node current = 0.5 * (|i_ext[u]| + sum_abs[u]).
    # Interior nodes have i_ext = 0 => 0.5 * sum_abs[u]; 1 A source/target => 1.0 A.
    curr = zeros(Float64, n)
    for u in active_nodes
        vu = V[u]
        i_ext = 0.0
        s_abs = 0.0
        for ptr in nzrange(W, u)
            v = rv[ptr]
            w = nz[ptr]
            if w > 0.0 && isfinite(V[v])
                flow = w * (vu - V[v])
                i_ext += flow
                s_abs += abs(flow)
            end
        end
        # For interior nodes, i_ext is numerically ~0; zero tiny roundoff
        if !(u in S_set) && !(u in T_set)
            curr[u] = 0.5 * s_abs
        else
            curr[u] = 0.5 * (abs(i_ext) + s_abs)
        end
    end
    return curr, V, R_eff
end

"""
    current_density_map(surf::ResistanceSurface, sources, targets;
                        directions=8, combine=:harmonic) -> CurrentMap

Solve Kirchhoff's circuit equations `L v = i_ext` on `surf` (McRae et al. 2008) with 1 A
injected across `sources` (equipotential source electrode) and extracted at `targets`
(grounded electrode), returning exact node voltages, branch-derived current density, and
effective resistance.
"""
function current_density_map(
        surf::ResistanceSurface, sources, targets;
        directions::Int = 8, combine::Symbol = :harmonic
    )
    src_vec = _resolve_node_set(surf, sources)
    tgt_vec = _resolve_node_set(surf, targets)
    W = conductance_graph(surf; directions, combine)
    curr_vec, volt_vec, r_eff = _solve_circuit_current(W, src_vec, tgt_vec)
    ny, nx = size(surf.resistance)
    return CurrentMap(
        reshape(curr_vec, ny, nx), reshape(volt_vec, ny, nx), r_eff,
        src_vec, tgt_vec
    )
end

"""
    omnidirectional_current_map(surf::ResistanceSurface;
                                directions=8, combine=:harmonic,
                                boundary_pairs=:cardinal) -> OmnidirectionalCurrentMap

Compute wall-to-wall omnidirectional circuit current density (Pelletier et al. 2014; McRae
et al. 2016) to identify landscape-wide movement pinch-points without imposing focal node
locations.

- `boundary_pairs = :cardinal` (default): solves `:north_south` (top row to bottom row) and
  `:west_east` (left column to right column) wall-to-wall circuits and averages them.
- `boundary_pairs = :cardinal_diagonal`: adds corner-to-corner `:nw_se` and `:ne_sw`
  solves.
"""
function omnidirectional_current_map(
        surf::ResistanceSurface;
        directions::Int = 8,
        combine::Symbol = :harmonic,
        boundary_pairs::Symbol = :cardinal
    )
    boundary_pairs in (:cardinal, :cardinal_diagonal) ||
        throw(ArgumentError("boundary_pairs must be :cardinal or :cardinal_diagonal, got :$boundary_pairs"))
    ny, nx = size(surf.resistance)
    (ny >= 2 && nx >= 2) ||
        throw(
        ResistanceDomainError(
            :resistance, (ny, nx),
            "omnidirectional_current_map requires at least a 2 x 2 surface"
        )
    )
    W = conductance_graph(surf; directions, combine)
    R = surf.resistance

    north = Int[cell_index(surf, 1, c) for c in 1:nx if isfinite(R[1, c])]
    south = Int[cell_index(surf, ny, c) for c in 1:nx if isfinite(R[ny, c])]
    west = Int[cell_index(surf, r, 1) for r in 1:ny if isfinite(R[r, 1])]
    east = Int[cell_index(surf, r, nx) for r in 1:ny if isfinite(R[r, nx])]

    specs = Pair{Symbol, Tuple{Vector{Int}, Vector{Int}}}[
        :north_south => (north, south),
        :west_east => (west, east),
    ]
    if boundary_pairs === :cardinal_diagonal
        q_r = max(1, div(ny, 3))
        q_c = max(1, div(nx, 3))
        nw = unique(
            vcat(
                Int[cell_index(surf, 1, c) for c in 1:q_c if isfinite(R[1, c])],
                Int[cell_index(surf, r, 1) for r in 1:q_r if isfinite(R[r, 1])]
            )
        )
        se = unique(
            vcat(
                Int[
                    cell_index(surf, ny, c)
                        for c in (nx - q_c + 1):nx if isfinite(R[ny, c])
                ],
                Int[
                    cell_index(surf, r, nx)
                        for r in (ny - q_r + 1):ny if isfinite(R[r, nx])
                ]
            )
        )
        ne = unique(
            vcat(
                Int[
                    cell_index(surf, 1, c)
                        for c in (nx - q_c + 1):nx if isfinite(R[1, c])
                ],
                Int[cell_index(surf, r, nx) for r in 1:q_r if isfinite(R[r, nx])]
            )
        )
        sw = unique(
            vcat(
                Int[cell_index(surf, ny, c) for c in 1:q_c if isfinite(R[ny, c])],
                Int[
                    cell_index(surf, r, 1)
                        for r in (ny - q_r + 1):ny if isfinite(R[r, 1])
                ]
            )
        )
        push!(specs, :nw_se => (nw, se))
        push!(specs, :ne_sw => (ne, sw))
    end

    dir_maps = Dict{Symbol, Matrix{Float64}}()
    dir_res = Dict{Symbol, Float64}()
    acc = zeros(Float64, ny, nx)
    n_valid = 0
    for (lbl, (s_nodes, t_nodes)) in specs
        if isempty(s_nodes) || isempty(t_nodes)
            dir_maps[lbl] = zeros(Float64, ny, nx)
            dir_res[lbl] = Inf
            continue
        end
        cv, _, reff = _solve_circuit_current(W, s_nodes, t_nodes)
        cm = reshape(cv, ny, nx)
        dir_maps[lbl] = cm
        dir_res[lbl] = reff
        if isfinite(reff)
            acc .+= cm
            n_valid += 1
        end
    end
    mean_curr = n_valid > 0 ? (acc ./ n_valid) : acc
    return OmnidirectionalCurrentMap(mean_curr, dir_maps, dir_res)
end

# ------------------------------------------------------------------------------
# Open Resistor Networks, Kron Reduction (Schur Complement), & Boundary Gluing
# ------------------------------------------------------------------------------

"""
    OpenResistanceNetwork(name, conductance; node_names=nothing, terminals=Dict())

Immutable passive linear resistor network with named boundary terminals, supporting exact
Schur-complement (Kron) reduction and boundary gluing across external ports.

Fields:
- `name::Symbol`: network label.
- `node_names::Vector{Symbol}`: distinct node identifiers (length `N`).
- `conductance::SparseMatrixCSC{Float64,Int}`: symmetric `N × N` nonnegative conductance
  matrix with zero diagonal.
- `terminals::Dict{Symbol,Vector{Int}}`: named boundary port sets mapping port labels (for
  example `:west`, `:east`) to ordered vectors of distinct vertex indices in `1:N`.

Supports exact Kron reduction ([`schur_complement_network`](@ref)) and boundary gluing
([`glue_resistance_networks`](@ref)), both preserving exact pairwise effective resistances
across all external boundary terminals.
"""
struct OpenResistanceNetwork
    name::Symbol
    node_names::Vector{Symbol}
    conductance::SparseMatrixCSC{Float64, Int}
    terminals::Dict{Symbol, Vector{Int}}

    function OpenResistanceNetwork(
            name::Union{Symbol, AbstractString},
            conductance::AbstractMatrix{<:Real};
            node_names::Union{Nothing, AbstractVector} = nothing,
            terminals::AbstractDict = Dict{Symbol, Vector{Int}}()
        )
        Wc = _check_symmetric_conductance(conductance)
        N = size(Wc, 1)
        nnames = if node_names === nothing
            Symbol[Symbol(:v_, i) for i in 1:N]
        else
            length(node_names) == N ||
                throw(GraphTopologyError("node_names has length $(length(node_names)), expected $N"))
            out = Symbol[Symbol(x) for x in node_names]
            allunique(out) || throw(GraphTopologyError("node_names must be distinct"))
            out
        end
        name_to_idx = Dict{Symbol, Int}(nm => i for (i, nm) in enumerate(nnames))
        tdict = Dict{Symbol, Vector{Int}}()
        for (k, v) in pairs(terminals)
            ksym = Symbol(k)
            idxs = Int[]
            for item in v
                idx = if item isa Integer
                    Int(item)
                elseif item isa Symbol || item isa AbstractString
                    s = Symbol(item)
                    haskey(name_to_idx, s) ||
                        throw(GraphTopologyError("terminal node :$s not found in node_names"))
                    name_to_idx[s]
                else
                    throw(ArgumentError("terminal entries must be Int or Symbol, got $(typeof(item))"))
                end
                (1 <= idx <= N) ||
                    throw(GraphTopologyError("terminal index $idx out of bounds 1:$N"))
                push!(idxs, idx)
            end
            allunique(idxs) ||
                throw(GraphTopologyError("terminal port :$ksym contains duplicate indices"))
            tdict[ksym] = idxs
        end
        return new(Symbol(name), nnames, Wc, tdict)
    end
end

"""
    boundary_nodes(net::OpenResistanceNetwork) -> Vector{Int}

Return the sorted vector of unique vertex indices belonging to at least one boundary
terminal port of `net`.
"""
function boundary_nodes(net::OpenResistanceNetwork)
    seen = Set{Int}()
    for v in values(net.terminals)
        for u in v
            push!(seen, u)
        end
    end
    return sort!(collect(seen))
end

"""
    open_network_from_surface(surf::ResistanceSurface;
                              name=:surface, directions=8, combine=:harmonic,
                              ports=(:west, :east)) -> OpenResistanceNetwork

Wrap a [`ResistanceSurface`](@ref) conductance graph as an [`OpenResistanceNetwork`](@ref)
with named border terminal ports selected from `(:west, :east, :north, :south)`.

The `:north` and `:south` border ports respect `surf.orientation`: `:north` is row `1` when
`surf.orientation === :north_up` and row `ny` when `surf.orientation` is `:south_up` or
`nothing` (and `:south` is the opposite border row).
"""
function open_network_from_surface(
        surf::ResistanceSurface;
        name::Union{Symbol, AbstractString} = :surface,
        directions::Int = 8,
        combine::Symbol = :harmonic,
        ports = (:west, :east)
    )
    ny, nx = size(surf.resistance)
    W = conductance_graph(surf; directions, combine)
    prefix = String(name)
    nnames = Symbol[Symbol(prefix, :_, r, :_, c) for c in 1:nx for r in 1:ny]
    north_row = surf.orientation === :north_up ? 1 : ny
    south_row = surf.orientation === :north_up ? ny : 1
    tdict = Dict{Symbol, Vector{Int}}()
    for p in ports
        psym = Symbol(p)
        if psym === :west
            tdict[:west] = Int[cell_index(surf, r, 1) for r in 1:ny]
        elseif psym === :east
            tdict[:east] = Int[cell_index(surf, r, nx) for r in 1:ny]
        elseif psym === :north
            tdict[:north] = Int[cell_index(surf, north_row, c) for c in 1:nx]
        elseif psym === :south
            tdict[:south] = Int[cell_index(surf, south_row, c) for c in 1:nx]
        else
            throw(ArgumentError("unknown border port :$psym; expected :west, :east, :north, or :south"))
        end
    end
    return OpenResistanceNetwork(Symbol(name), W; node_names = nnames, terminals = tdict)
end

"""
    schur_complement_network(net::OpenResistanceNetwork;
                             keep_nodes=boundary_nodes(net),
                             name=Symbol(net.name, :_kron)) -> OpenResistanceNetwork

Perform exact **Kron reduction** (Schur complement of the combinatorial Laplacian) on
`net`, eliminating all interior vertices `I = V \\ B` while preserving the exact effective
resistance and Dirichlet-to-Neumann boundary response across every pair of kept vertices
`B = keep_nodes`:

```math
L_{\\mathrm{red}} = L_{BB} - L_{BI} L_{II}^{-1} L_{IB}.
```

Interior connected components with no edge to `B` carry zero boundary current and are
dropped cleanly without singularity.
"""
function schur_complement_network(
        net::OpenResistanceNetwork;
        keep_nodes::AbstractVector{<:Integer} = boundary_nodes(net),
        name::Union{Symbol, AbstractString} = Symbol(
            net.name,
            :_kron
        )
    )
    N = length(net.node_names)
    B = unique(Int[Int(u) for u in keep_nodes])
    isempty(B) &&
        throw(GraphTopologyError("schur_complement_network requires at least one kept boundary node"))
    for u in B
        (1 <= u <= N) || throw(GraphTopologyError("kept node $u out of bounds 1:$N"))
    end
    B_set = Set{Int}(B)
    I_all = Int[u for u in 1:N if !(u in B_set)]
    L = graph_laplacian(net.conductance)

    k = length(B)
    L_red = Matrix{Float64}(L[B, B])

    if !isempty(I_all)
        # Keep only interior nodes that lie in a connected component touching B
        comps, comp_id = _positive_components(net.conductance)
        b_comps = Set{Int}(comp_id[u] for u in B)
        I_conn = Int[u for u in I_all if comp_id[u] in b_comps]
        if !isempty(I_conn)
            L_II = L[I_conn, I_conn]
            L_IB = Matrix{Float64}(L[I_conn, B])
            F = _factor_spd(L_II)
            X = F \ L_IB
            L_red .-= transpose(L_IB) * X
        end
    end

    # Symmetrise and extract reduced conductance matrix W_red[i, j] = -L_red[i, j] (i != j)
    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    for j in 1:k, i in (j + 1):k
        w = -0.5 * (L_red[i, j] + L_red[j, i])
        if w > 1.0e-13
            push!(I_idx, i)
            push!(J_idx, j)
            push!(V_val, w)
            push!(I_idx, j)
            push!(J_idx, i)
            push!(V_val, w)
        end
    end
    W_red = sparse(I_idx, J_idx, V_val, k, k)
    old_to_new = Dict{Int, Int}(u => i for (i, u) in enumerate(B))
    new_names = Symbol[net.node_names[u] for u in B]
    new_terms = Dict{Symbol, Vector{Int}}()
    for (p, nodes) in net.terminals
        mapped = Int[old_to_new[u] for u in nodes if haskey(old_to_new, u)]
        isempty(mapped) || (new_terms[p] = mapped)
    end
    return OpenResistanceNetwork(
        Symbol(name), W_red; node_names = new_names,
        terminals = new_terms
    )
end

function _resolve_net_node(net::OpenResistanceNetwork, item)
    if item isa Integer
        idx = Int(item)
        (1 <= idx <= length(net.node_names)) ||
            throw(GraphTopologyError("node index $idx out of bounds for network :$(net.name)"))
        return idx
    elseif item isa Symbol || item isa AbstractString
        sym = Symbol(item)
        idx = findfirst(==(sym), net.node_names)
        idx === nothing &&
            throw(GraphTopologyError("node :$sym not found in network :$(net.name)"))
        return idx
    else
        throw(ArgumentError("gluing pairing endpoints must be Int or Symbol"))
    end
end

"""
    glue_resistance_networks(net1::OpenResistanceNetwork, net2::OpenResistanceNetwork,
                             pairings; name=Symbol(net1.name, :_, net2.name),
                             keep_shared_ports=false) -> OpenResistanceNetwork

Glue two [`OpenResistanceNetwork`](@ref)s along paired boundary terminals by merging paired
vertices and summing parallel conductances (`L_glued = P1' L1 P1 + P2' L2 P2`, where `P1`
and `P2` are the vertex-incidence maps onto the merged vertex set).

`pairings` may be:
- A port pair `port1::Symbol => port2::Symbol` (for example `:east => :west`), pairing
  `net1.terminals[port1][k]` with `net2.terminals[port2][k]` in order; or
- A vector of vertex pairs `[(u1, v2), ...]` specified by vertex index or `Symbol` name.

Passing `pairings = []` forms the disjoint union of the two networks.
"""
function glue_resistance_networks(
        net1::OpenResistanceNetwork,
        net2::OpenResistanceNetwork,
        pairings;
        name::Union{Symbol, AbstractString} = Symbol(
            net1.name, :_,
            net2.name
        ),
        keep_shared_ports::Bool = false
    )
    N1 = length(net1.node_names)
    N2 = length(net2.node_names)
    internalised_ports1 = Set{Symbol}()
    internalised_ports2 = Set{Symbol}()

    idx_pairs = Tuple{Int, Int}[]
    if pairings isa Pair{Symbol, Symbol}
        p1, p2 = first(pairings), last(pairings)
        haskey(net1.terminals, p1) ||
            throw(GraphTopologyError("port :$p1 not found in network :$(net1.name)"))
        haskey(net2.terminals, p2) ||
            throw(GraphTopologyError("port :$p2 not found in network :$(net2.name)"))
        v1 = net1.terminals[p1]
        v2 = net2.terminals[p2]
        length(v1) == length(v2) ||
            throw(GraphTopologyError("port :$p1 (len $(length(v1))) and port :$p2 (len $(length(v2))) have mismatched lengths"))
        for k in eachindex(v1)
            push!(idx_pairs, (v1[k], v2[k]))
        end
        push!(internalised_ports1, p1)
        push!(internalised_ports2, p2)
    else
        for item in pairings
            u1 = _resolve_net_node(net1, item[1])
            v2 = _resolve_net_node(net2, item[2])
            push!(idx_pairs, (u1, v2))
        end
    end

    # Disjoint-set union over the N1 + N2 vertices to support arbitrary vertex identifications
    total_raw = N1 + N2
    parent = collect(1:total_raw)
    function find_root(x::Int)
        r = x
        while parent[r] != r
            r = parent[r]
        end
        cur = x
        while parent[cur] != r
            nxt = parent[cur]
            parent[cur] = r
            cur = nxt
        end
        return r
    end
    for (u1, v2) in idx_pairs
        r1 = find_root(u1)
        r2 = find_root(N1 + v2)
        if r1 != r2
            lo, hi = r1 < r2 ? (r1, r2) : (r2, r1)
            parent[hi] = lo
        end
    end

    # Assign contiguous indices 1:N_new ordered by smallest representative
    root_to_new = Dict{Int, Int}()
    map1 = Vector{Int}(undef, N1)
    map2 = Vector{Int}(undef, N2)
    new_names = Symbol[]
    used_names = Set{Symbol}()

    function unique_name(base::Symbol)
        if !(base in used_names)
            push!(used_names, base)
            return base
        end
        k = 2
        while true
            cand = Symbol(base, :_, k)
            if !(cand in used_names)
                push!(used_names, cand)
                return cand
            end
            k += 1
        end
        return
    end

    for i in 1:N1
        r = find_root(i)
        if !haskey(root_to_new, r)
            push!(new_names, unique_name(net1.node_names[i]))
            root_to_new[r] = length(new_names)
        end
        map1[i] = root_to_new[r]
    end
    for j in 1:N2
        r = find_root(N1 + j)
        if !haskey(root_to_new, r)
            push!(new_names, unique_name(net2.node_names[j]))
            root_to_new[r] = length(new_names)
        end
        map2[j] = root_to_new[r]
    end
    N_new = length(new_names)

    # Sum conductances onto quotient vertices (parallel resistors add conductances; self-loops drop)
    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    rv1 = rowvals(net1.conductance)
    nz1 = nonzeros(net1.conductance)
    for col in 1:N1
        c_new = map1[col]
        for ptr in nzrange(net1.conductance, col)
            r_new = map1[rv1[ptr]]
            r_new == c_new && continue
            push!(I_idx, r_new)
            push!(J_idx, c_new)
            push!(V_val, nz1[ptr])
        end
    end
    rv2 = rowvals(net2.conductance)
    nz2 = nonzeros(net2.conductance)
    for col in 1:N2
        c_new = map2[col]
        for ptr in nzrange(net2.conductance, col)
            r_new = map2[rv2[ptr]]
            r_new == c_new && continue
            push!(I_idx, r_new)
            push!(J_idx, c_new)
            push!(V_val, nz2[ptr])
        end
    end
    W_new = sparse(I_idx, J_idx, V_val, N_new, N_new)

    # Merge remaining external terminal ports
    new_terms = Dict{Symbol, Vector{Int}}()
    for (p, nodes) in net1.terminals
        (!keep_shared_ports && p in internalised_ports1) && continue
        mapped = unique(Int[map1[u] for u in nodes])
        new_terms[p] = mapped
    end
    for (p, nodes) in net2.terminals
        (!keep_shared_ports && p in internalised_ports2) && continue
        mapped = unique(Int[map2[u] for u in nodes])
        if haskey(new_terms, p)
            new_terms[p] = unique(vcat(new_terms[p], mapped))
        else
            new_terms[p] = mapped
        end
    end
    return OpenResistanceNetwork(
        Symbol(name), W_new; node_names = new_names,
        terminals = new_terms
    )
end

# ------------------------------------------------------------------------------
# Resistance-to-Migration Markov Dispersal Matrices
# ------------------------------------------------------------------------------

"""
    resistance_to_migration_matrix(R_mat::AbstractMatrix{<:Real};
                                   alpha::Real = 1.0,
                                   stay_min::Real = 0.0,
                                   orientation::Symbol = :column) -> Matrix{Float64}
    resistance_to_migration_matrix(surf::ResistanceSurface, nodes::AbstractVector;
                                   alpha::Real = 1.0, stay_min::Real = 0.0,
                                   orientation::Symbol = :column,
                                   directions::Int = 8, combine::Symbol = :harmonic) -> Matrix{Float64}
    resistance_to_migration_matrix(net::OpenResistanceNetwork,
                                   nodes::AbstractVector = boundary_nodes(net);
                                   alpha::Real = 1.0, stay_min::Real = 0.0,
                                   orientation::Symbol = :column) -> Matrix{Float64}

Convert a `d × d` nonnegative pairwise effective-resistance (or least-cost distance) matrix
`R_mat` (with `Inf` permitted for disconnected patch pairs) into an exact stochastic Markov
dispersal matrix `M` using an exponential off-diagonal dispersal kernel `w = exp(-α R)`
and minimum philopatry (self-retention) floor `stay_min ∈ [0, 1]`.

For each source deme `k` with off-diagonal kernel weights `w_l = exp(-α R_lk)` (`0` when
`R_lk == Inf`) and total off-diagonal affinity `s_k = ∑_{l ≠ k} w_l`:
- If `s_k == 0`, the deme is completely isolated: `M[k, k] = 1.0` and all off-diagonal
  entries for source `k` are `0.0`.
- Otherwise, total emigration probability is `m_k = (1 - stay_min) * s_k / (s_k + 1)`, so
  self-retention is `M[k, k] = 1 - m_k ≥ stay_min` (reducing smoothly to `1 / (s_k + 1)`
  when `stay_min = 0` and to `1.0` as `R → ∞`), and off-diagonal dispersal probabilities
  are `m_k * w_l / s_k = (1 - stay_min) * w_l / (s_k + 1)`.

Keywords:
- `alpha::Real = 1.0`: nonnegative resistance decay rate (`α ≥ 0`).
- `stay_min::Real = 0.0`: minimum diagonal self-retention probability in `[0, 1]`.
- `orientation::Symbol = :column`:
  - `:column` (default): column-stochastic forward dispersal matrix (`sum(M[:, j]) == 1.0`,
    `M[i, j]` is movement from `j` to `i`, matching `ProjectionModels` and
    `AdaptiveManagement`).
  - `:row`: row-stochastic migration matrix (`sum(M[i, :]) == 1.0`, `M[i, j]` is movement
    between `i` and `j`, matching backward migration matrices in `EffectivePopulationSize`).

Convenience overloads compute [`pairwise_resistance_matrix`](@ref) directly from a
[`ResistanceSurface`](@ref) or an [`OpenResistanceNetwork`](@ref) before converting.
"""
function resistance_to_migration_matrix(
        R_mat::AbstractMatrix{<:Real};
        alpha::Real = 1.0,
        stay_min::Real = 0.0,
        orientation::Symbol = :column
    )
    d, m = size(R_mat)
    (d >= 1 && d == m) ||
        throw(
        ResistanceDomainError(
            :R_mat, size(R_mat),
            "R_mat must be a non-empty square matrix, got size $(size(R_mat))"
        )
    )
    af = Float64(alpha)
    (isfinite(af) && af >= 0.0) ||
        throw(ArgumentError("alpha must be finite and nonnegative, got $alpha"))
    sm = Float64(stay_min)
    (isfinite(sm) && 0.0 <= sm <= 1.0) ||
        throw(ArgumentError("stay_min must lie in [0, 1], got $stay_min"))
    orientation in (:column, :row) ||
        throw(ArgumentError("orientation must be :column or :row, got :$orientation"))

    @inbounds for j in 1:d, i in 1:d
        v = Float64(R_mat[i, j])
        if isnan(v) || v < 0.0
            throw(
                ResistanceDomainError(
                    :R_mat, v,
                    "R_mat[$i, $j] must lie in [0, Inf], got $v"
                )
            )
        end
    end

    M = zeros(Float64, d, d)
    raw = Vector{Float64}(undef, d)
    if orientation === :column
        @inbounds for src in 1:d
            s = 0.0
            for dst in 1:d
                if dst == src
                    raw[dst] = 0.0
                else
                    r = Float64(R_mat[src, dst])
                    w = isfinite(r) ? exp(-af * r) : 0.0
                    raw[dst] = w
                    s += w
                end
            end
            if s <= 0.0 || sm == 1.0
                M[src, src] = 1.0
            else
                m_tot = (1.0 - sm) * (s / (s + 1.0))
                M[src, src] = 1.0 - m_tot
                scale = m_tot / s
                for dst in 1:d
                    dst == src && continue
                    M[dst, src] = raw[dst] * scale
                end
            end
        end
    else
        @inbounds for src in 1:d
            s = 0.0
            for dst in 1:d
                if dst == src
                    raw[dst] = 0.0
                else
                    r = Float64(R_mat[src, dst])
                    w = isfinite(r) ? exp(-af * r) : 0.0
                    raw[dst] = w
                    s += w
                end
            end
            if s <= 0.0 || sm == 1.0
                M[src, src] = 1.0
            else
                m_tot = (1.0 - sm) * (s / (s + 1.0))
                M[src, src] = 1.0 - m_tot
                scale = m_tot / s
                for dst in 1:d
                    dst == src && continue
                    M[src, dst] = raw[dst] * scale
                end
            end
        end
    end
    return M
end

function resistance_to_migration_matrix(
        surf::ResistanceSurface,
        nodes::AbstractVector;
        alpha::Real = 1.0,
        stay_min::Real = 0.0,
        orientation::Symbol = :column,
        directions::Int = 8,
        combine::Symbol = :harmonic
    )
    R_mat = pairwise_resistance_matrix(surf, nodes; directions, combine)
    return resistance_to_migration_matrix(R_mat; alpha, stay_min, orientation)
end

function resistance_to_migration_matrix(
        net::OpenResistanceNetwork,
        nodes::AbstractVector{<:Integer} = begin
            bn = boundary_nodes(net)
            isempty(bn) ? collect(1:length(net.node_names)) : bn
        end;
        alpha::Real = 1.0,
        stay_min::Real = 0.0,
        orientation::Symbol = :column
    )
    R_mat = pairwise_resistance_matrix(net.conductance, nodes)
    return resistance_to_migration_matrix(R_mat; alpha, stay_min, orientation)
end

# ------------------------------------------------------------------------------
# Continuous-Time Diffusive Dispersal Laplacian (Circuit Conductance -> ODEs)
# ------------------------------------------------------------------------------

"""
    DispersalLaplacian

Immutable continuous-time diffusive dispersal operator returned by
[`resistance_to_dispersal_laplacian`](@ref), bridging circuit-theory effective resistance
and conductance networks directly into metacommunity ODEs ``\\dot{x} = f(x) + L x``.

Fields:
- `L::Matrix{Float64}`: `n × n` continuous-time dispersal Laplacian matrix with nonnegative
  off-diagonal dispersal rates `L[i, j] = w[i, j]` (`i ≠ j`) and nonpositive diagonal
  emigration rates `L[i, i]`.
- `conductance::Matrix{Float64}`: `n × n` off-diagonal pairwise dispersal conductance/rate
  matrix `W` (zeros on the diagonal).
- `fiedler_value::Float64`: algebraic connectivity (second-smallest eigenvalue of `-L`,
  strictly positive iff the patch network is connected).
- `spectral_gap::Float64`: relaxation spectral gap `-Re(λ₂(L)) ≥ 0` controlling
  spatial synchronisation rate across patches.
- `eigenvalues::Vector{Float64}`: real parts of the eigenvalues of `L` sorted descending
  (`0 ≈ λ₁ ≥ λ₂ ≥ ... ≥ λ_n`).
- `max_col_sum::Float64`: `maximum(abs, sum(L; dims = 1))` (mass-conservation residual).
- `max_row_sum::Float64`: `maximum(abs, sum(L; dims = 2))` (density-consensus residual).
- `is_mass_conserving::Bool`: `true` iff `sum(L; dims = 1) ≈ 0` within tolerance.
- `is_connected::Bool`: `true` iff `n == 1` or `fiedler_value > tol`.
- `mode::Symbol`: construction mode (`:symmetric`, `:column_conserving`, or `:row_zero_sum`).
- `node_names::Vector{Symbol}`: patch / terminal node labels.
- `species_laplacians::Union{Nothing, Dict{Symbol, Matrix{Float64}}}`: optional dictionary
  mapping species symbols to scaled dispersal Laplacians `s_k * L` when `species_weights`
  is supplied.
"""
struct DispersalLaplacian
    L::Matrix{Float64}
    conductance::Matrix{Float64}
    fiedler_value::Float64
    spectral_gap::Float64
    eigenvalues::Vector{Float64}
    max_col_sum::Float64
    max_row_sum::Float64
    is_mass_conserving::Bool
    is_connected::Bool
    mode::Symbol
    node_names::Vector{Symbol}
    species_laplacians::Union{Nothing, Dict{Symbol, Matrix{Float64}}}
end

Base.Matrix(d::DispersalLaplacian) = copy(d.L)
Base.size(d::DispersalLaplacian) = size(d.L)
Base.size(d::DispersalLaplacian, dim::Integer) = size(d.L, dim)
Base.:*(d::DispersalLaplacian, x::AbstractVector{<:Real}) = d.L * Float64.(x)

function _parse_species_weights(species_weights)
    species_weights === nothing && return nothing
    out = Dict{Symbol, Float64}()
    pairs_iter = if species_weights isa NamedTuple || species_weights isa AbstractDict
        pairs(species_weights)
    elseif species_weights isa AbstractVector{<:Pair}
        species_weights
    else
        throw(
            ArgumentError(
                "species_weights must be nothing, a NamedTuple, AbstractDict, or Vector{<:Pair}, " *
                    "got $(typeof(species_weights))"
            )
        )
    end
    for (k, v) in pairs_iter
        vf = Float64(v)
        (isfinite(vf) && vf >= 0.0) ||
            throw(ArgumentError("species weight for :$k must be finite and nonnegative, got $v"))
        out[Symbol(k)] = vf
    end
    return out
end

"""
    resistance_to_dispersal_laplacian(M::AbstractMatrix{<:Real};
                                      input::Symbol = :resistance,
                                      kernel::Symbol = :inverse,
                                      alpha::Real = 1.0,
                                      rate_scale::Real = 1.0,
                                      mode::Symbol = :symmetric,
                                      patch_weights = nothing,
                                      species_weights = nothing,
                                      node_names = nothing,
                                      tol::Real = 1.0e-10) -> DispersalLaplacian
    resistance_to_dispersal_laplacian(net::OpenResistanceNetwork,
                                      nodes = boundary_nodes(net);
                                      method::Symbol = :kron,
                                      kwargs...) -> DispersalLaplacian
    resistance_to_dispersal_laplacian(surf::ResistanceSurface,
                                      nodes::AbstractVector;
                                      directions::Int = 8,
                                      combine::Symbol = :harmonic,
                                      kwargs...) -> DispersalLaplacian

Convert a pairwise effective-resistance matrix (or conductance matrix) into a continuous-time
diffusive dispersal Laplacian [`DispersalLaplacian`](@ref) for metacommunity ODEs
``\\dot{x} = f(x) + L x``.

Off-diagonal dispersal rates `w[i, j]` (`i ≠ j`) are constructed from `M` as:
- `input = :resistance` (default):
  - `kernel = :inverse` (default): exact circuit conductance `w[i, j] = rate_scale / M[i, j]`
    (`0.0` when `M[i, j] == Inf`; finite off-diagonal resistances must be strictly positive);
  - `kernel = :exponential`: `w[i, j] = rate_scale * exp(-alpha * M[i, j])` (`0.0` when
    `M[i, j] == Inf`).
- `input = :conductance`: `w[i, j] = rate_scale * M[i, j]` directly (ignoring diagonal).

Diagonal entries and conservation mode (`mode`):
- `:symmetric` (default): symmetrises `W = 0.5 * (W + W')` and sets
  `L[i, i] = -∑_{j ≠ i} W[i, j]`, yielding both exact mass conservation (`sum(L; dims = 1) ≈ 0`)
  and exact uniform-density consensus (`sum(L; dims = 2) ≈ 0`).
- `:column_conserving`: optionally divides emigration from patch `j` by `patch_weights[j]`
  and sets `L[j, j] = -∑_{i ≠ j} L[i, j]`, guaranteeing exact mass conservation
  `sum(L; dims = 1) ≈ 0`.
- `:row_zero_sum`: optionally divides immigration into patch `i` by `patch_weights[i]` and
  sets `L[i, i] = -∑_{j ≠ i} L[i, j]`, guaranteeing `sum(L; dims = 2) ≈ 0` (`L * ones(n) ≈ 0`).

For an [`OpenResistanceNetwork`](@ref), `method = :kron` (default) uses exact Schur-complement
Kron reduction ([`schur_complement_network`](@ref)) onto `nodes` before forming `L`, preserving
all multi-terminal effective resistances and Kirchhoff conservation; `method = :pairwise` uses
[`pairwise_resistance_matrix`](@ref).
"""
function resistance_to_dispersal_laplacian(
        M::AbstractMatrix{<:Real};
        input::Symbol = :resistance,
        kernel::Symbol = :inverse,
        alpha::Real = 1.0,
        rate_scale::Real = 1.0,
        mode::Symbol = :symmetric,
        patch_weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
        species_weights = nothing,
        node_names::Union{Nothing, AbstractVector} = nothing,
        tol::Real = 1.0e-10
    )
    n, m = size(M)
    (n >= 1 && n == m) ||
        throw(
        ResistanceDomainError(
            :M, size(M),
            "input matrix must be non-empty and square, got $(size(M))"
        )
    )
    input in (:resistance, :conductance) ||
        throw(ArgumentError("input must be :resistance or :conductance, got :$input"))
    kernel in (:inverse, :exponential) ||
        throw(ArgumentError("kernel must be :inverse or :exponential, got :$kernel"))
    mode in (:symmetric, :column_conserving, :row_zero_sum) ||
        throw(ArgumentError("mode must be :symmetric, :column_conserving, or :row_zero_sum, got :$mode"))

    rs = Float64(rate_scale)
    (isfinite(rs) && rs >= 0.0) ||
        throw(ArgumentError("rate_scale must be finite and nonnegative, got $rate_scale"))
    af = Float64(alpha)
    (isfinite(af) && af >= 0.0) ||
        throw(ArgumentError("alpha must be finite and nonnegative, got $alpha"))
    tf = Float64(tol)
    (isfinite(tf) && tf > 0.0) ||
        throw(ArgumentError("tol must be finite and positive, got $tol"))

    pw = if patch_weights === nothing
        nothing
    else
        length(patch_weights) == n ||
            throw(DimensionMismatch("patch_weights length ($(length(patch_weights))) must match matrix size ($n)"))
        v = Float64[Float64(x) for x in patch_weights]
        all(x -> isfinite(x) && x > 0.0, v) ||
            throw(ArgumentError("patch_weights must be finite and strictly positive"))
        v
    end

    nnames = if node_names === nothing
        Symbol[Symbol(:patch_, i) for i in 1:n]
    else
        length(node_names) == n ||
            throw(DimensionMismatch("node_names length ($(length(node_names))) must match matrix size ($n)"))
        Symbol[Symbol(x) for x in node_names]
    end

    sp_w = _parse_species_weights(species_weights)

    W = zeros(Float64, n, n)
    if input === :resistance
        @inbounds for j in 1:n, i in 1:n
            v = Float64(M[i, j])
            if isnan(v) || v < 0.0
                throw(
                    ResistanceDomainError(
                        :M, v,
                        "resistance M[$i, $j] must lie in [0, Inf], got $v"
                    )
                )
            end
            i == j && continue
            if isinf(v)
                W[i, j] = 0.0
            elseif kernel === :inverse
                v > 0.0 ||
                    throw(
                    ResistanceDomainError(
                        :M, v,
                        "off-diagonal resistance M[$i, $j] must be strictly positive for kernel = :inverse"
                    )
                )
                W[i, j] = rs / v
            else
                W[i, j] = rs * exp(-af * v)
            end
        end
    else
        @inbounds for j in 1:n, i in 1:n
            v = Float64(M[i, j])
            if !isfinite(v) || v < 0.0
                throw(
                    ResistanceDomainError(
                        :M, v,
                        "conductance M[$i, $j] must be finite and nonnegative, got $v"
                    )
                )
            end
            i == j && continue
            W[i, j] = rs * v
        end
    end

    if mode === :symmetric
        W = 0.5 .* (W .+ transpose(W))
    end

    L = zeros(Float64, n, n)
    if mode === :symmetric
        @inbounds for j in 1:n
            col_s = 0.0
            for i in 1:n
                i == j && continue
                w = W[i, j]
                L[i, j] = w
                col_s += w
            end
            L[j, j] = -col_s
        end
    elseif mode === :column_conserving
        @inbounds for j in 1:n
            inv_wj = pw === nothing ? 1.0 : (1.0 / pw[j])
            col_s = 0.0
            for i in 1:n
                i == j && continue
                w = W[i, j] * inv_wj
                L[i, j] = w
                col_s += w
            end
            L[j, j] = -col_s
        end
    else # :row_zero_sum
        @inbounds for i in 1:n
            inv_wi = pw === nothing ? 1.0 : (1.0 / pw[i])
            row_s = 0.0
            for j in 1:n
                i == j && continue
                w = W[i, j] * inv_wi
                L[i, j] = w
                row_s += w
            end
            L[i, i] = -row_s
        end
    end

    # Eigenvalues, algebraic connectivity (Fiedler value), and conservation diagnostics
    is_sym = norm(L - transpose(L), Inf) <= 1.0e-11 * max(1.0, norm(L, Inf))
    eigs = if n == 1
        Float64[L[1, 1]]
    elseif is_sym
        Ls = 0.5 .* (L .+ transpose(L))
        sort!(Float64.(eigvals(Symmetric(Ls))); rev = true)
    else
        sort!(Float64.(real.(eigvals(L))); rev = true)
    end
    fiedler = n >= 2 ? max(0.0, -eigs[2]) : 0.0
    max_csum = maximum(abs, sum(L; dims = 1))
    max_rsum = maximum(abs, sum(L; dims = 2))
    scale_ref = max(1.0, norm(L, Inf))
    is_cons = max_csum <= tf * scale_ref
    is_conn = (n == 1) || (fiedler > tf)

    sp_laps = if sp_w === nothing
        nothing
    else
        Dict{Symbol, Matrix{Float64}}(k => v .* L for (k, v) in sp_w)
    end

    return DispersalLaplacian(
        L, W, fiedler, fiedler, eigs, max_csum, max_rsum, is_cons, is_conn,
        mode, nnames, sp_laps
    )
end

function resistance_to_dispersal_laplacian(
        net::OpenResistanceNetwork,
        nodes::AbstractVector{<:Integer} = begin
            bn = boundary_nodes(net)
            isempty(bn) ? collect(1:length(net.node_names)) : bn
        end;
        method::Symbol = :kron,
        kwargs...
    )
    method in (:kron, :pairwise) ||
        throw(ArgumentError("method must be :kron or :pairwise, got :$method"))
    idx = Int[Int(u) for u in nodes]
    isempty(idx) && throw(ArgumentError("nodes must be non-empty"))
    nnames = Symbol[net.node_names[u] for u in idx]
    if method === :kron
        W_mat = if length(idx) == length(net.node_names) && idx == collect(1:length(net.node_names))
            Matrix{Float64}(net.conductance)
        else
            red = schur_complement_network(net; keep_nodes = idx)
            Matrix{Float64}(red.conductance)
        end
        return resistance_to_dispersal_laplacian(
            W_mat; input = :conductance, node_names = nnames, kwargs...
        )
    else
        R_mat = pairwise_resistance_matrix(net.conductance, idx)
        return resistance_to_dispersal_laplacian(
            R_mat; input = :resistance, node_names = nnames, kwargs...
        )
    end
end

function resistance_to_dispersal_laplacian(
        surf::ResistanceSurface,
        nodes::AbstractVector;
        directions::Int = 8,
        combine::Symbol = :harmonic,
        kwargs...
    )
    R_mat = pairwise_resistance_matrix(surf, nodes; directions, combine)
    return resistance_to_dispersal_laplacian(R_mat; input = :resistance, kwargs...)
end
