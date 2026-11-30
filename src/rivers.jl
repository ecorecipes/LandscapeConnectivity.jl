# Dendritic river-network connectivity (Cote et al. 2009, Landscape Ecology 24:101-113):
# RiverNetwork DAG/tree, exact potamodromous (DCI_p) and diadromous (DCI_d) indices,
# exact/greedy barrier removal prioritization, and asymmetric reach connectivity weights
# compatible with ConservationPlanning.jl.

"""
    RiverNetwork(lengths, edges;
                 reach_names=nothing, outlet=nothing,
                 passability_up=nothing, passability_down=nothing,
                 barrier_names=nothing, barrier_costs=nothing)

Immutable directed dendritic river network (rooted tree or acyclic river DAG) flowing from
upstream reaches toward a single downstream `outlet` reach (Cote et al. 2009).

Fields:
- `reach_names::Vector{Symbol}`: distinct reach/segment identifiers (length `N`).
- `lengths::Vector{Float64}`: positive reach lengths or habitat areas `l_i > 0` (length `N`).
- `edges::Vector{Tuple{Int,Int}}`: directed `(upstream, downstream)` reach edges (length `E`).
- `outlet::Int`: sink/mouth reach index (out-degree 0, reachable from every reach).
- `passability_up::Vector{Float64}`: upstream barrier passability `p_e^up ∈ [0, 1]` on each edge.
- `passability_down::Vector{Float64}`: downstream barrier passability `p_e^down ∈ [0, 1]` on each edge.
- `barrier_names::Vector{Symbol}`: distinct barrier/edge labels (length `E`).
- `barrier_costs::Vector{Float64}`: nonnegative barrier removal/fishway costs (length `E`).
"""
struct RiverNetwork
    reach_names::Vector{Symbol}
    lengths::Vector{Float64}
    edges::Vector{Tuple{Int,Int}}
    outlet::Int
    passability_up::Vector{Float64}
    passability_down::Vector{Float64}
    barrier_names::Vector{Symbol}
    barrier_costs::Vector{Float64}

    function RiverNetwork(lengths::AbstractVector{<:Real},
                          edges::AbstractVector;
                          reach_names::Union{Nothing,AbstractVector}=nothing,
                          outlet::Union{Nothing,Integer,Symbol,AbstractString}=nothing,
                          passability_up::Union{Nothing,AbstractVector{<:Real}}=nothing,
                          passability_down::Union{Nothing,AbstractVector{<:Real}}=nothing,
                          barrier_names::Union{Nothing,AbstractVector}=nothing,
                          barrier_costs::Union{Nothing,AbstractVector{<:Real}}=nothing)
        N = length(lengths)
        N >= 1 || throw(GraphTopologyError("RiverNetwork requires at least one reach"))
        lens = Vector{Float64}(undef, N)
        for i in 1:N
            v = Float64(lengths[i])
            (isfinite(v) && v > 0.0) ||
                throw(ArgumentError("reach length[$i] must be finite and positive, got $(lengths[i])"))
            lens[i] = v
        end

        rnames = if reach_names === nothing
            Symbol[Symbol(:reach_, i) for i in 1:N]
        else
            length(reach_names) == N ||
                throw(GraphTopologyError("reach_names has length $(length(reach_names)), expected $N"))
            out = Symbol[Symbol(x) for x in reach_names]
            allunique(out) || throw(GraphTopologyError("reach_names must be distinct"))
            out
        end
        rname_to_idx = Dict{Symbol,Int}(nm => i for (i, nm) in enumerate(rnames))

        E = length(edges)
        edge_vec = Vector{Tuple{Int,Int}}(undef, E)
        g = Graphs.SimpleDiGraph(N)
        for (k, e) in enumerate(edges)
            u_raw, d_raw = e[1], e[2]
            u = u_raw isa Integer ? Int(u_raw) :
                get(rname_to_idx, Symbol(u_raw), 0)
            d = d_raw isa Integer ? Int(d_raw) :
                get(rname_to_idx, Symbol(d_raw), 0)
            (1 <= u <= N && 1 <= d <= N) ||
                throw(GraphTopologyError("edge $k ($u_raw -> $d_raw) references unknown reach"))
            u == d && throw(GraphTopologyError("self-loop edge on reach $u is forbidden"))
            Graphs.has_edge(g, u, d) &&
                throw(GraphTopologyError("duplicate directed edge ($u -> $d) in river network"))
            Graphs.add_edge!(g, u, d)
            edge_vec[k] = (u, d)
        end

        Graphs.is_cyclic(g) &&
            throw(GraphTopologyError("RiverNetwork edges must form an acyclic graph (DAG)"))

        out_idx = if outlet === nothing
            sinks = Int[i for i in 1:N if isempty(Graphs.outneighbors(g, i))]
            length(sinks) == 1 ||
                throw(GraphTopologyError("expected a unique outlet (sink) reach, found $(length(sinks)): $sinks"))
            sinks[1]
        elseif outlet isa Integer
            oi = Int(outlet)
            (1 <= oi <= N) ||
                throw(GraphTopologyError("outlet index $oi out of bounds 1:$N"))
            oi
        else
            sym = Symbol(outlet)
            haskey(rname_to_idx, sym) ||
                throw(GraphTopologyError("outlet :$sym not found in reach_names"))
            rname_to_idx[sym]
        end

        isempty(Graphs.outneighbors(g, out_idx)) ||
            throw(GraphTopologyError("outlet reach $out_idx ($(rnames[out_idx])) must have out-degree 0"))

        # Verify every reach drains to the outlet (reverse BFS from outlet)
        g_rev = Graphs.reverse(g)
        dists_to_out = Graphs.gdistances(g_rev, out_idx)
        for i in 1:N
            if dists_to_out[i] < 0 || dists_to_out[i] == typemax(Int)
                throw(GraphTopologyError("reach $i ($(rnames[i])) does not drain to outlet $(rnames[out_idx])"))
            end
        end

        pup = if passability_up === nothing
            ones(Float64, E)
        else
            length(passability_up) == E ||
                throw(GraphTopologyError("passability_up length $(length(passability_up)) != $E edges"))
            out = Vector{Float64}(undef, E)
            for k in 1:E
                v = Float64(passability_up[k])
                (isfinite(v) && 0.0 <= v <= 1.0) ||
                    throw(ArgumentError("passability_up[$k] must lie in [0, 1], got $(passability_up[k])"))
                out[k] = v
            end
            out
        end

        pdown = if passability_down === nothing
            ones(Float64, E)
        else
            length(passability_down) == E ||
                throw(GraphTopologyError("passability_down length $(length(passability_down)) != $E edges"))
            out = Vector{Float64}(undef, E)
            for k in 1:E
                v = Float64(passability_down[k])
                (isfinite(v) && 0.0 <= v <= 1.0) ||
                    throw(ArgumentError("passability_down[$k] must lie in [0, 1], got $(passability_down[k])"))
                out[k] = v
            end
            out
        end

        bnames = if barrier_names === nothing
            Symbol[Symbol(:barrier_, k) for k in 1:E]
        else
            length(barrier_names) == E ||
                throw(GraphTopologyError("barrier_names has length $(length(barrier_names)), expected $E"))
            out = Symbol[Symbol(x) for x in barrier_names]
            allunique(out) || throw(GraphTopologyError("barrier_names must be distinct"))
            out
        end

        bcosts = if barrier_costs === nothing
            ones(Float64, E)
        else
            length(barrier_costs) == E ||
                throw(GraphTopologyError("barrier_costs has length $(length(barrier_costs)), expected $E"))
            out = Vector{Float64}(undef, E)
            for k in 1:E
                v = Float64(barrier_costs[k])
                (isfinite(v) && v >= 0.0) ||
                    throw(ArgumentError("barrier_costs[$k] must be finite and nonnegative, got $(barrier_costs[k])"))
                out[k] = v
            end
            out
        end

        return new(rnames, lens, edge_vec, out_idx, pup, pdown, bnames, bcosts)
    end
end

"""
    remove_barriers(river::RiverNetwork, barriers;
                    passability_up=1.0, passability_down=1.0) -> RiverNetwork

Return a new [`RiverNetwork`](@ref) with the specified `barriers` (edge indices or
`barrier_names`) removed or retrofitted to `(passability_up, passability_down)`.
Does not mutate `river`.
"""
function remove_barriers(river::RiverNetwork, barriers::AbstractVector;
                         passability_up::Real=1.0,
                         passability_down::Real=1.0)
    pu = Float64(passability_up)
    pd = Float64(passability_down)
    (isfinite(pu) && 0.0 <= pu <= 1.0) ||
        throw(ArgumentError("passability_up must lie in [0, 1], got $passability_up"))
    (isfinite(pd) && 0.0 <= pd <= 1.0) ||
        throw(ArgumentError("passability_down must lie in [0, 1], got $passability_down"))
    E = length(river.edges)
    bmap = Dict{Symbol,Int}(nm => k for (k, nm) in enumerate(river.barrier_names))
    new_up = copy(river.passability_up)
    new_dn = copy(river.passability_down)
    for b in barriers
        idx = if b isa Integer
            Int(b)
        elseif b isa Symbol || b isa AbstractString
            get(bmap, Symbol(b), 0)
        else
            throw(ArgumentError("barrier identifier must be Int or Symbol"))
        end
        (1 <= idx <= E) ||
            throw(GraphTopologyError("barrier identifier $b out of bounds 1:$E"))
        new_up[idx] = pu
        new_dn[idx] = pd
    end
    return RiverNetwork(river.lengths, river.edges;
                        reach_names=river.reach_names,
                        outlet=river.outlet,
                        passability_up=new_up,
                        passability_down=new_dn,
                        barrier_names=river.barrier_names,
                        barrier_costs=river.barrier_costs)
end

# Compute pairwise reach passability matrix C[i, j] using maximum-product path passabilities
# (exact unique path product on every dendritic tree; natural extension on braided DAGs).
function _river_passability_matrix(river::RiverNetwork; round_trip::Bool=true)
    N = length(river.lengths)
    D = fill(Inf, N, N)
    for i in 1:N
        D[i, i] = 0.0
    end
    for (k, (u, d)) in enumerate(river.edges)
        pu = river.passability_up[k]
        pd = river.passability_down[k]
        if round_trip
            p_rt = pu * pd
            if p_rt > 0.0
                w = -log(p_rt)
                w < D[u, d] && (D[u, d] = w)
                w < D[d, u] && (D[d, u] = w)
            end
        else
            if pd > 0.0
                w_dn = -log(pd)
                w_dn < D[u, d] && (D[u, d] = w_dn)
            end
            if pu > 0.0
                w_up = -log(pu)
                w_up < D[d, u] && (D[d, u] = w_up)
            end
        end
    end
    # Exact Floyd-Warshall in tropical min-plus semiring
    @inbounds for k in 1:N
        for j in 1:N
            dkj = D[k, j]
            isinf(dkj) && continue
            for i in 1:N
                dik = D[i, k]
                isinf(dik) && continue
                cand = dik + dkj
                cand < D[i, j] && (D[i, j] = cand)
            end
        end
    end
    C = Matrix{Float64}(undef, N, N)
    @inbounds for idx in eachindex(D)
        d = D[idx]
        C[idx] = isinf(d) ? 0.0 : exp(-d)
    end
    for i in 1:N
        C[i, i] = 1.0
    end
    return C
end

"""
    dendritic_connectivity_index(river::RiverNetwork;
                                 mode=:diadromous, round_trip=true,
                                 percent=true) -> Float64

Compute the **Dendritic Connectivity Index** (Cote et al. 2009, *Landscape Ecology*
24:101–113):

- `mode = :diadromous` (`DCI_d`): connectivity between the watershed `outlet` and every
  reach `i`:
  ```math
  \\mathrm{DCI}_d = 100 \\sum_{i=1}^{N} \\frac{l_i}{L} \\prod_{m \\in \\mathrm{path}(\\mathrm{outlet}, i)} p_m^{\\mathrm{up}} p_m^{\\mathrm{down}}.
  ```
- `mode = :potamodromous` (`DCI_p`): all-pairs reach connectivity within the river network:
  ```math
  \\mathrm{DCI}_p = 100 \\sum_{i=1}^{N} \\sum_{j=1}^{N} \\frac{l_i}{L} \\frac{l_j}{L} \\prod_{m \\in \\mathrm{path}(i, j)} p_m^{\\mathrm{up}} p_m^{\\mathrm{down}}.
  ```

Setting `percent = false` returns values on `[0, 1]` instead of `[0, 100]`. Setting
`round_trip = false` uses one-way directional passabilities (`p_m^up` upstream, `p_m^down`
downstream) instead of Cote et al.'s symmetric round-trip product `p_m^up * p_m^down`.
"""
function dendritic_connectivity_index(river::RiverNetwork;
                                      mode::Symbol=:diadromous,
                                      round_trip::Bool=true,
                                      percent::Bool=true)
    mode in (:diadromous, :potamodromous) ||
        throw(ArgumentError("mode must be :diadromous or :potamodromous, got :$mode"))
    L = sum(river.lengths)
    frac = river.lengths ./ L
    C = _river_passability_matrix(river; round_trip)
    scale = percent ? 100.0 : 1.0
    if mode === :diadromous
        o = river.outlet
        val = 0.0
        for i in eachindex(frac)
            val += frac[i] * C[o, i]
        end
        return scale * val
    else
        return scale * dot(frac, C * frac)
    end
end

"""
    BarrierPriority

Immutable result of [`barrier_removal_priority`](@ref) implementing `Tables.jl` row access.

Fields:
- `mode::Symbol`: `:diadromous` or `:potamodromous`.
- `baseline_dci::Float64`: baseline DCI before barrier removal.
- `barrier_names::Vector{Symbol}`: all river edge/barrier labels.
- `edge_indices::Vector{Int}`: edge indices `1:E`.
- `costs::Vector{Float64}`: barrier removal costs.
- `marginal_gain::Vector{Float64}`: single-barrier removal gain `ΔDCI_e`.
- `gain_per_cost::Vector{Float64}`: marginal gain per unit removal cost (`Inf` if cost is 0 and gain > 0).
- `single_ranking::Vector{Int}`: edge indices ranked by decreasing marginal gain.
- `selected_barriers::Vector{Int}`: optimal/greedy barrier subset selected within `budget`
  (empty if `budget === nothing`).
- `total_cost::Float64`: total removal cost of `selected_barriers`.
- `achieved_dci::Float64`: DCI achieved after removing `selected_barriers`.
- `method::Symbol`: `:marginal_only`, `:exact`, or `:greedy`.
"""
struct BarrierPriority
    mode::Symbol
    baseline_dci::Float64
    barrier_names::Vector{Symbol}
    edge_indices::Vector{Int}
    costs::Vector{Float64}
    marginal_gain::Vector{Float64}
    gain_per_cost::Vector{Float64}
    single_ranking::Vector{Int}
    selected_barriers::Vector{Int}
    total_cost::Float64
    achieved_dci::Float64
    method::Symbol
end

"""
    barrier_removal_priority(river::RiverNetwork;
                             mode=:diadromous, budget=nothing, method=:auto,
                             round_trip=true, percent=true) -> BarrierPriority

Evaluate the exact marginal gain `ΔDCI_e` of removing each barrier individually, and when
`budget` is supplied, select the barrier-removal portfolio maximising DCI subject to
`∑_{e ∈ S} cost_e ≤ budget`.

- `method = :auto` (default): solves exact combinatorial optimisation when the number of
  impassable/partial barriers is `≤ 16` (capturing downstream–upstream unlocking
  synergies), and falls back to sequential greedy removal otherwise.
- `method = :exact` or `:greedy` forces the corresponding solver.
"""
function barrier_removal_priority(river::RiverNetwork;
                                  mode::Symbol=:diadromous,
                                  budget::Union{Nothing,Real}=nothing,
                                  method::Symbol=:auto,
                                  round_trip::Bool=true,
                                  percent::Bool=true)
    mode in (:diadromous, :potamodromous) ||
        throw(ArgumentError("mode must be :diadromous or :potamodromous, got :$mode"))
    method in (:auto, :exact, :greedy) ||
        throw(ArgumentError("method must be :auto, :exact, or :greedy, got :$method"))

    E = length(river.edges)
    base_dci = dendritic_connectivity_index(river; mode, round_trip, percent)
    marg = zeros(Float64, E)
    gpc = zeros(Float64, E)
    for e in 1:E
        if river.passability_up[e] < 1.0 || river.passability_down[e] < 1.0
            r_rem = remove_barriers(river, Int[e])
            d_new = dendritic_connectivity_index(r_rem; mode, round_trip, percent)
            marg[e] = max(0.0, d_new - base_dci)
            c = river.barrier_costs[e]
            gpc[e] = c > 0.0 ? (marg[e] / c) : (marg[e] > 0.0 ? Inf : 0.0)
        end
    end
    ranking = sortperm(1:E; by=e -> (-marg[e], river.barrier_costs[e], e))

    if budget === nothing
        return BarrierPriority(mode, base_dci, copy(river.barrier_names), collect(1:E),
                               copy(river.barrier_costs), marg, gpc, ranking, Int[], 0.0,
                               base_dci, :marginal_only)
    end

    B = Float64(budget)
    (isfinite(B) && B >= 0.0) ||
        throw(ArgumentError("budget must be finite and nonnegative, got $budget"))

    active = Int[e
                 for e in 1:E
                 if (river.passability_up[e] < 1.0 || river.passability_down[e] < 1.0)]
    use_method = method === :auto ? (length(active) <= 16 ? :exact : :greedy) : method

    selected = Int[]
    best_dci = base_dci
    best_cost = 0.0

    if use_method === :exact
        m = length(active)
        m <= 20 ||
            throw(ArgumentError("method = :exact supports at most 20 active barriers, got $m"))
        for mask in 1:((1 << m) - 1)
            cost_s = 0.0
            for bit in 0:(m - 1)
                if ((mask >> bit) & 1) == 1
                    cost_s += river.barrier_costs[active[bit + 1]]
                end
            end
            cost_s <= B + 1e-12 || continue
            sub = Int[active[bit + 1] for bit in 0:(m - 1) if ((mask >> bit) & 1) == 1]
            r_sub = remove_barriers(river, sub)
            d_sub = dendritic_connectivity_index(r_sub; mode, round_trip, percent)
            if d_sub > best_dci + 1e-12 ||
               (abs(d_sub - best_dci) <= 1e-12 && cost_s < best_cost - 1e-12)
                best_dci = d_sub
                best_cost = cost_s
                selected = sub
            end
        end
    else # :greedy sequential unlocking
        cur_river = river
        cur_dci = base_dci
        rem_budget = B
        remaining = Set{Int}(active)
        while !isempty(remaining)
            best_e = 0
            best_ratio = -1.0
            best_gain = 0.0
            for e in sort!(collect(remaining))
                c = river.barrier_costs[e]
                c <= rem_budget + 1e-12 || continue
                r_try = remove_barriers(cur_river, Int[e])
                d_try = dendritic_connectivity_index(r_try; mode, round_trip, percent)
                gain = max(0.0, d_try - cur_dci)
                ratio = c > 0.0 ? (gain / c) : (gain > 0.0 ? Inf : 0.0)
                if gain > 1e-12 &&
                   (ratio > best_ratio + 1e-12 ||
                    (abs(ratio - best_ratio) <= 1e-12 && gain > best_gain + 1e-12))
                    best_e = e
                    best_ratio = ratio
                    best_gain = gain
                end
            end
            best_e == 0 && break
            push!(selected, best_e)
            delete!(remaining, best_e)
            rem_budget -= river.barrier_costs[best_e]
            best_cost += river.barrier_costs[best_e]
            cur_river = remove_barriers(cur_river, Int[best_e])
            cur_dci = dendritic_connectivity_index(cur_river; mode, round_trip, percent)
            best_dci = cur_dci
        end
    end

    sort!(selected)
    return BarrierPriority(mode, base_dci, copy(river.barrier_names), collect(1:E),
                           copy(river.barrier_costs), marg, gpc, ranking, selected,
                           best_cost, best_dci, use_method)
end

"""
    river_connectivity_weights(river::RiverNetwork;
                               decay=0.0, transitive=true,
                               use_passability=true) -> SparseMatrixCSC{Float64,Int}

Build the asymmetric `N × N` upstream-to-downstream reach connectivity weight matrix
`W[u, d]` directly compatible with `ConservationPlanning.ConservationProblem`'s
`connectivity_matrix` argument (penalising `∑ W[u, d] x_d (1 - x_u)`, i.e. protecting
downstream reach `d` without protecting its upstream catchment `u`).

- `transitive = true` (default) populates every directed upstream-to-downstream path
  `u ⇝ d`; `transitive = false` populates direct edges `(u, d)` only.
- `decay >= 0` attenuates weights by `exp(-decay * hops)` where `hops` is the directed
  downstream path length in edges (minimum hops on braided DAGs).
- `use_passability = true` multiplies each path weight by the downstream passability
  product `∏ p_e^down`.
"""
function river_connectivity_weights(river::RiverNetwork;
                                    decay::Real=0.0,
                                    transitive::Bool=true,
                                    use_passability::Bool=true)
    dec = Float64(decay)
    (isfinite(dec) && dec >= 0.0) ||
        throw(ArgumentError("decay must be finite and nonnegative, got $decay"))
    N = length(river.lengths)
    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]

    if !transitive
        for (k, (u, d)) in enumerate(river.edges)
            w = exp(-dec) * (use_passability ? river.passability_down[k] : 1.0)
            if w > 0.0
                push!(I_idx, u)
                push!(J_idx, d)
                push!(V_val, w)
            end
        end
        return sparse(I_idx, J_idx, V_val, N, N)
    end

    # Directed downstream adjacency list: u -> (d, edge_weight)
    adj = [Tuple{Int,Float64}[] for _ in 1:N]
    for (k, (u, d)) in enumerate(river.edges)
        pw = use_passability ? river.passability_down[k] : 1.0
        w = exp(-dec) * pw
        w > 0.0 && push!(adj[u], (d, w))
    end

    # Maximum-product downstream path weight via exact topological DP on DAG
    g = Graphs.SimpleDiGraph(N)
    for (u, d) in river.edges
        Graphs.add_edge!(g, u, d)
    end
    topo = Graphs.topological_sort_by_dfs(g)
    # dp[u][d] = maximum product weight from u down to d
    for src in topo
        best = zeros(Float64, N)
        best[src] = 1.0
        for u in topo
            bu = best[u]
            bu > 0.0 || continue
            for (d, w) in adj[u]
                cand = bu * w
                if cand > best[d]
                    best[d] = cand
                end
            end
        end
        for d in 1:N
            if d != src && best[d] > 0.0
                push!(I_idx, src)
                push!(J_idx, d)
                push!(V_val, best[d])
            end
        end
    end
    return sparse(I_idx, J_idx, V_val, N, N)
end
