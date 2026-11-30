# Habitat availability indices (Pascual-Hortal & Saura 2006; Saura & Pascual-Hortal 2007,
# Landscape & Urban Planning 83:91-103; Saura & Rubio 2010, Ecography 33:523-537).
# Computes exact IIC, PC, and the exact three-fraction patch importance decomposition:
#   dPC_k = dPC_intra,k + dPC_flux,k + dPC_connector,k.

"""
    HabitatNetwork

Immutable patch-based habitat connectivity graph for Saura & Pascual-Hortal (2007) habitat
availability metrics.

Fields:
- `areas::Vector{Float64}`: positive habitat patch areas `a_i > 0` (length `n`).
- `dispersal_probs::Matrix{Float64}`: symmetric `n × n` direct inter-patch dispersal
  probability matrix `p_{ij} ∈ [0, 1]` with `p_{ii} = 1.0`.
- `total_landscape_area::Float64`: total landscape extent `A_L ≥ ∑ a_i` normalising `IIC`
  and `PC` to `[0, 1]`.
- `patch_names::Vector{Symbol}`: distinct patch labels (length `n`).
- `binary_threshold::Float64`: default probability threshold (`p_{ij} ≥ threshold`) used
  when deriving binary topological adjacency for [`integral_index_of_connectivity`](@ref).

Construct via [`habitat_network`](@ref) or [`habitat_network_from_distances`](@ref).
"""
struct HabitatNetwork
    areas::Vector{Float64}
    dispersal_probs::Matrix{Float64}
    total_landscape_area::Float64
    patch_names::Vector{Symbol}
    binary_threshold::Float64

    function HabitatNetwork(areas::AbstractVector{<:Real},
                            dispersal_probs::AbstractMatrix{<:Real};
                            total_landscape_area::Union{Nothing,Real}=nothing,
                            patch_names::Union{Nothing,AbstractVector}=nothing,
                            binary_threshold::Real=0.5)
        n = length(areas)
        n >= 1 || throw(GraphTopologyError("HabitatNetwork requires at least one patch"))
        a = Vector{Float64}(undef, n)
        for i in 1:n
            v = Float64(areas[i])
            (isfinite(v) && v > 0.0) ||
                throw(ArgumentError("patch area[$i] must be finite and positive, got $(areas[i])"))
            a[i] = v
        end
        size(dispersal_probs) == (n, n) ||
            throw(GraphTopologyError("dispersal_probs has size $(size(dispersal_probs)), expected ($n, $n)"))
        P = Matrix{Float64}(undef, n, n)
        for j in 1:n, i in 1:n
            v = Float64(dispersal_probs[i, j])
            (isfinite(v) && 0.0 <= v <= 1.0) ||
                throw(ArgumentError("dispersal_probs[$i, $j] must lie in [0, 1], got $(dispersal_probs[i, j])"))
            P[i, j] = v
        end
        for i in 1:n
            P[i, i] = 1.0
        end
        if norm(P - transpose(P), Inf) > 1e-10
            throw(GraphTopologyError("dispersal_probs matrix must be symmetric"))
        end
        P = 0.5 .* (P .+ transpose(P))
        for i in 1:n
            P[i, i] = 1.0
        end

        sum_a = sum(a)
        AL = total_landscape_area === nothing ? sum_a : Float64(total_landscape_area)
        (isfinite(AL) && AL >= sum_a - 1e-12) ||
            throw(ArgumentError("total_landscape_area ($AL) must be finite and >= sum(areas) ($sum_a)"))
        AL = max(AL, sum_a)

        pnames = if patch_names === nothing
            Symbol[Symbol(:patch_, i) for i in 1:n]
        else
            length(patch_names) == n ||
                throw(GraphTopologyError("patch_names has length $(length(patch_names)), expected $n"))
            out = Symbol[Symbol(x) for x in patch_names]
            allunique(out) || throw(GraphTopologyError("patch_names must be distinct"))
            out
        end

        thr = Float64(binary_threshold)
        (isfinite(thr) && 0.0 <= thr <= 1.0) ||
            throw(ArgumentError("binary_threshold must lie in [0, 1], got $binary_threshold"))
        return new(a, P, AL, pnames, thr)
    end
end

"""
    habitat_network(areas, dispersal_probs;
                    total_landscape_area=nothing, patch_names=nothing,
                    binary_threshold=0.5) -> HabitatNetwork
    habitat_network(areas, coords::AbstractMatrix;
                    alpha::Real, total_landscape_area=nothing,
                    patch_names=nothing, binary_threshold=0.5) -> HabitatNetwork

Construct a [`HabitatNetwork`](@ref) either directly from a symmetric `n × n` direct
dispersal probability matrix `dispersal_probs`, or from an `n × 2` matrix of patch
coordinates `coords` using the negative exponential dispersal kernel
`p_{ij} = exp(-alpha * d_{ij})`.
"""
function habitat_network(areas::AbstractVector{<:Real},
                         dispersal_probs::AbstractMatrix{<:Real};
                         alpha::Union{Nothing,Real}=nothing,
                         total_landscape_area::Union{Nothing,Real}=nothing,
                         patch_names::Union{Nothing,AbstractVector}=nothing,
                         binary_threshold::Real=0.5)
    n = length(areas)
    if alpha !== nothing
        # Coordinate matrix [x y] (n x 2) paired with exponential decay rate alpha
        size(dispersal_probs) == (n, 2) ||
            throw(GraphTopologyError("when `alpha` is supplied, second argument must be an ($n, 2) coordinate matrix, got $(size(dispersal_probs))"))
        af = Float64(alpha)
        (isfinite(af) && af >= 0.0) ||
            throw(ArgumentError("alpha must be finite and nonnegative, got $alpha"))
        D = Matrix{Float64}(undef, n, n)
        for j in 1:n, i in 1:n
            if i == j
                D[i, j] = 0.0
            else
                dx = Float64(dispersal_probs[i, 1]) - Float64(dispersal_probs[j, 1])
                dy = Float64(dispersal_probs[i, 2]) - Float64(dispersal_probs[j, 2])
                (isfinite(dx) && isfinite(dy)) ||
                    throw(ResistanceDomainError(:coords, (i, j),
                                                "patch coordinates must be finite"))
                D[i, j] = hypot(dx, dy)
            end
        end
        return habitat_network_from_distances(areas, D; alpha=af, total_landscape_area,
                                              patch_names, binary_threshold)
    end
    return HabitatNetwork(areas, dispersal_probs; total_landscape_area, patch_names,
                          binary_threshold)
end

"""
    habitat_network_from_distances(areas, distances; alpha,
                                   total_landscape_area=nothing, patch_names=nothing,
                                   binary_threshold=0.5,
                                   max_distance=Inf) -> HabitatNetwork

Construct a [`HabitatNetwork`](@ref) from patch areas and a symmetric `n × n` inter-patch
distance matrix `distances` (Euclidean, least-cost, or effective resistance) via the
exponential dispersal kernel `p_{ij} = exp(-alpha * d_{ij})` (with `p_{ij} = 0` when
`d_{ij} > max_distance` or `isinf(d_{ij})`).
"""
function habitat_network_from_distances(areas::AbstractVector{<:Real},
                                        distances::AbstractMatrix{<:Real};
                                        alpha::Real,
                                        total_landscape_area::Union{Nothing,Real}=nothing,
                                        patch_names::Union{Nothing,AbstractVector}=nothing,
                                        binary_threshold::Real=0.5,
                                        max_distance::Real=Inf)
    n = length(areas)
    size(distances) == (n, n) ||
        throw(GraphTopologyError("distances has size $(size(distances)), expected ($n, $n)"))
    af = Float64(alpha)
    (isfinite(af) && af >= 0.0) ||
        throw(ArgumentError("alpha must be finite and nonnegative, got $alpha"))
    md = Float64(max_distance)
    md >= 0.0 || throw(ArgumentError("max_distance must be nonnegative, got $max_distance"))
    P = Matrix{Float64}(undef, n, n)
    for j in 1:n, i in 1:n
        if i == j
            P[i, j] = 1.0
        else
            d = Float64(distances[i, j])
            (!isnan(d) && d >= 0.0) ||
                throw(ArgumentError("distances[$i, $j] must be nonnegative, got $(distances[i, j])"))
            P[i, j] = (isinf(d) || d > md) ? 0.0 : exp(-af * d)
        end
    end
    return HabitatNetwork(areas, P; total_landscape_area, patch_names, binary_threshold)
end

# ------------------------------------------------------------------------------
# Maximum-product path probabilities p^*_{ij} via exact tropical (-log) shortest paths
# ------------------------------------------------------------------------------

function _max_product_paths(P::Matrix{Float64}, active::Vector{Int})
    m = length(active)
    D = fill(Inf, m, m)
    @inbounds for j in 1:m
        aj = active[j]
        for i in 1:m
            if i == j
                D[i, j] = 0.0
            else
                p = P[active[i], aj]
                D[i, j] = p > 0.0 ? -log(p) : Inf
            end
        end
    end
    # Exact Floyd-Warshall in the ([0, Inf], min, +) tropical semiring
    @inbounds for k in 1:m
        for j in 1:m
            dkj = D[k, j]
            isinf(dkj) && continue
            for i in 1:m
                dik = D[i, k]
                isinf(dik) && continue
                cand = dik + dkj
                if cand < D[i, j]
                    D[i, j] = cand
                end
            end
        end
    end
    Pstar = Matrix{Float64}(undef, m, m)
    @inbounds for idx in eachindex(D)
        d = D[idx]
        Pstar[idx] = isinf(d) ? 0.0 : exp(-d)
    end
    for i in 1:m
        Pstar[i, i] = 1.0
    end
    return Pstar
end

"""
    max_product_probabilities(net::HabitatNetwork) -> Matrix{Float64}

Compute the exact `n × n` matrix of maximum-product path probabilities
`p^*_{ij} = max_{paths i → j} ∏_{e ∈ path} p_e` across all multi-step paths in `net`
(isomorphic to shortest-path lengths under `-log(p_e)` in the tropical Lawvere semiring).
"""
function max_product_probabilities(net::HabitatNetwork)
    n = length(net.areas)
    return _max_product_paths(net.dispersal_probs, collect(1:n))
end

"""
    integral_index_of_connectivity(net::HabitatNetwork;
                                   threshold=net.binary_threshold,
                                   adjacency=nothing) -> Float64

Compute the **Integral Index of Connectivity** (`IIC`, Pascual-Hortal & Saura 2006; Saura &
Pascual-Hortal 2007):

```math
\\mathrm{IIC} = \\frac{1}{A_L^2} \\sum_{i=1}^{n} \\sum_{j=1}^{n}
\\frac{a_i a_j}{1 + nl_{ij}} \\in [0, 1],
```

where `nl_{ij}` is the number of edges in the shortest topological path between patches `i`
and `j` (`nl_{ii} = 0`, `nl_{ij} = ∞` if disconnected). Binary edges connect pairs with
`dispersal_probs[i, j] >= threshold` (and `> 0`) unless an explicit symmetric boolean
`adjacency` matrix is provided.
"""
function integral_index_of_connectivity(net::HabitatNetwork;
                                        threshold::Real=net.binary_threshold,
                                        adjacency::Union{Nothing,AbstractMatrix{Bool}}=nothing)
    n = length(net.areas)
    thr = Float64(threshold)
    (isfinite(thr) && 0.0 <= thr <= 1.0) ||
        throw(ArgumentError("threshold must lie in [0, 1], got $threshold"))

    g = Graphs.SimpleGraph(n)
    if adjacency !== nothing
        size(adjacency) == (n, n) ||
            throw(GraphTopologyError("adjacency has size $(size(adjacency)), expected ($n, $n)"))
        for j in 1:n, i in (j + 1):n
            (adjacency[i, j] || adjacency[j, i]) && Graphs.add_edge!(g, i, j)
        end
    else
        P = net.dispersal_probs
        for j in 1:n, i in (j + 1):n
            if P[i, j] > 0.0 && P[i, j] >= thr
                Graphs.add_edge!(g, i, j)
            end
        end
    end

    a = net.areas
    num = 0.0
    for i in 1:n
        dists = Graphs.gdistances(g, i)
        ai = a[i]
        for j in 1:n
            d = dists[j]
            if d >= 0 && d < typemax(Int)
                num += (ai * a[j]) / (1.0 + Float64(d))
            end
        end
    end
    return num / (net.total_landscape_area^2)
end

"""
    probability_of_connectivity(net::HabitatNetwork) -> Float64

Compute the **Probability of Connectivity** (`PC`, Saura & Pascual-Hortal 2007):

```math
\\mathrm{PC} = \\frac{1}{A_L^2} \\sum_{i=1}^{n} \\sum_{j=1}^{n}
a_i a_j p_{ij}^* \\in [0, 1],
```

where `p_{ij}^*` is the maximum-product path probability between patches `i` and `j`.
"""
function probability_of_connectivity(net::HabitatNetwork)
    Pstar = max_product_probabilities(net)
    a = net.areas
    pc_num = dot(a, Pstar * a)
    return pc_num / (net.total_landscape_area^2)
end

"""
    PatchImportance

Immutable result of [`patch_importance_dpc`](@ref) implementing `Tables.jl` row access.

Fields:
- `pc::Float64`: baseline Probability of Connectivity `PC`.
- `pc_num::Float64`: unnormalised numerator `PC_num = ∑_{i, j} a_i a_j p^*_{ij}`.
- `patch_names::Vector{Symbol}`: patch labels.
- `areas::Vector{Float64}`: patch areas.
- `dpc::Vector{Float64}`: total percentage patch importance `dPC_k` (0–100%).
- `dpc_intra::Vector{Float64}`: intrapatch habitat fraction `dPC_intra,k`.
- `dpc_flux::Vector{Float64}`: direct dispersal-flux fraction `dPC_flux,k`.
- `dpc_connector::Vector{Float64}`: stepping-stone connector fraction `dPC_connector,k`.
- `ranking::Vector{Int}`: patch indices sorted by decreasing `dPC`.

Satisfies the exact Saura & Rubio (2010) identity
`dpc[k] == dpc_intra[k] + dpc_flux[k] + dpc_connector[k]` for every patch `k`.
"""
struct PatchImportance
    pc::Float64
    pc_num::Float64
    patch_names::Vector{Symbol}
    areas::Vector{Float64}
    dpc::Vector{Float64}
    dpc_intra::Vector{Float64}
    dpc_flux::Vector{Float64}
    dpc_connector::Vector{Float64}
    ranking::Vector{Int}
end

"""
    patch_importance_dpc(net::HabitatNetwork) -> PatchImportance

Compute the exact percentage Probability of Connectivity importance `dPC_k` and its
three-fraction additive decomposition (Saura & Rubio 2010, *Ecography* 33:523–537) for
every patch `k`:

```math
\\mathrm{dPC}_k = \\mathrm{dPC}_{\\mathrm{intra}, k}
                + \\mathrm{dPC}_{\\mathrm{flux}, k}
                + \\mathrm{dPC}_{\\mathrm{connector}, k},
```

distinguishing patches acting primarily as internal habitat providers (`dpc_intra`),
dispersal-flux hubs (`dpc_flux`), or stepping-stone bridges (`dpc_connector`).
"""
function patch_importance_dpc(net::HabitatNetwork)
    n = length(net.areas)
    a = net.areas
    P = net.dispersal_probs
    Pstar = _max_product_paths(P, collect(1:n))
    pc_num = dot(a, Pstar * a)
    pc = pc_num / (net.total_landscape_area^2)

    dpc = Vector{Float64}(undef, n)
    dpc_intra = Vector{Float64}(undef, n)
    dpc_flux = Vector{Float64}(undef, n)
    dpc_conn = Vector{Float64}(undef, n)

    for k in 1:n
        ak = a[k]
        intra_num = ak * ak
        flux_num = 0.0
        for j in 1:n
            j == k && continue
            flux_num += 2.0 * ak * a[j] * Pstar[k, j]
        end

        pc_num_minus_k = if n == 1
            0.0
        else
            rem = Int[i for i in 1:n if i != k]
            Pstar_rem = _max_product_paths(P, rem)
            a_rem = Float64[a[i] for i in rem]
            dot(a_rem, Pstar_rem * a_rem)
        end

        total_drop = max(0.0, pc_num - pc_num_minus_k)
        conn_num = max(0.0, total_drop - intra_num - flux_num)

        dpc_intra[k] = 100.0 * intra_num / pc_num
        dpc_flux[k] = 100.0 * flux_num / pc_num
        dpc_conn[k] = 100.0 * conn_num / pc_num
        dpc[k] = dpc_intra[k] + dpc_flux[k] + dpc_conn[k]
    end

    ranking = sortperm(dpc; rev=true)
    return PatchImportance(pc, pc_num, copy(net.patch_names), copy(a), dpc, dpc_intra,
                           dpc_flux, dpc_conn, ranking)
end
