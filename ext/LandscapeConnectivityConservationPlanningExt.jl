module LandscapeConnectivityConservationPlanningExt

using ConservationPlanning: ConservationPlanning
using LandscapeConnectivity: HabitatNetwork, ResistanceSurface, RiverNetwork,
                             conductance_graph, max_product_probabilities,
                             pairwise_least_cost_matrix, river_connectivity_weights
using SparseArrays: SparseMatrixCSC, dropzeros!, nonzeros, sparse

function _as_connectivity_penalty(river::RiverNetwork;
                                  decay::Real=0.0,
                                  transitive::Bool=true,
                                  use_passability::Bool=true,
                                  normalize::Bool=false)
    W = river_connectivity_weights(river; decay, transitive, use_passability)
    if normalize
        mx = isempty(nonzeros(W)) ? 0.0 : maximum(nonzeros(W))
        mx > 0.0 && (W = W ./ mx)
    end
    return dropzeros!(W)
end

function _as_connectivity_penalty(surf::ResistanceSurface;
                                  mode::Symbol=:conductance,
                                  directions::Int=8,
                                  combine::Symbol=:harmonic,
                                  decay::Real=0.1,
                                  max_distance::Real=Inf,
                                  normalize::Bool=false)
    mode in (:conductance, :least_cost) ||
        throw(ArgumentError("mode must be :conductance or :least_cost, got :$mode"))
    W = if mode === :conductance
        conductance_graph(surf; directions, combine)
    else
        dec = Float64(decay)
        (isfinite(dec) && dec > 0.0) ||
            throw(ArgumentError("decay must be finite and positive for mode = :least_cost, got $decay"))
        md = Float64(max_distance)
        md > 0.0 || throw(ArgumentError("max_distance must be positive, got $max_distance"))
        N = length(surf.resistance)
        D = pairwise_least_cost_matrix(surf, collect(1:N); directions, combine)
        I_idx = Int[]
        J_idx = Int[]
        V_val = Float64[]
        for j in 1:N, i in 1:N
            i == j && continue
            d = D[i, j]
            if isfinite(d) && d <= md
                w = exp(-dec * d)
                if w > 1e-12
                    push!(I_idx, i)
                    push!(J_idx, j)
                    push!(V_val, w)
                end
            end
        end
        sparse(I_idx, J_idx, V_val, N, N)
    end
    if normalize
        mx = isempty(nonzeros(W)) ? 0.0 : maximum(nonzeros(W))
        mx > 0.0 && (W = W ./ mx)
    end
    return dropzeros!(W)
end

function _as_connectivity_penalty(net::HabitatNetwork;
                                  use_shortest_path::Bool=true,
                                  normalize::Bool=false)
    M = use_shortest_path ? max_product_probabilities(net) : copy(net.dispersal_probs)
    n = size(M, 1)
    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    for j in 1:n, i in 1:n
        i == j && continue
        v = M[i, j]
        if v > 0.0
            push!(I_idx, i)
            push!(J_idx, j)
            push!(V_val, v)
        end
    end
    W = sparse(I_idx, J_idx, V_val, n, n)
    if normalize
        mx = isempty(nonzeros(W)) ? 0.0 : maximum(nonzeros(W))
        mx > 0.0 && (W = W ./ mx)
    end
    return dropzeros!(W)
end

function _as_connectivity_penalty(prob::ConservationPlanning.ConservationProblem,
                                  obj::Union{RiverNetwork,ResistanceSurface,HabitatNetwork};
                                  penalty::Real=1.0, kwargs...)
    W = _as_connectivity_penalty(obj; kwargs...)
    return ConservationPlanning.with_connectivity_penalty(prob, Float64(penalty);
                                                          connectivity_matrix=W)
end

end # module LandscapeConnectivityConservationPlanningExt
