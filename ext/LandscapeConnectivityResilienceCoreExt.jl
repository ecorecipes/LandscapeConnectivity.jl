module LandscapeConnectivityResilienceCoreExt

using LandscapeConnectivity: LandscapeConnectivity, CurrentMap, ISSFResult,
                             MetapopulationLandscape, OpenResistanceNetwork,
                             ResistanceSurface, RiverNetwork, boundary_nodes, cell_coords,
                             cell_index, conductance_graph, dendritic_connectivity_index,
                             effective_resistance, metapopulation_capacity,
                             pairwise_resistance_matrix
using EcologicalInterfaces: spatial_resolution
using ResilienceCore: ResilienceCore, CoarseningBound, DerivationEvent, ModelLedger,
                      ProjectionMatrix
using SparseArrays: nnz

# ------------------------------------------------------------------------------
# ProjectionMatrix bridge for Hanski MetapopulationLandscape
# ------------------------------------------------------------------------------

function ResilienceCore.ProjectionMatrix(mp::MetapopulationLandscape;
                                         weights::AbstractVector=ones(Float64,
                                                                      length(mp.areas)))
    return ProjectionMatrix(mp.matrix; weights)
end

# ------------------------------------------------------------------------------
# Derivation events & ModelLedger provenance bridges
# ------------------------------------------------------------------------------

function ResilienceCore.derivation_events(net::OpenResistanceNetwork;
                                          note::AbstractString="")
    pnames = sort!(collect(keys(net.terminals)))
    witness = Dict{Symbol,Any}(:n_nodes => length(net.node_names),
                               :n_edges => div(nnz(net.conductance), 2),
                               :ports => pnames,
                               :n_boundary_nodes => length(boundary_nodes(net)))
    summary = isempty(note) ?
              "open resistor network :$(net.name) ($(length(net.node_names)) nodes, " *
              "$(div(nnz(net.conductance), 2)) edges, ports=$pnames)" : String(note)
    ev = DerivationEvent(:derive, net.name; inputs=Symbol[], witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(net::OpenResistanceNetwork;
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(net; note)
    meta = Dict{Symbol,Any}(:source => :open_resistance_network,
                            :n_nodes => length(net.node_names))
    return ModelLedger(net.name, evs, meta)
end

function ResilienceCore.derivation_events(river::RiverNetwork;
                                          name::Symbol=:river_network,
                                          note::AbstractString="")
    dci_d = dendritic_connectivity_index(river; mode=:diadromous)
    dci_p = dendritic_connectivity_index(river; mode=:potamodromous)
    n_bar = count(k -> river.passability_up[k] < 1.0 || river.passability_down[k] < 1.0,
                  eachindex(river.edges))
    witness = Dict{Symbol,Any}(:n_reaches => length(river.lengths),
                               :n_edges => length(river.edges),
                               :n_barriers => n_bar,
                               :outlet => river.reach_names[river.outlet],
                               :dci_diadromous => dci_d,
                               :dci_potamodromous => dci_p)
    summary = isempty(note) ?
              "dendritic river network ($(length(river.lengths)) reaches, $n_bar barriers, " *
              "DCI_d=$(round(dci_d; digits=2)), DCI_p=$(round(dci_p; digits=2)))" :
              String(note)
    ev = DerivationEvent(:derive, name; inputs=Symbol[], witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(river::RiverNetwork;
                                          name::Symbol=:river_network,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(river; name, note)
    meta = Dict{Symbol,Any}(:source => :river_network,
                            :n_reaches => length(river.lengths))
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(mp::MetapopulationLandscape;
                                          name::Symbol=:metapopulation_landscape,
                                          note::AbstractString="")
    cap = metapopulation_capacity(mp)
    witness = Dict{Symbol,Any}(:n_patches => length(mp.areas),
                               :alpha => mp.alpha,
                               :zeta_em => mp.zeta_em,
                               :zeta_im => mp.zeta_im,
                               :lambda_m => cap.lambda_m)
    summary = isempty(note) ?
              "Hanski metapopulation landscape ($(length(mp.areas)) patches, " *
              "lambda_M=$(round(cap.lambda_m; digits=4)))" : String(note)
    ev = DerivationEvent(:derive, name; inputs=Symbol[], witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(mp::MetapopulationLandscape;
                                          name::Symbol=:metapopulation_landscape,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(mp; name, note)
    meta = Dict{Symbol,Any}(:source => :metapopulation_landscape,
                            :n_patches => length(mp.areas))
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(fit::ISSFResult;
                                          name::Symbol=:issf_model,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:n_strata => fit.n_strata,
                               :n_obs => fit.n_obs,
                               :covariates => fit.cov_names,
                               :loglik => fit.loglik,
                               :aic => fit.aic,
                               :concordance => fit.concordance,
                               :converged => fit.converged)
    tier = fit.converged ? :checked_runtime : :unverified
    summary = isempty(note) ?
              "iSSF conditional logistic model ($(fit.n_strata) strata, " *
              "logLik=$(round(fit.loglik; digits=2)), concordance=$(round(fit.concordance; digits=3)))" :
              String(note)
    ev = DerivationEvent(:derive, name; inputs=copy(fit.cov_names), witness=witness,
                         verification=tier, error_bound=nothing, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(fit::ISSFResult;
                                          name::Symbol=:issf_model,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(fit; name, note)
    meta = Dict{Symbol,Any}(:source => :issf_result, :n_strata => fit.n_strata)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(cm::CurrentMap;
                                          name::Symbol=:circuit_current_map,
                                          note::AbstractString="")
    ny, nx = size(cm.current)
    witness = Dict{Symbol,Any}(:size => (ny, nx),
                               :n_sources => length(cm.sources),
                               :n_targets => length(cm.targets),
                               :effective_resistance => cm.effective_resistance,
                               :max_current => maximum(cm.current))
    summary = isempty(note) ?
              "circuit current map ($ny x $nx, R_eff=$(round(cm.effective_resistance; digits=4)))" :
              String(note)
    ev = DerivationEvent(:derive, name; inputs=Symbol[], witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(cm::CurrentMap;
                                          name::Symbol=:circuit_current_map,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(cm; name, note)
    meta = Dict{Symbol,Any}(:source => :current_map, :size => size(cm.current))
    return ModelLedger(name, evs, meta)
end

# ------------------------------------------------------------------------------
# CoarseningBound certificates: fine vs coarse ResistanceSurface & Kron reduction
# ------------------------------------------------------------------------------

function _map_cell_fine_to_coarse(fine::ResistanceSurface, coarse::ResistanceSurface,
                                  node)
    r_f, c_f = node isa Integer ? cell_coords(fine, Int(node)) :
               (Int(node[1]), Int(node[2]))
    ny_f, nx_f = size(fine.resistance)
    ny_c, nx_c = size(coarse.resistance)
    # Map cell centre in fine grid to containing cell in coarse grid
    y_c = fine.origin[2] + (r_f - 0.5) * fine.dy
    x_c = fine.origin[1] + (c_f - 0.5) * fine.dx
    rc = clamp(floor(Int, (y_c - coarse.origin[2]) / coarse.dy) + 1, 1, ny_c)
    cc = clamp(floor(Int, (x_c - coarse.origin[1]) / coarse.dx) + 1, 1, nx_c)
    return cell_index(fine, r_f, c_f), cell_index(coarse, rc, cc)
end

function ResilienceCore.coarsening_bound(fine::ResistanceSurface,
                                         coarse::ResistanceSurface,
                                         focal_pairs::AbstractVector;
                                         directions::Int=8,
                                         combine::Symbol=:harmonic,
                                         fine_model::Symbol=:fine_resistance,
                                         coarse_model::Symbol=:coarse_resistance,
                                         metric::Symbol=:l1,
                                         note::AbstractString="")
    isempty(focal_pairs) &&
        throw(ArgumentError("focal_pairs must contain at least one (src, dst) pair"))
    W_f = conductance_graph(fine; directions, combine)
    W_c = conductance_graph(coarse; directions, combine)

    diffs = Float64[]
    r_fines = Float64[]
    r_coarses = Float64[]
    for pair in focal_pairs
        sf, sc = _map_cell_fine_to_coarse(fine, coarse, pair[1])
        tf, tc = _map_cell_fine_to_coarse(fine, coarse, pair[2])
        rf = effective_resistance(W_f, sf, tf)
        rc = effective_resistance(W_c, sc, tc)
        push!(r_fines, rf)
        push!(r_coarses, rc)
        d = (isinf(rf) && isinf(rc)) ? 0.0 : abs(rf - rc)
        isfinite(d) ||
            throw(ArgumentError("effective resistance discrepancy is non-finite ($rf vs $rc); fine/coarse connectivity topology differs"))
        push!(diffs, d)
    end
    max_diff = maximum(diffs)
    mean_diff = sum(diffs) / length(diffs)
    rel_max = maximum(isfinite(r_fines[i]) && r_fines[i] > 0.0 ?
                      diffs[i] / r_fines[i] : diffs[i] for i in eachindex(diffs))
    res_f = spatial_resolution(fine)
    res_c = spatial_resolution(coarse)
    witness = Dict{Symbol,Any}(:n_pairs => length(focal_pairs),
                               :fine_size => size(fine.resistance),
                               :coarse_size => size(coarse.resistance),
                               :fine_resolution => (res_f.dx, res_f.dy),
                               :coarse_resolution => (res_c.dx, res_c.dy),
                               :fine_resistances => r_fines,
                               :coarse_resistances => r_coarses,
                               :max_abs_discrepancy => max_diff,
                               :mean_abs_discrepancy => mean_diff,
                               :max_rel_discrepancy => rel_max)
    summary = isempty(note) ?
              "fine-vs-coarse resistance surface bound ($(size(fine.resistance)) -> " *
              "$(size(coarse.resistance)), max |ΔR_eff|=$(round(max_diff; sigdigits=4)), " *
              "max rel=$(round(100 * rel_max; digits=2))%)" : String(note)
    return CoarseningBound(fine_model, coarse_model, max_diff, metric, :aggregation,
                           witness, summary)
end

function ResilienceCore.coarsening_bound(fine_net::OpenResistanceNetwork,
                                         reduced_net::OpenResistanceNetwork;
                                         fine_model::Symbol=fine_net.name,
                                         coarse_model::Symbol=reduced_net.name,
                                         metric::Symbol=:l1,
                                         note::AbstractString="")
    # Compare effective resistance on all shared named boundary nodes
    f_map = Dict{Symbol,Int}(nm => i for (i, nm) in enumerate(fine_net.node_names))
    r_map = Dict{Symbol,Int}(nm => i for (i, nm) in enumerate(reduced_net.node_names))
    shared = Symbol[nm for nm in reduced_net.node_names if haskey(f_map, nm)]
    length(shared) >= 2 ||
        throw(ArgumentError("fine_net and reduced_net must share at least 2 named nodes"))
    f_nodes = Int[f_map[nm] for nm in shared]
    r_nodes = Int[r_map[nm] for nm in shared]
    Rf = pairwise_resistance_matrix(fine_net.conductance, f_nodes)
    Rr = pairwise_resistance_matrix(reduced_net.conductance, r_nodes)
    max_diff = 0.0
    for j in axes(Rf, 2), i in axes(Rf, 1)
        a, b = Rf[i, j], Rr[i, j]
        d = (isinf(a) && isinf(b)) ? 0.0 : abs(a - b)
        max_diff = max(max_diff, d)
    end
    witness = Dict{Symbol,Any}(:n_fine_nodes => length(fine_net.node_names),
                               :n_reduced_nodes => length(reduced_net.node_names),
                               :n_shared_terminals => length(shared),
                               :max_abs_discrepancy => max_diff)
    summary = isempty(note) ?
              "Kron-reduction Schur complement bound ($(length(fine_net.node_names)) -> " *
              "$(length(reduced_net.node_names)) nodes, max |ΔR_eff|=$(round(max_diff; sigdigits=3)))" :
              String(note)
    return CoarseningBound(fine_model, coarse_model, max_diff, metric, :lumping, witness,
                           summary)
end

function _resistance_coarsening_bound(fine::ResistanceSurface,
                                      coarse::ResistanceSurface,
                                      focal_pairs::AbstractVector; kwargs...)
    return ResilienceCore.coarsening_bound(fine, coarse, focal_pairs; kwargs...)
end

function _resistance_coarsening_bound(fine_net::OpenResistanceNetwork,
                                      reduced_net::OpenResistanceNetwork; kwargs...)
    return ResilienceCore.coarsening_bound(fine_net, reduced_net; kwargs...)
end

end # module LandscapeConnectivityResilienceCoreExt
