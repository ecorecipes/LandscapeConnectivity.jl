module LandscapeConnectivityEDMExt

using EcologicalDistributionModels: SpatialPrediction
using EcologicalInterfaces: spatial_crs, spatial_extent, spatial_resolution
using LandscapeConnectivity: ResistanceDomainError, ResistanceSurface,
                             suitability_to_resistance

function _resistance_from_sdm(pred::SpatialPrediction;
                              method::Symbol=:neg_exp,
                              c::Real=2.0,
                              min_res::Real=1.0,
                              max_res::Real=100.0,
                              normalize_suitability::Bool=true)
    vals = pred.values
    ny, nx = size(vals)
    S = Matrix{Float64}(undef, ny, nx)

    fin_min = Inf
    fin_max = -Inf
    @inbounds for idx in eachindex(vals)
        v = vals[idx]
        if isfinite(v)
            v < fin_min && (fin_min = v)
            v > fin_max && (fin_max = v)
        end
    end
    isfinite(fin_min) ||
        throw(ResistanceDomainError(:prediction, size(vals),
                                    "SpatialPrediction contains no finite cells"))

    needs_norm = normalize_suitability && (fin_min < 0.0 || fin_max > 1.0)
    span = fin_max - fin_min

    @inbounds for idx in eachindex(vals)
        v = vals[idx]
        if !isfinite(v)
            S[idx] = NaN
        elseif needs_norm
            S[idx] = span > 0.0 ? clamp((v - fin_min) / span, 0.0, 1.0) : 1.0
        else
            S[idx] = v
        end
    end

    res = spatial_resolution(pred.grid)
    ext = spatial_extent(pred.grid)
    crs = spatial_crs(pred.grid)
    return suitability_to_resistance(S; method, c, min_res, max_res, dx=res.dx, dy=res.dy,
                                     origin=(ext.xmin, ext.ymin), crs, nan_as_barrier=true)
end

end # module LandscapeConnectivityEDMExt
