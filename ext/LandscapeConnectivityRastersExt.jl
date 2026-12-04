"""
    LandscapeConnectivityRastersExt

Weak-dependency extension converting between `Rasters.jl` (`AbstractRaster`) and
`LandscapeConnectivity.jl` (`ResistanceSurface`) while strictly preserving
`EcologicalInterfaces.spatial_orientation`.
"""
module LandscapeConnectivityRastersExt

using EcologicalInterfaces: spatial_orientation
using LandscapeConnectivity: ResistanceDomainError, ResistanceSurface
using Rasters: Rasters
using Statistics: mean

function _crs_from_raster(obj)
    c = Rasters.crs(obj)
    c === nothing && return nothing
    if c isa Rasters.EPSG
        vals = c.val
        if length(vals) == 1
            return "EPSG:" * string(vals[1])
        end
    end
    return string(c)
end

function _crs_to_raster(crs::Union{Nothing, String})
    crs === nothing && return nothing
    m = match(r"^EPSG:(\d+)$"i, strip(crs))
    if m !== nothing
        return Rasters.EPSG(parse(Int, m.captures[1]))
    end
    return nothing
end

function _extract_xy_axes(r::Rasters.AbstractRaster)
    xdim = Rasters.dims(r, Rasters.X)
    ydim = Rasters.dims(r, Rasters.Y)
    (xdim === nothing || ydim === nothing || ndims(r) != 2) &&
        throw(
        ResistanceDomainError(
            :dims, Rasters.dims(r),
            "Raster must be 2D and carry both X and Y dimensions"
        )
    )
    ix_dim = Rasters.dimnum(r, Rasters.X)
    iy_dim = Rasters.dimnum(r, Rasters.Y)
    xs = Float64.(collect(Rasters.lookup(xdim)))
    ys = Float64.(collect(Rasters.lookup(ydim)))
    (isempty(xs) || isempty(ys)) &&
        throw(
        ResistanceDomainError(
            :dims, (length(ys), length(xs)),
            "Raster X and Y axes must be non-empty"
        )
    )
    (all(isfinite, xs) && all(isfinite, ys)) ||
        throw(
        ResistanceDomainError(
            :coords, (xs, ys),
            "Raster X and Y coordinates must be finite"
        )
    )
    return xs, ys, ix_dim, iy_dim
end

function _axis_spacing(coords_asc::Vector{Float64}, field::Symbol)
    length(coords_asc) == 1 && return 1.0
    diffs = diff(coords_asc)
    all(>(0.0), diffs) ||
        throw(
        ResistanceDomainError(
            field, coords_asc,
            "Raster $field coordinates must be strictly monotonic"
        )
    )
    return mean(diffs)
end

function _resistance_surface_from_raster(
        r::Rasters.AbstractRaster;
        orientation::Symbol = :south_up,
        crs::Union{Nothing, AbstractString} = nothing,
        missing_as_barrier::Bool = true
    )
    orientation in (:south_up, :north_up) ||
        throw(ArgumentError("orientation must be :south_up or :north_up, got $(repr(orientation))"))
    xs0, ys0, ix_dim, iy_dim = _extract_xy_axes(r)
    raw = Array(r)
    raw_yx = (iy_dim == 1 && ix_dim == 2) ? raw : permutedims(raw, (2, 1))
    ny, nx = size(raw_yx)
    (ny == length(ys0) && nx == length(xs0)) ||
        throw(
        ResistanceDomainError(
            :size, size(raw_yx),
            "Raster array size $(size(raw_yx)) does not match ($(length(ys0)), $(length(xs0)))"
        )
    )

    mv = Rasters.missingval(r)
    has_mv = mv !== nothing && !ismissing(mv)
    mat = Matrix{Float64}(undef, ny, nx)
    @inbounds for j in 1:nx, i in 1:ny
        v = raw_yx[i, j]
        if ismissing(v) || (has_mv && isequal(v, mv))
            mat[i, j] = missing_as_barrier ? Inf : NaN
        else
            fv = Float64(v)
            mat[i, j] = (isnan(fv) && missing_as_barrier) ? Inf : fv
        end
    end

    # Ensure strictly ascending West -> East column order
    x_ascending = length(xs0) <= 1 || xs0[1] < xs0[end]
    xs_asc = x_ascending ? xs0 : reverse(xs0)
    if !x_ascending
        mat = reverse(mat; dims = 2)
    end

    # Ensure physical North/South alignment matches requested orientation
    y_ascending = length(ys0) <= 1 || ys0[1] < ys0[end]
    ys_asc = y_ascending ? ys0 : reverse(ys0)
    if orientation === :south_up && !y_ascending
        mat = reverse(mat; dims = 1)
    elseif orientation === :north_up && y_ascending
        mat = reverse(mat; dims = 1)
    end

    dx = _axis_spacing(xs_asc, :x)
    dy = _axis_spacing(ys_asc, :y)
    ox = xs_asc[1] - 0.5 * dx
    oy = ys_asc[1] - 0.5 * dy
    crs_val = crs !== nothing ? String(crs) : _crs_from_raster(r)
    return ResistanceSurface(
        mat; dx = dx, dy = dy, origin = (ox, oy), crs = crs_val,
        orientation = orientation
    )
end

function _resistance_surface_to_raster(
        surf::ResistanceSurface;
        name::Symbol = :resistance,
        barrier_as_nan::Bool = false
    )
    ny, nx = size(surf.resistance)
    ox, oy = surf.origin
    xs = range(ox + 0.5 * surf.dx; step = surf.dx, length = nx)
    ys = range(oy + 0.5 * surf.dy; step = surf.dy, length = ny)
    ori = spatial_orientation(surf)
    M_south = ori === :north_up ? reverse(surf.resistance; dims = 1) : copy(surf.resistance)
    if barrier_as_nan
        @inbounds for idx in eachindex(M_south)
            isfinite(M_south[idx]) || (M_south[idx] = NaN)
        end
    end
    data_xy = permutedims(M_south, (2, 1))
    dims = (Rasters.X(xs), Rasters.Y(ys))
    crs_obj = _crs_to_raster(surf.crs)
    return Rasters.Raster(data_xy, dims; name = name, crs = crs_obj)
end

end # module LandscapeConnectivityRastersExt
