# FRAGSTATS landscape pattern metrics (McGarigal et al. 2012):
# Exact patch-level (AREA, PERIM, PARA, SHAPE, FRAC), class-level (CA, PLAND, NP, PD, LPI,
# TE, ED, AI, COHESION, DIVISION, MESH), and landscape-level (PR, SHDI, SIDI, SHEI, CONTAG,
# LPI, TE, ED, DIVISION, MESH) metrics matching R `landscapemetrics`.

"""
    PatchMetricRow

Immutable patch-level FRAGSTATS record returned inside [`patch_metrics`](@ref).

Fields:
- `patch_id::Int`: unique 1-based connected-component identifier.
- `class::Int`: categorical land-cover class label.
- `n_cells::Int`: number of raster cells in the patch.
- `area::Float64`: patch area (in `cell_size^2` for `area_unit = :map`, or hectares for
  `area_unit = :hectares`).
- `perimeter::Float64`: patch perimeter (`p_cells * cell_size`).
- `para::Float64`: perimeter–area ratio (`perimeter / area` in map units; `m / ha` in
  `:hectares` mode).
- `shape::Float64`: FRAGSTATS raster shape index `P / min_P(n_cells) ≥ 1.0`.
- `frac::Float64`: fractal dimension index `2 ln(0.25 P) / ln(A)` (`1.0` for a single
  unit square cell).
"""
struct PatchMetricRow
    patch_id::Int
    class::Int
    n_cells::Int
    area::Float64
    perimeter::Float64
    para::Float64
    shape::Float64
    frac::Float64
end

"""
    ClassMetricRow

Immutable class-level FRAGSTATS record returned inside [`class_metrics`](@ref).

Fields:
- `class::Int`: categorical land-cover class label.
- `ca::Float64`: total class area (`CA`).
- `pland::Float64`: percentage of landscape occupied by class (`PLAND`, 0–100%).
- `np::Int`: number of patches (`NP`).
- `pd::Float64`: patch density (`PD`; patches per unit area in `:map` mode, patches per
  100 ha in `:hectares` mode).
- `lpi::Float64`: largest patch index (`LPI`, 0–100%).
- `te::Float64`: total class edge length (`TE`).
- `ed::Float64`: edge density (`ED`).
- `ai::Float64`: aggregation index (`AI`, 0–100%; `NaN` for single-cell class).
- `cohesion::Float64`: patch cohesion index (`COHESION`, 0–100%).
- `division::Float64`: landscape division index (`DIVISION`, `[0, 1)`).
- `mesh::Float64`: effective mesh size (`MESH`).
"""
struct ClassMetricRow
    class::Int
    ca::Float64
    pland::Float64
    np::Int
    pd::Float64
    lpi::Float64
    te::Float64
    ed::Float64
    ai::Float64
    cohesion::Float64
    division::Float64
    mesh::Float64
end

"""
    LandscapeMetricsResult

Immutable landscape-level FRAGSTATS summary returned by [`landscape_metrics`](@ref).

Fields:
- `pr::Int`: patch richness (`PR`, number of classes present).
- `shdi::Float64`: Shannon's diversity index (`SHDI = -∑ P_i ln P_i`).
- `sidi::Float64`: Simpson's diversity index (`SIDI = 1 - ∑ P_i^2`).
- `shei::Float64`: Shannon's evenness index (`SHEI = SHDI / ln(PR)`, `0.0` if `PR <= 1`).
- `contag::Float64`: contagion index (`CONTAG`, 0–100%; `NaN` if `PR <= 1`).
- `lpi::Float64`: landscape largest patch index (`LPI`, 0–100%).
- `te::Float64`: total landscape internal edge length (`TE`, single-counted).
- `ed::Float64`: landscape edge density (`ED`).
- `division::Float64`: landscape division index (`DIVISION`, `[0, 1)`).
- `mesh::Float64`: landscape effective mesh size (`MESH`).
- `total_area::Float64`: total valid landscape area.
- `n_cells::Int`: number of valid (non-nodata) cells.
- `n_patches::Int`: total number of patches across all classes.
- `directions::Int`: connectivity rule (`4` or `8`).
- `cell_size::Float64`: side length of one square cell.
- `area_unit::Symbol`: `:map` or `:hectares`.
"""
struct LandscapeMetricsResult
    pr::Int
    shdi::Float64
    sidi::Float64
    shei::Float64
    contag::Float64
    lpi::Float64
    te::Float64
    ed::Float64
    division::Float64
    mesh::Float64
    total_area::Float64
    n_cells::Int
    n_patches::Int
    directions::Int
    cell_size::Float64
    area_unit::Symbol
end

function _validate_frag_grid(grid::AbstractMatrix, directions::Int, cell_size::Real,
                             area_unit::Symbol)
    ny, nx = size(grid)
    (ny >= 1 && nx >= 1) ||
        throw(ResistanceDomainError(:grid, size(grid), "landscape grid must be non-empty"))
    directions in (4, 8) ||
        throw(ArgumentError("directions must be 4 or 8, got $directions"))
    cs = Float64(cell_size)
    (isfinite(cs) && cs > 0.0) ||
        throw(ArgumentError("cell_size must be finite and positive, got $cell_size"))
    area_unit in (:map, :hectares) ||
        throw(ArgumentError("area_unit must be :map or :hectares, got :$area_unit"))
    return ny, nx, cs
end

function _normalise_class_grid(grid::AbstractMatrix, nodata)
    ny, nx = size(grid)
    G = Matrix{Int}(undef, ny, nx)
    valid = BitMatrix(undef, ny, nx)
    n_valid = 0
    @inbounds for j in 1:nx, i in 1:ny
        v = grid[i, j]
        is_na = (v === missing) || (v === nothing) ||
                (v isa AbstractFloat && isnan(v)) ||
                (nodata !== nothing && isequal(v, nodata))
        if is_na
            valid[i, j] = false
            G[i, j] = 0
        else
            iv = Int(v)
            valid[i, j] = true
            G[i, j] = iv
            n_valid += 1
        end
    end
    n_valid >= 1 ||
        throw(ResistanceDomainError(:grid, n_valid,
                                    "landscape grid has zero valid (non-nodata) cells"))
    return G, valid, n_valid
end

"""
    label_patches(grid::AbstractMatrix; directions=8, nodata=nothing)

Connected-component patch labelling of a 2D integer land-cover raster using either
rook (`directions = 4`) or queen (`directions = 8`, FRAGSTATS default) neighbourhood
connectivity.

Returns a named tuple `(; labels, patch_classes, n_patches, valid_mask, n_valid)` where
`labels` has the same size as `grid` (`0` on `nodata` cells, `1:n_patches` on valid cells).
"""
function label_patches(grid::AbstractMatrix;
                       directions::Int=8,
                       nodata=nothing)
    ny, nx, _ = _validate_frag_grid(grid, directions, 1.0, :map)
    G, valid, n_valid = _normalise_class_grid(grid, nodata)
    labels = zeros(Int, ny, nx)
    patch_classes = Int[]
    nbrs = directions == 4 ?
           ((-1, 0), (1, 0), (0, -1), (0, 1)) :
           ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

    q_r = Int[]
    q_c = Int[]
    pid = 0
    @inbounds for c in 1:nx, r in 1:ny
        (valid[r, c] && labels[r, c] == 0) || continue
        pid += 1
        cls = G[r, c]
        push!(patch_classes, cls)
        labels[r, c] = pid
        empty!(q_r)
        empty!(q_c)
        push!(q_r, r)
        push!(q_c, c)
        head = 1
        while head <= length(q_r)
            cr = q_r[head]
            cc = q_c[head]
            head += 1
            for (dr, dc) in nbrs
                nr = cr + dr
                nc = cc + dc
                if 1 <= nr <= ny && 1 <= nc <= nx &&
                   valid[nr, nc] && labels[nr, nc] == 0 && G[nr, nc] == cls
                    labels[nr, nc] = pid
                    push!(q_r, nr)
                    push!(q_c, nc)
                end
            end
        end
    end
    return (; labels, patch_classes, n_patches=pid, valid_mask=valid, n_valid, classes=G)
end

# Exact FRAGSTATS minimum perimeter (in cell-sides) for a raster patch of n cells
function _min_raster_perimeter(n::Int)
    m = isqrt(n)
    rem = n - m * m
    if rem == 0
        return 4 * m
    elseif rem <= m
        return 4 * m + 2
    else
        return 4 * m + 4
    end
end

# Exact FRAGSTATS maximum single-count cardinal like-adjacencies for a class of n cells
function _max_like_adjacencies(n::Int)
    k = isqrt(n)
    m = n - k * k
    if m == 0
        return 2 * k * (k - 1)
    elseif m <= k
        return 2 * k * (k - 1) + 2 * m - 1
    else
        return 2 * k * (k - 1) + 2 * m - 2
    end
end

function _patch_geometry(labels::Matrix{Int}, n_patches::Int)
    ny, nx = size(labels)
    ncells = zeros(Int, n_patches)
    perim_sides = zeros(Int, n_patches)
    @inbounds for c in 1:nx, r in 1:ny
        p = labels[r, c]
        p == 0 && continue
        ncells[p] += 1
        # Cardinal 4-neighbour sides not belonging to the same patch p
        perim_sides[p] += (r == 1 || labels[r - 1, c] != p) ? 1 : 0
        perim_sides[p] += (r == ny || labels[r + 1, c] != p) ? 1 : 0
        perim_sides[p] += (c == 1 || labels[r, c - 1] != p) ? 1 : 0
        perim_sides[p] += (c == nx || labels[r, c + 1] != p) ? 1 : 0
    end
    return ncells, perim_sides
end

"""
    patch_metrics(grid::AbstractMatrix;
                  directions=8, cell_size=1.0, area_unit=:map,
                  shape_method=:continuous, nodata=nothing) -> Vector{PatchMetricRow}

Compute FRAGSTATS patch-level metrics (`area`, `perimeter`, `para`, `shape`, `frac`) for
every connected patch in `grid`.

- `directions = 8` (default, queen's case matching `landscapemetrics`) or `4` (rook's case).
- `area_unit = :map` reports areas in `cell_size^2`; `area_unit = :hectares` reports areas
  in hectares (`cell_size^2 / 10_000`, assuming `cell_size` in metres, matching FRAGSTATS
  and `landscapemetrics`).
- `shape_method = :continuous` (default, matching `landscapemetrics::lsm_p_shape`) uses
  `0.25 * perimeter / sqrt(area_map)`; `shape_method = :raster` uses the discrete
  FRAGSTATS 4 integer minimum-perimeter denominator `perim_sides / min_P(n_cells)`.
"""
function patch_metrics(grid::AbstractMatrix;
                       directions::Int=8,
                       cell_size::Real=1.0,
                       area_unit::Symbol=:map,
                       shape_method::Symbol=:continuous,
                       nodata=nothing)
    _, _, cs = _validate_frag_grid(grid, directions, cell_size, area_unit)
    shape_method in (:continuous, :raster) ||
        throw(ArgumentError("shape_method must be :continuous or :raster, got :$shape_method"))
    lp = label_patches(grid; directions, nodata)
    ncells, perim_sides = _patch_geometry(lp.labels, lp.n_patches)
    area_div = area_unit === :hectares ? 10_000.0 : 1.0
    cell_area_map = cs * cs

    rows = Vector{PatchMetricRow}(undef, lp.n_patches)
    for p in 1:lp.n_patches
        np = ncells[p]
        ps = perim_sides[p]
        a_map = np * cell_area_map
        a_out = a_map / area_div
        perim = ps * cs
        para = perim / a_out
        shape = shape_method === :continuous ? (0.25 * ps / sqrt(Float64(np))) :
                (ps / _min_raster_perimeter(np))
        frac = if a_map == 1.0 && abs(0.25 * perim - 1.0) <= 1e-12
            1.0
        elseif a_map == 1.0
            NaN
        else
            2.0 * log(0.25 * perim) / log(a_map)
        end
        rows[p] = PatchMetricRow(p, lp.patch_classes[p], np, a_out, perim, para, shape,
                                 frac)
    end
    return rows
end

"""
    class_metrics(grid::AbstractMatrix;
                  directions=8, cell_size=1.0, area_unit=:map,
                  count_boundary=false, nodata=nothing) -> Vector{ClassMetricRow}

Compute FRAGSTATS class-level pattern metrics (`CA`, `PLAND`, `NP`, `PD`, `LPI`, `TE`,
`ED`, `AI`, `COHESION`, `DIVISION`, `MESH`) for every land-cover class present in `grid`,
sorted by ascending class label.

- `count_boundary = false` (default, matching FRAGSTATS and `landscapemetrics`) counts only
  internal edges between cells of different classes in `TE` and `ED`; `count_boundary = true`
  includes outer landscape border edges.
"""
function class_metrics(grid::AbstractMatrix;
                       directions::Int=8,
                       cell_size::Real=1.0,
                       area_unit::Symbol=:map,
                       count_boundary::Bool=false,
                       nodata=nothing)
    ny, nx, cs = _validate_frag_grid(grid, directions, cell_size, area_unit)
    lp = label_patches(grid; directions, nodata)
    ncells, perim_sides = _patch_geometry(lp.labels, lp.n_patches)
    G = lp.classes
    valid = lp.valid_mask
    N_tot = lp.n_valid

    cls_list = sort!(unique(lp.patch_classes))
    cls_to_idx = Dict{Int,Int}(c => i for (i, c) in enumerate(cls_list))
    M = length(cls_list)

    # Single-count cardinal like-adjacencies g_cc and class boundary edge counts
    like_adj = zeros(Int, M)
    edge_cnt = zeros(Int, M)
    @inbounds for c in 1:nx, r in 1:ny
        valid[r, c] || continue
        ci = cls_to_idx[G[r, c]]
        # Check right and down internal edges (single count for like-adjacencies & internal edges)
        if r < ny && valid[r + 1, c]
            cj = cls_to_idx[G[r + 1, c]]
            if ci == cj
                like_adj[ci] += 1
            else
                edge_cnt[ci] += 1
                edge_cnt[cj] += 1
            end
        elseif count_boundary
            edge_cnt[ci] += 1
        end
        if c < nx && valid[r, c + 1]
            cj = cls_to_idx[G[r, c + 1]]
            if ci == cj
                like_adj[ci] += 1
            else
                edge_cnt[ci] += 1
                edge_cnt[cj] += 1
            end
        elseif count_boundary
            edge_cnt[ci] += 1
        end
        # Top and left outer/nodata boundaries when count_boundary = true
        if count_boundary
            (r == 1 || !valid[r - 1, c]) && (edge_cnt[ci] += 1)
            (c == 1 || !valid[r, c - 1]) && (edge_cnt[ci] += 1)
        end
    end

    # Group patches by class
    patches_by_cls = [Int[] for _ in 1:M]
    for p in 1:lp.n_patches
        push!(patches_by_cls[cls_to_idx[lp.patch_classes[p]]], p)
    end

    area_div = area_unit === :hectares ? 10_000.0 : 1.0
    cell_area = (cs * cs) / area_div
    total_area = N_tot * cell_area
    pd_mult = area_unit === :hectares ? 100.0 : 1.0
    sqrt_N = sqrt(Float64(N_tot))

    rows = Vector{ClassMetricRow}(undef, M)
    for (ci, cls) in enumerate(cls_list)
        pids = patches_by_cls[ci]
        np = length(pids)
        n_c = 0
        max_p = 0
        sum_a2_cells = 0.0
        sum_p = 0.0
        sum_p_sqrta = 0.0
        for p in pids
            a_p = ncells[p]
            p_p = perim_sides[p]
            n_c += a_p
            a_p > max_p && (max_p = a_p)
            sum_a2_cells += Float64(a_p)^2
            sum_p += Float64(p_p)
            sum_p_sqrta += Float64(p_p) * sqrt(Float64(a_p))
        end

        ca = n_c * cell_area
        pland = 100.0 * n_c / N_tot
        pd = (np / total_area) * pd_mult
        lpi = 100.0 * max_p / N_tot
        te = edge_cnt[ci] * cs
        ed = te / total_area

        max_g = _max_like_adjacencies(n_c)
        ai = max_g > 0 ? (100.0 * like_adj[ci] / max_g) : NaN

        cohesion = if N_tot <= 1 || sum_p_sqrta <= 0.0
            NaN
        else
            (1.0 - sum_p / sum_p_sqrta) / (1.0 - 1.0 / sqrt_N) * 100.0
        end

        division = 1.0 - sum_a2_cells / (Float64(N_tot)^2)
        mesh = (sum_a2_cells * cell_area^2) / total_area

        rows[ci] = ClassMetricRow(cls, ca, pland, np, pd, lpi, te, ed, ai, cohesion,
                                  division, mesh)
    end
    return rows
end

"""
    landscape_metrics(grid::AbstractMatrix;
                      directions=8, cell_size=1.0, area_unit=:map,
                      count_boundary=false, contag_method=:adjacency,
                      nodata=nothing) -> LandscapeMetricsResult

Compute FRAGSTATS landscape-level diversity, contagion, edge, and fragmentation metrics
(`PR`, `SHDI`, `SIDI`, `SHEI`, `CONTAG`, `LPI`, `TE`, `ED`, `DIVISION`, `MESH`).

- `contag_method = :adjacency` (default, matching `landscapemetrics::lsm_l_contag`) uses
  empirical joint adjacency frequencies `p_{ik} = g_{ik} / ∑_{a,b} g_{ab}`;
  `contag_method = :marginal` uses cell-proportion marginals
  `p_{ik} = P_i * (g_{ik} / ∑_b g_{ib})`.
"""
function landscape_metrics(grid::AbstractMatrix;
                           directions::Int=8,
                           cell_size::Real=1.0,
                           area_unit::Symbol=:map,
                           count_boundary::Bool=false,
                           contag_method::Symbol=:adjacency,
                           nodata=nothing)
    ny, nx, cs = _validate_frag_grid(grid, directions, cell_size, area_unit)
    contag_method in (:adjacency, :marginal) ||
        throw(ArgumentError("contag_method must be :adjacency or :marginal, got :$contag_method"))
    lp = label_patches(grid; directions, nodata)
    ncells, _ = _patch_geometry(lp.labels, lp.n_patches)
    G = lp.classes
    valid = lp.valid_mask
    N_tot = lp.n_valid

    cls_list = sort!(unique(lp.patch_classes))
    cls_to_idx = Dict{Int,Int}(c => i for (i, c) in enumerate(cls_list))
    m = length(cls_list)

    cls_counts = zeros(Int, m)
    # Double-count cardinal adjacency matrix g_ik for CONTAG (Li & Reynolds 1993)
    g_mat = zeros(Int, m, m)
    te_edges = 0
    @inbounds for c in 1:nx, r in 1:ny
        valid[r, c] || continue
        ci = cls_to_idx[G[r, c]]
        cls_counts[ci] += 1
        if r < ny && valid[r + 1, c]
            cj = cls_to_idx[G[r + 1, c]]
            g_mat[ci, cj] += 1
            g_mat[cj, ci] += 1
            ci != cj && (te_edges += 1)
        elseif count_boundary
            te_edges += 1
        end
        if c < nx && valid[r, c + 1]
            cj = cls_to_idx[G[r, c + 1]]
            g_mat[ci, cj] += 1
            g_mat[cj, ci] += 1
            ci != cj && (te_edges += 1)
        elseif count_boundary
            te_edges += 1
        end
        if count_boundary
            (r == 1 || !valid[r - 1, c]) && (te_edges += 1)
            (c == 1 || !valid[r, c - 1]) && (te_edges += 1)
        end
    end

    props = Float64[cls_counts[i] / N_tot for i in 1:m]
    shdi = -sum(p -> p > 0.0 ? p * log(p) : 0.0, props)
    sidi = 1.0 - sum(p -> p * p, props)
    shei = m > 1 ? (shdi / log(Float64(m))) : 0.0

    contag = if m <= 1
        NaN
    else
        acc = 0.0
        tot_g = sum(g_mat)
        if contag_method === :adjacency
            if tot_g > 0
                for k in 1:m, i in 1:m
                    gik = g_mat[i, k]
                    gik == 0 && continue
                    pik = gik / tot_g
                    acc += pik * log(pik)
                end
            end
        else
            for i in 1:m
                row_sum = sum(view(g_mat, i, :))
                row_sum == 0 && continue
                pi_v = props[i]
                for k in 1:m
                    gik = g_mat[i, k]
                    gik == 0 && continue
                    pik = pi_v * (gik / row_sum)
                    acc += pik * log(pik)
                end
            end
        end
        (1.0 + acc / (2.0 * log(Float64(m)))) * 100.0
    end

    area_div = area_unit === :hectares ? 10_000.0 : 1.0
    cell_area = (cs * cs) / area_div
    total_area = N_tot * cell_area
    max_p = isempty(ncells) ? 0 : maximum(ncells)
    lpi = 100.0 * max_p / N_tot
    te = te_edges * cs
    ed = te / total_area
    sum_a2_cells = sum(n -> Float64(n)^2, ncells)
    division = 1.0 - sum_a2_cells / (Float64(N_tot)^2)
    mesh = (sum_a2_cells * cell_area^2) / total_area

    return LandscapeMetricsResult(m, shdi, sidi, shei, contag, lpi, te, ed, division, mesh,
                                  total_area, N_tot, lp.n_patches, directions, cs,
                                  area_unit)
end
