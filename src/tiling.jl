# tiling.jl — 1-D tiling (i-dimension) for SpringsteelGrid
#
# Generic i-dimension tiling for all geometry types.
#
# Provides:
#   • calcTileSizes     — split a patch into tile sub-grids (Cartesian, Cylindrical, Spherical, fallback)
#   • num_columns       — number of j×k spectral columns (Cartesian grids not yet in transforms files)
#   • allocateSplineBuffer — allocate the radial derivative buffer for tile transforms
#   • getBorderSpectral — extract halo B-vector rows as a sparse matrix
#   • calcPatchMap      — SparseMatrixCSC marking inner (non-halo) tile region in patch spectral
#   • calcHaloMap       — SparseMatrixCSC marking 3-row halo between adjacent tiles
#   • sumSpectralTile!  — accumulate tile spectral into patch spectral
#   • setSpectralTile!  — zero patch then write tile spectral into it
#   • sumSharedSpectral — write tile interior + halo into a SharedArray
#   • splineTransform!  — SA (B→A) transform on shared spectral data (2-arg variant)
#   • tileTransform!    — A-coefficients → physical (4-arg variant)
#
# Must be included AFTER types.jl, factory.jl, transforms_cartesian.jl,
#   transforms_cylindrical.jl, and transforms_spherical.jl.
#
# ────────────────────────────────────────────────────────────────────────────────
# CONCURRENCY WARNINGS (see Developer Notes for full details):
#
#   RACE-1: sumSharedSpectral writes to SharedArray halo zones non-atomically.
#            Callers must serialize halo-zone writes across workers.
#
#   RACE-2: tileTransform! is @threads-safe ONLY because ibasis.data[:, v] and
#            physical[:, v, :] are fully independent per v. Do not share basis
#            objects across variables without reviewing this invariant. The 1-D,
#            RiRk, RRR and RLR methods are threaded over variables (the RiRk/RRR/RLR
#            ones with per-chunk scratch, `_tileTransform_chunked!`; RLR's shared
#            rings get per-chunk buffer copies).
#
#   RACE-3: splineTransform! reads from SharedArray. The caller must ensure
#            the shared array is fully populated before any parallel reads begin.
# ────────────────────────────────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────────────────
# Internal helper: create a tile grid from patch params and new tile bounds
# ────────────────────────────────────────────────────────────────────────────

"""
    _create_tile_from_patch(patch, iMin, iMax, num_cells, spectralIndexL, tile_num) -> SpringsteelGrid

Internal: create a tile grid sharing the same geometry, basis type, BCs, and variables as
`patch`, but spanning the sub-domain `[iMin, iMax]` with `num_cells` spline cells.  The
`spectralIndexL` parameter determines where this tile's spectral coefficients map within the
patch spectral array.

All derived dimensions (`iDim`, `b_iDim`, `jDim`, `b_jDim`, `patchOffsetL`, etc.) are
computed automatically by [`createGrid`](@ref) / [`compute_derived_params`](@ref).
"""
function _create_tile_from_patch(patch::SpringsteelGrid,
                                  iMin::Float64, iMax::Float64,
                                  num_cells::int, spectralIndexL::int,
                                  tile_num::int)
    # Global mish offset of the tile. On a cylinder the ring index i' = patchOffsetL + r fixes the
    # ring. On a sphere the colatitude does, scaled by the number of latitudes: there
    # iDim + patchOffsetL is that number N (ring size 4 round(sin(θ) N), wavenumbers up to N) and
    # has no other use, so a tile must have its patch's N, whichever latitudes it holds.
    spherical = patch isa SpringsteelGrid{SphericalGeometry}
    offset = spherical ? patch.params.patchOffsetL + (patch.params.num_cells - num_cells) * patch.params.mubar :
                         patch.params.patchOffsetL + (spectralIndexL - 1) * patch.params.mubar
    tile_gp = SpringsteelGridParameters(
        geometry       = patch.params.geometry,
        iMin           = iMin,
        iMax           = iMax,
        num_cells      = num_cells,
        l_q            = patch.params.l_q,
        BCL            = patch.params.BCL,
        BCR            = patch.params.BCR,
        jMin           = patch.params.jMin,
        jMax           = patch.params.jMax,
        max_wavenumber = patch.params.max_wavenumber,
        # Spline j/k axes are untouched by i-tiling, so inherit the patch's
        # already-resolved cell counts rather than re-deriving them from the
        # tile's narrower i-domain. (0 for Fourier/Chebyshev axes, which is the
        # "unset" sentinel and leaves their own derivation alone.)
        num_cells_j    = patch.params.num_cells_j,
        num_cells_k    = patch.params.num_cells_k,
        kMin           = patch.params.kMin,
        kMax           = patch.params.kMax,
        kDim           = patch.params.kDim,
        BCU            = patch.params.BCU,
        BCD            = patch.params.BCD,
        BCB            = patch.params.BCB,
        BCT            = patch.params.BCT,
        vars           = patch.params.vars,
        fourier_filter = patch.params.fourier_filter,
        chebyshev_filter = patch.params.chebyshev_filter,
        spline_filter  = patch.params.spline_filter,
        positivity     = patch.params.positivity,
        mubar          = patch.params.mubar,
        quadrature     = patch.params.quadrature,
        spectralIndexL = spectralIndexL,
        # Compose the patch's own physical offset (nonzero for nest annulus
        # patches whose ring numbering / wavenumber support follows the GLOBAL
        # grid) with the tile's position inside the patch. spectralIndexL stays
        # patch-relative — it windows the tile into the patch spectral array —
        # while patchOffsetL carries the global mish offset. For ordinary
        # patches (patchOffsetL == 0) this reduces to the previous derivation.
        patchOffsetL   = offset,
        tile_num       = tile_num,
        i_weight       = patch.params.i_weight,
        wavenumber_cut = patch.params.wavenumber_cut,
        BCL_wavenumber = patch.params.BCL_wavenumber,
        axis_regularity = patch.params.axis_regularity,
        max_ring_points = patch.params.max_ring_points,
        capped_ring_layout = patch.params.capped_ring_layout)
    tile = createGrid(tile_gp)
    return spherical ? _with_patch_rings(tile, patch) : tile
end

# A spherical ring has 4 round(sin(θ) N) points. Where sin(θ) N is a half (θ = π/6 and odd N: 9 cells
# on [0, π]), the last bit of θ decides the rounding, and a tile's θ, counted from its own iMin, can
# differ from the patch's there. The patch's rings win. `tile` itself is returned when they agree.
function _with_patch_rings(tile::SpringsteelGrid{SphericalGeometry}, patch::SpringsteelGrid{SphericalGeometry})
    gp = tile.params
    rings = view(patch.jbasis.data, (gp.spectralIndexL - 1) * gp.mubar .+ (1:gp.iDim), :)
    size(rings) == size(tile.jbasis.data) &&
        all(t.params.yDim == p.params.yDim for (t, p) in zip(tile.jbasis.data, rings)) && return tile
    jDim = sum(r.params.yDim for r in view(rings, :, 1))
    gp = _update_gp(gp; jDim = jDim, b_jDim = sum(1 + r.params.yDim ÷ 2 for r in view(rings, :, 1)))
    levels = size(tile.physical, 1) ÷ tile.params.jDim
    return typeof(tile)(gp, tile.ibasis, typeof(tile.jbasis)([Fourier.Fourier1D(r.params) for r in rings]),
                        tile.kbasis, tile.spectral,
                        zeros(Float64, jDim * levels, size(tile.physical, 2), size(tile.physical, 3)))
end

# ────────────────────────────────────────────────────────────────────────────
# calcTileSizes — Cartesian
# ────────────────────────────────────────────────────────────────────────────

"""
    calcTileSizes(patch::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, J, K}, num_tiles) -> Vector{SpringsteelGrid}
    calcTileSizes(patch::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, J, K}, num_tiles) -> Vector{SpringsteelGrid}
    calcTileSizes(patch::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, J, K}, num_tiles) -> Vector{SpringsteelGrid}
    calcTileSizes(patch::SpringsteelGrid, num_tiles) -> Vector{SpringsteelGrid}

Split a patch grid into `num_tiles` sub-domain tile grids and return them as a vector.

Each tile is a fully-initialized `SpringsteelGrid` sharing the same geometry type, basis
functions, boundary conditions, and variable map as `patch`, but spanning a sub-domain
`[iMin_tile, iMax_tile]`.  The tile's `params.spectralIndexL` records its position within
the patch spectral array.

# Splitting strategies

| Geometry | Strategy |
|:-------- |:-------- |
| `CartesianGeometry` | Uniform: distribute physical gridpoints (`iDim`) evenly; each tile gets `⌈iDim/num_tiles⌉` or `⌊iDim/num_tiles⌋` gridpoints |
| `CylindricalGeometry` | Workload-balanced: distribute total Fourier ring gridpoints (`jDim`) as evenly as possible while maintaining ≥ 3 cells per tile |
| `SphericalGeometry` | Workload-balanced: same as Cylindrical using sin(θ)-weighted ring sizes |

All dispatch variants require the i-dimension to use a `SplineBasisArray` (spline basis is
required for domain decomposition).  The fallback (non-`SplineBasisArray` i-basis) returns a
single-element vector `[patch]` if `num_tiles == 1`, otherwise throws `DomainError`.

# Arguments
- `patch`: Full-domain patch grid
- `num_tiles::Int64`: Number of tiles to create

# Returns
`Vector{typeof(patch)}` of length `num_tiles`, each a valid `SpringsteelGrid` with:
- `params.num_cells >= 3` (minimum 3 spline cells per tile)
- `params.iDim >= 9` (minimum 9 physical gridpoints per tile)
- `params.spectralIndexL` set to its global offset within the patch spectral array

# Throws
- `DomainError` if the patch cannot be split into `num_tiles` tiles each with ≥ 3 cells
  (or ≥ 9 gridpoints for Cartesian), or if tiling is requested on a non-Spline i-dimension.

# Example
```julia
gp = SpringsteelGridParameters(geometry="R", num_cells=12, iMin=0.0, iMax=100.0,
                                 vars=Dict("u"=>1),
                                 BCL=Dict("u"=>CubicBSpline.R0),
                                 BCR=Dict("u"=>CubicBSpline.R0))
patch = createGrid(gp)
tiles = calcTileSizes(patch, 4)
length(tiles) == 4  # true
all(t.params.num_cells >= 3 for t in tiles)  # true
```

See also: [`calcPatchMap`](@ref), [`calcHaloMap`](@ref), [`allocateSplineBuffer`](@ref)
"""
function calcTileSizes(patch::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, J, K},
                        num_tiles::int) where {J, K}
    num_gridpoints = patch.params.iDim
    q, r_rem = divrem(num_gridpoints, num_tiles)
    tile_sizes = [i <= r_rem ? q+1 : q for i = 1:num_tiles]

    if any(x -> x < 9, tile_sizes)
        throw(DomainError(num_tiles,
            "Too many tiles for this grid (need at least 3 cells = 9 gridpoints per tile)"))
    end

    DX    = (patch.params.iMax - patch.params.iMin) / patch.params.num_cells
    iMins = zeros(Float64, num_tiles)
    iMaxs = zeros(Float64, num_tiles)
    nc    = zeros(Int64,   num_tiles)
    siL   = ones(Int64,    num_tiles)

    iMins[1] = patch.params.iMin
    nc[1]    = Int64(ceil(tile_sizes[1] / patch.params.mubar))
    iMaxs[1] = nc[1] * DX + iMins[1]

    for i in 2:num_tiles-1
        iMins[i] = iMaxs[i-1]
        nc[i]    = Int64(ceil(tile_sizes[i] / patch.params.mubar))
        iMaxs[i] = nc[i] * DX + iMins[i]
        siL[i]   = nc[i-1] + siL[i-1]
    end

    if num_tiles > 1
        iMins[num_tiles] = iMaxs[num_tiles-1]
        iMaxs[num_tiles] = patch.params.iMax
        siL[num_tiles]   = nc[num_tiles-1] + siL[num_tiles-1]
        nc[num_tiles]    = patch.params.num_cells - siL[num_tiles] + 1
    end

    tiles = Vector{typeof(patch)}(undef, num_tiles)
    for i in 1:num_tiles
        tiles[i] = _create_tile_from_patch(patch, iMins[i], iMaxs[i], nc[i], siL[i], i)
    end
    return tiles
end

# ────────────────────────────────────────────────────────────────────────────
# calcTileSizes — Cylindrical
# ────────────────────────────────────────────────────────────────────────────

function calcTileSizes(patch::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, J, K},
                        num_tiles::int) where {J, K}
    if patch.params.num_cells / num_tiles < 3.0
        throw(DomainError(num_tiles,
            "Too many tiles for this grid (need at least 3 cells per tile)"))
    end

    DX    = (patch.params.iMax - patch.params.iMin) / patch.params.num_cells
    iMins = zeros(Float64, num_tiles)
    iMaxs = zeros(Float64, num_tiles)
    nc    = zeros(Int64,   num_tiles)
    siL   = ones(Int64,    num_tiles)

    if num_tiles == 1
        iMins[1] = patch.params.iMin
        iMaxs[1] = patch.params.iMax
        nc[1]    = patch.params.num_cells
    else
        # Compute lpoints per ring for workload balancing (identical to RL_Grid.calcTileSizes)
        lpoints = [patch.jbasis.data[r, 1].params.yDim for r in 1:patch.params.iDim]
        jDim    = patch.params.jDim
        q, r_rem = divrem(jDim, num_tiles)
        tile_targets = [i <= r_rem ? q+1 : q for i = 1:num_tiles]

        tile_count = zeros(Int64, num_tiles)
        nc[:] .= 0
        target = 1.0
        while any(nc .< 3) && target > 0.1
            t          = num_tiles
            cell_count = 0
            target    -= 0.1
            tile_count[:] .= 0
            nc[:] .= 0
            tile_min = Int64(floor(target * tile_targets[1]))
            for ri in patch.params.iDim:-1:1
                tile_count[t] += lpoints[ri]
                if ri % 3 == 0
                    cell_count += 1
                    if cell_count >= 3 && tile_count[t] >= tile_min
                        nc[t] = cell_count
                        cell_count = 0
                        t -= 1
                    end
                end
                if t == 0; break; end
            end
            nc[1] = patch.params.num_cells - sum(nc[2:end])
        end

        if any(nc .< 3)
            throw(DomainError(num_tiles,
                "Too many tiles for this grid (need at least 3 cells per tile)"))
        end

        iMins[1] = patch.params.iMin
        iMaxs[1] = nc[1] * DX + iMins[1]

        for i in 2:num_tiles-1
            iMins[i] = iMaxs[i-1]
            iMaxs[i] = nc[i] * DX + iMins[i]
            siL[i]   = nc[i-1] + siL[i-1]
        end

        iMins[num_tiles] = iMaxs[num_tiles-1]
        iMaxs[num_tiles] = patch.params.iMax
        siL[num_tiles]   = nc[num_tiles-1] + siL[num_tiles-1]
        nc[num_tiles]    = patch.params.num_cells - sum(nc[1:end-1])
    end

    tiles = Vector{typeof(patch)}(undef, num_tiles)
    for i in 1:num_tiles
        tiles[i] = _create_tile_from_patch(patch, iMins[i], iMaxs[i], nc[i], siL[i], i)
    end
    return tiles
end

# ────────────────────────────────────────────────────────────────────────────
# calcTileSizes — Spherical (same workload-balancing logic as Cylindrical)
# ────────────────────────────────────────────────────────────────────────────

function calcTileSizes(patch::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, J, K},
                        num_tiles::int) where {J, K}
    if patch.params.num_cells / num_tiles < 3.0
        throw(DomainError(num_tiles,
            "Too many tiles for this grid (need at least 3 cells per tile)"))
    end

    DX    = (patch.params.iMax - patch.params.iMin) / patch.params.num_cells
    iMins = zeros(Float64, num_tiles)
    iMaxs = zeros(Float64, num_tiles)
    nc    = zeros(Int64,   num_tiles)
    siL   = ones(Int64,    num_tiles)

    if num_tiles == 1
        iMins[1] = patch.params.iMin
        iMaxs[1] = patch.params.iMax
        nc[1]    = patch.params.num_cells
    else
        # Compute lpoints per ring using sin(θ) ring-size formula
        mishpts = patch.ibasis.data[1, 1].mishPoints
        max_ri  = patch.params.iDim + patch.params.patchOffsetL
        lpoints = [_sph_ring_dims(mishpts[r], max_ri)[1] for r in 1:patch.params.iDim]

        jDim    = patch.params.jDim
        q, r_rem = divrem(jDim, num_tiles)
        tile_targets = [i <= r_rem ? q+1 : q for i = 1:num_tiles]

        tile_count = zeros(Int64, num_tiles)
        nc[:] .= 0
        target = 1.0
        while any(nc .< 3) && target > 0.1
            t          = num_tiles
            cell_count = 0
            target    -= 0.1
            tile_count[:] .= 0
            nc[:] .= 0
            tile_min = Int64(floor(target * tile_targets[1]))
            for ri in patch.params.iDim:-1:1
                tile_count[t] += lpoints[ri]
                if ri % 3 == 0
                    cell_count += 1
                    if cell_count >= 3 && tile_count[t] >= tile_min
                        nc[t] = cell_count
                        cell_count = 0
                        t -= 1
                    end
                end
                if t == 0; break; end
            end
            nc[1] = patch.params.num_cells - sum(nc[2:end])
        end

        if any(nc .< 3)
            throw(DomainError(num_tiles,
                "Too many tiles for this grid (need at least 3 cells per tile)"))
        end

        iMins[1] = patch.params.iMin
        iMaxs[1] = nc[1] * DX + iMins[1]

        for i in 2:num_tiles-1
            iMins[i] = iMaxs[i-1]
            iMaxs[i] = nc[i] * DX + iMins[i]
            siL[i]   = nc[i-1] + siL[i-1]
        end

        iMins[num_tiles] = iMaxs[num_tiles-1]
        iMaxs[num_tiles] = patch.params.iMax
        siL[num_tiles]   = nc[num_tiles-1] + siL[num_tiles-1]
        nc[num_tiles]    = patch.params.num_cells - sum(nc[1:end-1])
    end

    tiles = Vector{typeof(patch)}(undef, num_tiles)
    for i in 1:num_tiles
        tiles[i] = _create_tile_from_patch(patch, iMins[i], iMaxs[i], nc[i], siL[i], i)
    end
    return tiles
end

# ────────────────────────────────────────────────────────────────────────────
# calcTileSizes — fallback (non-Spline i-basis)
# ────────────────────────────────────────────────────────────────────────────

function calcTileSizes(patch::SpringsteelGrid, num_tiles::int)
    num_tiles == 1 || throw(DomainError(num_tiles,
        "Tiling requires a Spline basis in the i-dimension"))
    return [patch]
end

# ────────────────────────────────────────────────────────────────────────────
# num_columns — Cartesian grids
# (Cylindrical and Spherical are defined in transforms_cylindrical.jl /
#  transforms_spherical.jl and return 0 for RL and SL.)
# ────────────────────────────────────────────────────────────────────────────

"""
    num_columns(grid::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray}) -> Int

Return `0` for 1-D Cartesian grids: there is no vertical column decomposition,
so model drivers advance all points as a single column. Matches the RL/SL
convention (and the pre-1.0 `R_Grid` behavior).

See also: [`allocateSplineBuffer`](@ref)
"""
function num_columns(grid::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray})
    return 0
end

"""
    num_columns(grid::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, <:SplineBasisArray, NoBasisArray}) -> Int

Return `b_jDim` for 2-D Cartesian Spline×Spline (RR) grids: one radial spline
column per j-spectral mode.
"""
function num_columns(grid::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, <:SplineBasisArray, NoBasisArray})
    return grid.params.b_jDim
end

"""
    num_columns(grid::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, <:ChebyshevBasisArray}) -> Int

Return `iDim` for 2-D Cartesian Spline×Chebyshev (RZ) grids: the number of
physical vertical columns (one per horizontal gridpoint). Model drivers advance
the state one vertical column at a time, matching the RLZ/SLZ convention (and
the pre-1.0 `RZ_Grid` behavior, which returned `rDim`).
"""
function num_columns(grid::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, <:ChebyshevBasisArray})
    return grid.params.iDim
end

"""
    num_columns(grid::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, <:SplineBasisArray}) -> Int

Return `iDim` for 2-D Cartesian Spline×Spline-in-k (RiRk) grids: the number of
physical vertical columns (one per horizontal gridpoint), matching the RZ
convention.
"""
function num_columns(grid::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, <:SplineBasisArray})
    return grid.params.iDim
end

"""
    num_columns(grid::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, <:SplineBasisArray, <:SplineBasisArray}) -> Int

Return `iDim * jDim` for 3-D Cartesian Spline×Spline×Spline (RRR) grids: the
number of physical vertical columns (one per horizontal gridpoint), matching
the RZ/RiRk and RLZ/RLR/SLZ/SLR convention that model drivers advance the
state one z-fastest vertical column at a time. (Previously returned the
spectral count `b_jDim * b_kDim`, which no caller used.)
"""
function num_columns(grid::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, <:SplineBasisArray, <:SplineBasisArray})
    return grid.params.iDim * grid.params.jDim
end

# ────────────────────────────────────────────────────────────────────────────
# allocateSplineBuffer
# ────────────────────────────────────────────────────────────────────────────

"""
    allocateSplineBuffer(tile::SpringsteelGrid) -> Array{Float64}

Allocate the spline derivative buffer needed by [`tileTransform!`](@ref) for this tile type.

| Grid type | Buffer shape | Usage |
|:--------- |:------------ |:----- |
| 1-D Cartesian (`R`) | `(1,)` trivial | unused; included for API uniformity |
| 2-D Cylindrical (`RL`) | `(iDim, 2, nvars)` | real + imaginary radial evaluations |
| 2-D Spherical (`SL`) | `(iDim, 2, nvars)` | same as Cylindrical |
| 2-D Cartesian Spline×Spline (`RR`) | `(iDim, b_jDim, nvars)` | j-mode radial evaluations |
| 2-D Cartesian Spline×Chebyshev (`RZ`) | `(iDim, b_kDim, nvars)` | Chebyshev-mode radial evaluations |
| 3-D Cartesian Spline×Spline×Spline (`RRR`) | `(iDim, b_jDim, b_kDim, nvars)` | j×k mode radial evaluations |
| 3-D Cylindrical (`RLZ`) | `(iDim, 3, b_kDim, nvars)` | k=0 / real / imag × Chebyshev levels |
| 3-D Spherical (`SLZ`) | `(iDim, 3, b_kDim, nvars)` | same as RLZ |
| All other | `(1,)` trivial | fallback |

# Arguments
- `tile`: A `SpringsteelGrid` sub-domain tile (or the full patch for single-tile runs)

# Returns
`Array{Float64}` of the appropriate shape; all zeros.

See also: [`tileTransform!`](@ref), [`calcTileSizes`](@ref)
"""
function allocateSplineBuffer(tile::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray})
    return zeros(Float64, 1)
end

function allocateSplineBuffer(tile::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray})
    return zeros(Float64, tile.params.iDim, 2, length(tile.params.vars))
end

function allocateSplineBuffer(tile::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray})
    return zeros(Float64, tile.params.iDim, 2, length(tile.params.vars))
end

function allocateSplineBuffer(tile::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, <:SplineBasisArray, NoBasisArray})
    return zeros(Float64, tile.params.iDim, tile.params.b_jDim, length(tile.params.vars))
end

# RZ (Chebyshev k) and RiRk (spline k) share the same (iDim, b_kDim, nvars) buffer shape.
function allocateSplineBuffer(tile::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}})
    return zeros(Float64, tile.params.iDim, tile.params.b_kDim, length(tile.params.vars))
end

# 3D Cartesian Spline×Spline×Spline (RRR)
# Buffer shape matches splineBuffer_r used in gridTransform!: (iDim, b_jDim, b_kDim) per variable.
function allocateSplineBuffer(tile::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, <:SplineBasisArray, <:SplineBasisArray})
    return zeros(Float64, tile.params.iDim, tile.params.b_jDim, tile.params.b_kDim, length(tile.params.vars))
end

# 3D Cylindrical Spline×Fourier×{Chebyshev or Spline}  (RLZ / RLR)
# Buffer shape: (iDim, 3, b_kDim, nvars) — 3 columns per k coefficient level for k=0, k≥1 real, k≥1 imag.
function allocateSplineBuffer(tile::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}})
    return zeros(Float64, tile.params.iDim, 3, tile.params.b_kDim, length(tile.params.vars))
end

# 3D Spherical Spline×Fourier×{Chebyshev or Spline}  (SLZ / SLR) — identical layout to RLZ.
function allocateSplineBuffer(tile::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}})
    return zeros(Float64, tile.params.iDim, 3, tile.params.b_kDim, length(tile.params.vars))
end

# Generic fallback: any unspecialized tile types
function allocateSplineBuffer(tile::SpringsteelGrid)
    return zeros(Float64, 1)
end

# ────────────────────────────────────────────────────────────────────────────
# getBorderSpectral
# ────────────────────────────────────────────────────────────────────────────

"""
    getBorderSpectral(grid::SpringsteelGrid) -> SparseMatrixCSC{Float64, Int64}

Extract the rightmost 3 B-vector rows of the tile spectral array as a sparse matrix
keyed to the tile's global patch indices.  These rows overlap with the adjacent tile's
leftmost halo zone and must be accumulated (not exclusively written) in
[`sumSharedSpectral`](@ref).

For a tile with `b_iDim` spline coefficients and `spectralIndexR = spectralIndexL + b_iDim − 1`:
- Tile source rows: `b_iDim-2 : b_iDim`
- Patch destination rows: `spectralIndexR-2 : spectralIndexR`

For cylindrical/spherical grids the same 3-row extraction applies to every wavenumber block,
but only the wavenumber-0 block is implemented here (sufficient for 1-D halo transfer).

# Arguments
- `grid`: `SpringsteelGrid` tile (or patch for the no-halo single-tile case)

# Returns
`SparseMatrixCSC{Float64, Int64}` of size `(spectral_rows, nvars)` with 3 non-zero rows.

See also: [`sumSharedSpectral`](@ref), [`calcHaloMap`](@ref)
"""
function getBorderSpectral(grid::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray})
    n     = size(grid.spectral, 1)
    nvars = size(grid.spectral, 2)
    border_arr = zeros(Float64, n, nvars)
    biL = grid.params.spectralIndexR - 2
    biR = grid.params.spectralIndexR
    tiL = grid.params.b_iDim - 2
    tiR = grid.params.b_iDim
    if biL >= 1 && biR <= n && tiL >= 1
        border_arr[biL:biR, :] .= grid.spectral[tiL:tiR, :]
    end
    return sparse(border_arr)
end

# CylindricalGeometry 2-D (RL) — extract last-3-row halo from every wavenumber block.
# Spectral layout mirrors sumSpectralTile!:
#   k=0   block : tile rows      1 :   b_iDim
#   k real (p=k*2): tile rows (p-1)*b_iDim+1 : p*b_iDim
#   k imag (p=k*2): tile rows   p*b_iDim+1   : (p+1)*b_iDim
# Halo = last 3 rows of each block, stored in tile-internal coordinates.
# Returns SparseMatrixCSC of size (n, nvars) with nnz = 3*(1+2*kDim)*nvars.
function getBorderSpectral(grid::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray})
    n      = size(grid.spectral, 1)
    nvars  = size(grid.spectral, 2)
    b_iDim = grid.params.b_iDim
    kDim   = grid.params.iDim + grid.params.patchOffsetL

    border_arr = zeros(Float64, n, nvars)

    # k=0 block halo
    if b_iDim >= 3
        border_arr[b_iDim-2:b_iDim, :] .= grid.spectral[b_iDim-2:b_iDim, :]
    end

    for k in 1:kDim
        t = k * 2
        # Real part block: ends at t*b_iDim
        te = t * b_iDim
        if te >= 3 && te <= n
            border_arr[te-2:te, :] .= grid.spectral[te-2:te, :]
        end
        # Imaginary part block: ends at (t+1)*b_iDim
        te2 = (t + 1) * b_iDim
        if te2 >= 3 && te2 <= n
            border_arr[te2-2:te2, :] .= grid.spectral[te2-2:te2, :]
        end
    end

    return sparse(border_arr)
end

# SphericalGeometry 2-D (SL) — identical wavenumber layout to CylindricalGeometry 2-D (RL).
function getBorderSpectral(grid::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray})
    n      = size(grid.spectral, 1)
    nvars  = size(grid.spectral, 2)
    b_iDim = grid.params.b_iDim
    kDim   = grid.params.iDim + grid.params.patchOffsetL

    border_arr = zeros(Float64, n, nvars)

    # k=0 block halo
    if b_iDim >= 3
        border_arr[b_iDim-2:b_iDim, :] .= grid.spectral[b_iDim-2:b_iDim, :]
    end

    for k in 1:kDim
        t = k * 2
        # Real part block: ends at t*b_iDim
        te = t * b_iDim
        if te >= 3 && te <= n
            border_arr[te-2:te, :] .= grid.spectral[te-2:te, :]
        end
        # Imaginary part block: ends at (t+1)*b_iDim
        te2 = (t + 1) * b_iDim
        if te2 >= 3 && te2 <= n
            border_arr[te2-2:te2, :] .= grid.spectral[te2-2:te2, :]
        end
    end

    return sparse(border_arr)
end

# Generic fallback for multi-D Cartesian grids and RLZ/SLZ:
# return a sparse zero matrix (avoids errors; callers that need halo extraction
# for full Cylindrical/Spherical tiling should use the specialized variants).
function getBorderSpectral(grid::SpringsteelGrid)
    n     = size(grid.spectral, 1)
    nvars = size(grid.spectral, 2)
    return spzeros(Float64, n, nvars)
end

# ────────────────────────────────────────────────────────────────────────────
# calcPatchMap
# ────────────────────────────────────────────────────────────────────────────

"""
    calcPatchMap(patch::SpringsteelGrid, tile::SpringsteelGrid) -> SparseMatrixCSC{Float64, Int64}

Return a sparse matrix marking the **inner (non-halo) region** of `tile` within the
`patch` spectral array.

The inner region is defined as `spectralIndexL : spectralIndexR - 3` in the 1-D (k=0
wavenumber) block.  The last 3 rows are the halo (overlap with the next tile) identified
by [`calcHaloMap`](@ref).  For cylindrical/spherical grids the same inner-region logic
applies to every wavenumber block.

# Returns
`SparseMatrixCSC{Float64, Int64}` of size `(spectral_rows, nvars)` with `1.0` entries
at the inner-region rows and `0.0` elsewhere.

# Note
The Cartesian 1-D method returns `nnz == (spectralIndexR-3 − spectralIndexL + 1) * nvars`;
the Cylindrical method returns `nnz == (b_iDim-4) * nvars * (2*kDim+1)`.

See also: [`calcHaloMap`](@ref), [`sumSharedSpectral`](@ref)
"""
function calcPatchMap(patch::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray},
                       tile::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray})
    n     = size(patch.spectral, 1)
    nvars = size(patch.spectral, 2)
    siL   = tile.params.spectralIndexL
    siR_inner = tile.params.spectralIndexR - 3
    map_arr = spzeros(Float64, n, nvars)
    if siL <= siR_inner && siR_inner <= n
        map_arr[siL:siR_inner, :] .= 1.0
    end
    return map_arr
end

function calcPatchMap(patch::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray},
                       tile::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray})
    n           = size(patch.spectral, 1)
    nvars       = size(patch.spectral, 2)
    # Max Fourier wavenumber representable by this tile
    kDim        = tile.params.iDim + tile.params.patchOffsetL
    siL         = tile.params.spectralIndexL
    patchStride = patch.params.b_iDim
    tileShare   = tile.params.b_iDim - 4  # inner rows (excluding 3-row halo)

    map_arr = spzeros(Float64, n, nvars)

    # Wavenumber 0
    p2 = siL + tileShare
    if p2 <= n
        map_arr[siL:p2, :] .= 1.0
    end

    for k in 1:kDim
        i = k * 2
        # Real part
        p1 = ((i-1)*patchStride) + siL
        p2 = p1 + tileShare
        if p1 >= 1 && p2 <= n
            map_arr[p1:p2, :] .= 1.0
        end
        # Imaginary part
        p1 = (i*patchStride) + siL
        p2 = p1 + tileShare
        if p1 >= 1 && p2 <= n
            map_arr[p1:p2, :] .= 1.0
        end
    end
    return map_arr
end

# SphericalGeometry 2-D (SL) — identical layout to CylindricalGeometry 2-D (RL)
function calcPatchMap(patch::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray},
                       tile::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray})
    n           = size(patch.spectral, 1)
    nvars       = size(patch.spectral, 2)
    kDim        = tile.params.iDim + tile.params.patchOffsetL
    siL         = tile.params.spectralIndexL
    patchStride = patch.params.b_iDim
    tileShare   = tile.params.b_iDim - 4   # inner rows (excluding 3-row halo)

    map_arr = spzeros(Float64, n, nvars)

    # Wavenumber 0
    p2 = siL + tileShare
    if p2 <= n
        map_arr[siL:p2, :] .= 1.0
    end

    for k in 1:kDim
        i = k * 2
        # Real part
        p1 = ((i-1)*patchStride) + siL
        p2 = p1 + tileShare
        if p1 >= 1 && p2 <= n
            map_arr[p1:p2, :] .= 1.0
        end
        # Imaginary part
        p1 = (i*patchStride) + siL
        p2 = p1 + tileShare
        if p1 >= 1 && p2 <= n
            map_arr[p1:p2, :] .= 1.0
        end
    end
    return map_arr
end

# 3D Cylindrical (RLZ) — z-major, wavenumber-interleaved per z-level.
# RLZ spectral layout: z-level z_b (1-indexed) base = (z_b-1)*zstride_p (0-indexed),
# zstride_p = b_iDim_p * (1 + 2*kDim).  RLZ convention: p = (k-1)*2 for k≥1.
# Inner region per block = first (b_iDim_t - 4) rows (excluding 3-row halo).
function calcPatchMap(patch::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}},
                       tile::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}})
    n           = size(patch.spectral, 1)
    nvars       = size(patch.spectral, 2)
    kDim        = tile.params.iDim + tile.params.patchOffsetL
    b_kDim      = tile.params.b_kDim
    siL         = tile.params.spectralIndexL
    b_iDim_p    = patch.params.b_iDim
    patch_kDim  = patch.params.iDim + patch.params.patchOffsetL
    wn_stride_p = b_iDim_p * (1 + 2 * patch_kDim)
    tileShare   = tile.params.b_iDim - 4  # inner rows per block (excluding 3-row halo)

    map_arr = spzeros(Float64, n, nvars)

    for z_b in 1:b_kDim
        zp_off = (z_b - 1) * wn_stride_p

        # k=0 block inner region
        p1 = zp_off + siL
        p2 = p1 + tileShare - 1
        if p1 >= 1 && p2 <= n
            map_arr[p1:p2, :] .= 1.0
        end

        for k in 1:kDim
            p = (k - 1) * 2  # RLZ convention
            # Real part inner region
            p1 = zp_off + (p+1)*b_iDim_p + siL
            p2 = p1 + tileShare - 1
            if p1 >= 1 && p2 <= n
                map_arr[p1:p2, :] .= 1.0
            end
            # Imaginary part inner region
            p1 = zp_off + (p+2)*b_iDim_p + siL
            p2 = p1 + tileShare - 1
            if p1 >= 1 && p2 <= n
                map_arr[p1:p2, :] .= 1.0
            end
        end
    end
    return map_arr
end

# 3D Spherical (SLZ) — identical z-major / wavenumber layout to RLZ.
function calcPatchMap(patch::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}},
                       tile::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}})
    n           = size(patch.spectral, 1)
    nvars       = size(patch.spectral, 2)
    kDim        = tile.params.iDim + tile.params.patchOffsetL
    b_kDim      = tile.params.b_kDim
    siL         = tile.params.spectralIndexL
    b_iDim_p    = patch.params.b_iDim
    patch_kDim  = patch.params.iDim + patch.params.patchOffsetL
    wn_stride_p = b_iDim_p * (1 + 2 * patch_kDim)
    tileShare   = tile.params.b_iDim - 4

    map_arr = spzeros(Float64, n, nvars)

    for z_b in 1:b_kDim
        zp_off = (z_b - 1) * wn_stride_p

        p1 = zp_off + siL
        p2 = p1 + tileShare - 1
        if p1 >= 1 && p2 <= n
            map_arr[p1:p2, :] .= 1.0
        end

        for k in 1:kDim
            p = (k - 1) * 2  # SLZ/RLZ convention
            p1 = zp_off + (p+1)*b_iDim_p + siL
            p2 = p1 + tileShare - 1
            if p1 >= 1 && p2 <= n
                map_arr[p1:p2, :] .= 1.0
            end
            p1 = zp_off + (p+2)*b_iDim_p + siL
            p2 = p1 + tileShare - 1
            if p1 >= 1 && p2 <= n
                map_arr[p1:p2, :] .= 1.0
            end
        end
    end
    return map_arr
end

# Generic fallback (1-D slice approach for any unspecialized SpringsteelGrid)
function calcPatchMap(patch::SpringsteelGrid, tile::SpringsteelGrid)
    n          = size(patch.spectral, 1)
    nvars      = size(patch.spectral, 2)
    siL        = tile.params.spectralIndexL
    siR_inner  = tile.params.spectralIndexR - 3
    map_arr    = spzeros(Float64, n, nvars)
    if siL <= siR_inner && siR_inner <= n
        map_arr[siL:siR_inner, :] .= 1.0
    end
    return map_arr
end

# ────────────────────────────────────────────────────────────────────────────
# calcHaloMap
# ────────────────────────────────────────────────────────────────────────────

"""
    calcHaloMap(patch, tile1, tile2) -> SparseMatrixCSC{Float64, Int64}

Return a sparse matrix marking the **3-row halo (overlap) region** at the right boundary
of `tile1` within the `patch` spectral array.

The halo rows `spectralIndexR-2 : spectralIndexR` of `tile1` overlap with the first 3
spectral rows contributed by the adjacent `tile2`.  These rows must be **summed** (not
exclusively written) during distributed transforms.  See Developer Notes §TRAP-2
for the off-by-one derivation (`-4` vs `-3`).

For cylindrical/spherical grids the same 3-row halo applies independently to every
wavenumber block.

# Arguments
- `patch`: Full-domain patch grid (provides spectral array dimensions)
- `tile1`: Left tile whose right-edge halo is identified
- `tile2`: Right tile (currently unused; included for API completeness and future validation)

# Returns
`SparseMatrixCSC{Float64, Int64}` of size `(spectral_rows, nvars)` with `1.0` at the
3 halo rows and `0.0` elsewhere.  For `nvars == 1`: `nnz == 3`.

# Concurrency
The halo rows identified here **must not be written simultaneously** by two workers.
Accumulate halo contributions serially or via explicit synchronisation.
See also [`sumSharedSpectral`](@ref).

See also: [`calcPatchMap`](@ref), [`getBorderSpectral`](@ref)
"""
function calcHaloMap(patch::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray},
                      tile1::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray},
                      tile2::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray})
    n     = size(patch.spectral, 1)
    nvars = size(patch.spectral, 2)
    hiL   = tile1.params.spectralIndexR - 2
    hiR   = tile1.params.spectralIndexR
    map_arr = spzeros(Float64, n, nvars)
    if hiL >= 1 && hiR <= n
        map_arr[hiL:hiR, :] .= 1.0
    end
    return map_arr
end

function calcHaloMap(patch::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray},
                      tile1::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray},
                      tile2::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray})
    n           = size(patch.spectral, 1)
    nvars       = size(patch.spectral, 2)
    kDim        = tile1.params.iDim + tile1.params.patchOffsetL
    siL         = tile1.params.spectralIndexL
    patchStride = patch.params.b_iDim
    tileShare   = tile1.params.b_iDim - 3  # first halo index within tile block

    map_arr = spzeros(Float64, n, nvars)

    # Wavenumber 0 halo (3 rows)
    p1 = siL + tileShare
    if p1 >= 1 && p1+2 <= n
        map_arr[p1:p1+2, :] .= 1.0
    end

    for k in 1:kDim
        i = k * 2
        # Real part halo
        p1 = ((i-1)*patchStride) + siL + tileShare
        if p1 >= 1 && p1+2 <= n
            map_arr[p1:p1+2, :] .= 1.0
        end
        # Imaginary part halo
        p1 = (i*patchStride) + siL + tileShare
        if p1 >= 1 && p1+2 <= n
            map_arr[p1:p1+2, :] .= 1.0
        end
    end
    return map_arr
end

# SphericalGeometry 2-D (SL) — identical layout to CylindricalGeometry 2-D (RL)
function calcHaloMap(patch::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray},
                      tile1::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray},
                      tile2::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray})
    n           = size(patch.spectral, 1)
    nvars       = size(patch.spectral, 2)
    kDim        = tile1.params.iDim + tile1.params.patchOffsetL
    siL         = tile1.params.spectralIndexL
    patchStride = patch.params.b_iDim
    tileShare   = tile1.params.b_iDim - 3   # first halo index within tile block

    map_arr = spzeros(Float64, n, nvars)

    # Wavenumber 0 halo (3 rows)
    p1 = siL + tileShare
    if p1 >= 1 && p1+2 <= n
        map_arr[p1:p1+2, :] .= 1.0
    end

    for k in 1:kDim
        i = k * 2
        # Real part halo
        p1 = ((i-1)*patchStride) + siL + tileShare
        if p1 >= 1 && p1+2 <= n
            map_arr[p1:p1+2, :] .= 1.0
        end
        # Imaginary part halo
        p1 = (i*patchStride) + siL + tileShare
        if p1 >= 1 && p1+2 <= n
            map_arr[p1:p1+2, :] .= 1.0
        end
    end
    return map_arr
end

# 3D Cylindrical (RLZ) — 3-row halo from every z-level × wavenumber block.
function calcHaloMap(patch::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}},
                      tile1::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}},
                      tile2::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}})
    n           = size(patch.spectral, 1)
    nvars       = size(patch.spectral, 2)
    kDim        = tile1.params.iDim + tile1.params.patchOffsetL
    b_kDim      = tile1.params.b_kDim
    siL         = tile1.params.spectralIndexL
    b_iDim_p    = patch.params.b_iDim
    patch_kDim  = patch.params.iDim + patch.params.patchOffsetL
    wn_stride_p = b_iDim_p * (1 + 2 * patch_kDim)
    tileShare   = tile1.params.b_iDim - 3  # offset to first halo row within block

    map_arr = spzeros(Float64, n, nvars)

    for z_b in 1:b_kDim
        zp_off = (z_b - 1) * wn_stride_p

        # k=0 block halo (3 rows)
        p1 = zp_off + siL + tileShare
        if p1 >= 1 && p1+2 <= n
            map_arr[p1:p1+2, :] .= 1.0
        end

        for k in 1:kDim
            p = (k - 1) * 2  # RLZ convention
            # Real part halo
            p1 = zp_off + (p+1)*b_iDim_p + siL + tileShare
            if p1 >= 1 && p1+2 <= n
                map_arr[p1:p1+2, :] .= 1.0
            end
            # Imaginary part halo
            p1 = zp_off + (p+2)*b_iDim_p + siL + tileShare
            if p1 >= 1 && p1+2 <= n
                map_arr[p1:p1+2, :] .= 1.0
            end
        end
    end
    return map_arr
end

# 3D Spherical (SLZ) — identical z-major / wavenumber layout to RLZ.
function calcHaloMap(patch::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}},
                      tile1::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}},
                      tile2::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}})
    n           = size(patch.spectral, 1)
    nvars       = size(patch.spectral, 2)
    kDim        = tile1.params.iDim + tile1.params.patchOffsetL
    b_kDim      = tile1.params.b_kDim
    siL         = tile1.params.spectralIndexL
    b_iDim_p    = patch.params.b_iDim
    patch_kDim  = patch.params.iDim + patch.params.patchOffsetL
    wn_stride_p = b_iDim_p * (1 + 2 * patch_kDim)
    tileShare   = tile1.params.b_iDim - 3

    map_arr = spzeros(Float64, n, nvars)

    for z_b in 1:b_kDim
        zp_off = (z_b - 1) * wn_stride_p

        p1 = zp_off + siL + tileShare
        if p1 >= 1 && p1+2 <= n
            map_arr[p1:p1+2, :] .= 1.0
        end

        for k in 1:kDim
            p = (k - 1) * 2  # SLZ/RLZ convention
            p1 = zp_off + (p+1)*b_iDim_p + siL + tileShare
            if p1 >= 1 && p1+2 <= n
                map_arr[p1:p1+2, :] .= 1.0
            end
            p1 = zp_off + (p+2)*b_iDim_p + siL + tileShare
            if p1 >= 1 && p1+2 <= n
                map_arr[p1:p1+2, :] .= 1.0
            end
        end
    end
    return map_arr
end

# Generic fallback (1-D halo approach)
function calcHaloMap(patch::SpringsteelGrid, tile1::SpringsteelGrid, tile2::SpringsteelGrid)
    n     = size(patch.spectral, 1)
    nvars = size(patch.spectral, 2)
    hiL   = tile1.params.spectralIndexR - 2
    hiR   = tile1.params.spectralIndexR
    map_arr = spzeros(Float64, n, nvars)
    if hiL >= 1 && hiR <= n
        map_arr[hiL:hiR, :] .= 1.0
    end
    return map_arr
end

# ────────────────────────────────────────────────────────────────────────────
# sumSpectralTile!
# ────────────────────────────────────────────────────────────────────────────

"""
    sumSpectralTile!(patch::SpringsteelGrid, tile::SpringsteelGrid) -> Array{Float64}

Accumulate `tile.spectral` into the corresponding rows of `patch.spectral`.

This is the **accumulation** variant: it **adds** (not overwrites) the tile B-vector
contributions.  Because the last 3 rows of each tile's spectral array overlap with the
next tile's first rows, multiple calls (one per tile) must be made before the full patch
spectral array is consistent.

# API variants

| Geometry | Accumulation pattern |
|:-------- |:--------------------- |
| 1-D Cartesian | `patch.spectral[siL:siR, :] .+= tile.spectral[:, :]` |
| 2-D Cylindrical | Wavenumber-interleaved blocks (see spectral layout in `transforms_cylindrical.jl`) |
| Generic | Same as 1-D Cartesian (safe for all other Cartesian types) |

# Concurrency note
Do NOT call this function concurrently from multiple threads/processes writing to
overlapping spectral rows. See RACE-1 in Developer Notes.

See also: [`setSpectralTile!`](@ref), [`sumSharedSpectral`](@ref)
"""
function sumSpectralTile!(patch::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray},
                           tile::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray})
    siL = tile.params.spectralIndexL
    siR = tile.params.spectralIndexR
    patch.spectral[siL:siR, :] .+= tile.spectral[:, :]
    return patch.spectral
end

function sumSpectralTile!(patch::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray},
                           tile::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray})
    # Max Fourier wavenumber covered by this tile (includes patchOffset rings beyond tile start)
    kDim = tile.params.iDim + tile.params.patchOffsetL
    siL  = tile.params.spectralIndexL
    siR  = tile.params.spectralIndexR

    # Wavenumber 0 block
    patch.spectral[siL:siR, :] .+= tile.spectral[1:tile.params.b_iDim, :]

    for k in 1:kDim
        p = k * 2
        t = k * 2
        # Real part
        pp1 = ((p-1)*patch.params.b_iDim) + siL
        tp1 = ((t-1)*tile.params.b_iDim) + 1
        patch.spectral[pp1:pp1+tile.params.b_iDim-1, :] .+= tile.spectral[tp1:tp1+tile.params.b_iDim-1, :]
        # Imaginary part
        pp1 = (p*patch.params.b_iDim) + siL
        tp1 = (t*tile.params.b_iDim) + 1
        patch.spectral[pp1:pp1+tile.params.b_iDim-1, :] .+= tile.spectral[tp1:tp1+tile.params.b_iDim-1, :]
    end
    return patch.spectral
end

# SphericalGeometry 2-D (SL) — identical layout to CylindricalGeometry 2-D (RL)
function sumSpectralTile!(patch::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray},
                           tile::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray})
    kDim = tile.params.iDim + tile.params.patchOffsetL
    siL  = tile.params.spectralIndexL
    siR  = tile.params.spectralIndexR

    # Wavenumber 0 block
    patch.spectral[siL:siR, :] .+= tile.spectral[1:tile.params.b_iDim, :]

    for k in 1:kDim
        p = k * 2
        t = k * 2
        # Real part
        pp1 = ((p-1)*patch.params.b_iDim) + siL
        tp1 = ((t-1)*tile.params.b_iDim) + 1
        patch.spectral[pp1:pp1+tile.params.b_iDim-1, :] .+= tile.spectral[tp1:tp1+tile.params.b_iDim-1, :]
        # Imaginary part
        pp1 = (p*patch.params.b_iDim) + siL
        tp1 = (t*tile.params.b_iDim) + 1
        patch.spectral[pp1:pp1+tile.params.b_iDim-1, :] .+= tile.spectral[tp1:tp1+tile.params.b_iDim-1, :]
    end
    return patch.spectral
end

# 3D Cylindrical (RLZ) — accumulate all z-level × wavenumber blocks.
# Uses RLZ spectral layout: z-major with wavenumber-interleaved blocks per z-level.
# RLZ convention: p = (k-1)*2 for k≥1 within each z-level.
function sumSpectralTile!(patch::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}},
                           tile::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}})
    kDim        = tile.params.iDim + tile.params.patchOffsetL
    b_kDim      = tile.params.b_kDim
    siL         = tile.params.spectralIndexL
    b_iDim_p    = patch.params.b_iDim
    b_iDim_t    = tile.params.b_iDim
    patch_kDim  = patch.params.iDim + patch.params.patchOffsetL
    wn_stride_p = b_iDim_p * (1 + 2 * patch_kDim)
    wn_stride_t = b_iDim_t * (1 + 2 * kDim)

    for z_b in 1:b_kDim
        zp_off = (z_b - 1) * wn_stride_p
        zt_off = (z_b - 1) * wn_stride_t

        # k=0 block
        pp1 = zp_off + siL
        tp1 = zt_off + 1
        patch.spectral[pp1:pp1+b_iDim_t-1, :] .+= tile.spectral[tp1:tp1+b_iDim_t-1, :]

        for k in 1:kDim
            p  = (k - 1) * 2  # RLZ convention
            # Real part
            pp1 = zp_off + (p+1)*b_iDim_p + siL
            tp1 = zt_off + (p+1)*b_iDim_t + 1
            patch.spectral[pp1:pp1+b_iDim_t-1, :] .+= tile.spectral[tp1:tp1+b_iDim_t-1, :]
            # Imaginary part
            pp1 = zp_off + (p+2)*b_iDim_p + siL
            tp1 = zt_off + (p+2)*b_iDim_t + 1
            patch.spectral[pp1:pp1+b_iDim_t-1, :] .+= tile.spectral[tp1:tp1+b_iDim_t-1, :]
        end
    end
    return patch.spectral
end

# 3D Spherical (SLZ) — identical z-major / wavenumber layout to RLZ.
function sumSpectralTile!(patch::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}},
                           tile::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}})
    kDim        = tile.params.iDim + tile.params.patchOffsetL
    b_kDim      = tile.params.b_kDim
    siL         = tile.params.spectralIndexL
    b_iDim_p    = patch.params.b_iDim
    b_iDim_t    = tile.params.b_iDim
    patch_kDim  = patch.params.iDim + patch.params.patchOffsetL
    wn_stride_p = b_iDim_p * (1 + 2 * patch_kDim)
    wn_stride_t = b_iDim_t * (1 + 2 * kDim)

    for z_b in 1:b_kDim
        zp_off = (z_b - 1) * wn_stride_p
        zt_off = (z_b - 1) * wn_stride_t

        pp1 = zp_off + siL
        tp1 = zt_off + 1
        patch.spectral[pp1:pp1+b_iDim_t-1, :] .+= tile.spectral[tp1:tp1+b_iDim_t-1, :]

        for k in 1:kDim
            p  = (k - 1) * 2  # SLZ/RLZ convention
            pp1 = zp_off + (p+1)*b_iDim_p + siL
            tp1 = zt_off + (p+1)*b_iDim_t + 1
            patch.spectral[pp1:pp1+b_iDim_t-1, :] .+= tile.spectral[tp1:tp1+b_iDim_t-1, :]
            pp1 = zp_off + (p+2)*b_iDim_p + siL
            tp1 = zt_off + (p+2)*b_iDim_t + 1
            patch.spectral[pp1:pp1+b_iDim_t-1, :] .+= tile.spectral[tp1:tp1+b_iDim_t-1, :]
        end
    end
    return patch.spectral
end

# Generic fallback (all other Cartesian grid types, etc.)
function sumSpectralTile!(patch::SpringsteelGrid, tile::SpringsteelGrid)
    siL = tile.params.spectralIndexL
    siR = tile.params.spectralIndexR
    patch.spectral[siL:siR, :] .+= tile.spectral[:, :]
    return patch.spectral
end

# ────────────────────────────────────────────────────────────────────────────
# setSpectralTile!
# ────────────────────────────────────────────────────────────────────────────

"""
    setSpectralTile!(patch::SpringsteelGrid, tile::SpringsteelGrid) -> Array{Float64}

Zero the full patch spectral array and write `tile.spectral` into the appropriate rows.

This is the **zero-then-write** variant, suitable for single-tile workflows or testing.
For multi-tile workflows use [`sumSpectralTile!`](@ref) after zeroing once.

# Concurrency note
Zeroes `patch.spectral` entirely before writing.  Do NOT call from multiple threads
simultaneously.

See also: [`sumSpectralTile!`](@ref)
"""
function setSpectralTile!(patch::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray},
                           tile::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray})
    patch.spectral[:] .= 0.0
    siL = tile.params.spectralIndexL
    siR = tile.params.spectralIndexR
    patch.spectral[siL:siR, :] .= tile.spectral[:, :]
    return patch.spectral
end

function setSpectralTile!(patch::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray},
                           tile::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray})
    patch.spectral[:] .= 0.0
    kDim = tile.params.iDim + tile.params.patchOffsetL
    siL  = tile.params.spectralIndexL
    siR  = tile.params.spectralIndexR

    # Wavenumber 0 block
    patch.spectral[siL:siR, :] .= tile.spectral[1:tile.params.b_iDim, :]

    for k in 1:kDim
        p = k * 2
        t = k * 2
        # Real part
        pp1 = ((p-1)*patch.params.b_iDim) + siL
        tp1 = ((t-1)*tile.params.b_iDim) + 1
        patch.spectral[pp1:pp1+tile.params.b_iDim-1, :] .= tile.spectral[tp1:tp1+tile.params.b_iDim-1, :]
        # Imaginary part
        pp1 = (p*patch.params.b_iDim) + siL
        tp1 = (t*tile.params.b_iDim) + 1
        patch.spectral[pp1:pp1+tile.params.b_iDim-1, :] .= tile.spectral[tp1:tp1+tile.params.b_iDim-1, :]
    end
    return patch.spectral
end

# SphericalGeometry 2-D (SL) — identical layout to CylindricalGeometry 2-D (RL)
function setSpectralTile!(patch::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray},
                           tile::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, NoBasisArray})
    patch.spectral[:] .= 0.0
    kDim = tile.params.iDim + tile.params.patchOffsetL
    siL  = tile.params.spectralIndexL
    siR  = tile.params.spectralIndexR

    # Wavenumber 0 block
    patch.spectral[siL:siR, :] .= tile.spectral[1:tile.params.b_iDim, :]

    for k in 1:kDim
        p = k * 2
        t = k * 2
        # Real part
        pp1 = ((p-1)*patch.params.b_iDim) + siL
        tp1 = ((t-1)*tile.params.b_iDim) + 1
        patch.spectral[pp1:pp1+tile.params.b_iDim-1, :] .= tile.spectral[tp1:tp1+tile.params.b_iDim-1, :]
        # Imaginary part
        pp1 = (p*patch.params.b_iDim) + siL
        tp1 = (t*tile.params.b_iDim) + 1
        patch.spectral[pp1:pp1+tile.params.b_iDim-1, :] .= tile.spectral[tp1:tp1+tile.params.b_iDim-1, :]
    end
    return patch.spectral
end

# 3D Cylindrical (RLZ) — zero patch then write all z-level × wavenumber blocks.
function setSpectralTile!(patch::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}},
                           tile::SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}})
    patch.spectral[:] .= 0.0
    kDim        = tile.params.iDim + tile.params.patchOffsetL
    b_kDim      = tile.params.b_kDim
    siL         = tile.params.spectralIndexL
    b_iDim_p    = patch.params.b_iDim
    b_iDim_t    = tile.params.b_iDim
    patch_kDim  = patch.params.iDim + patch.params.patchOffsetL
    wn_stride_p = b_iDim_p * (1 + 2 * patch_kDim)
    wn_stride_t = b_iDim_t * (1 + 2 * kDim)

    for z_b in 1:b_kDim
        zp_off = (z_b - 1) * wn_stride_p
        zt_off = (z_b - 1) * wn_stride_t

        # k=0 block
        pp1 = zp_off + siL
        tp1 = zt_off + 1
        patch.spectral[pp1:pp1+b_iDim_t-1, :] .= tile.spectral[tp1:tp1+b_iDim_t-1, :]

        for k in 1:kDim
            p  = (k - 1) * 2  # RLZ convention
            # Real part
            pp1 = zp_off + (p+1)*b_iDim_p + siL
            tp1 = zt_off + (p+1)*b_iDim_t + 1
            patch.spectral[pp1:pp1+b_iDim_t-1, :] .= tile.spectral[tp1:tp1+b_iDim_t-1, :]
            # Imaginary part
            pp1 = zp_off + (p+2)*b_iDim_p + siL
            tp1 = zt_off + (p+2)*b_iDim_t + 1
            patch.spectral[pp1:pp1+b_iDim_t-1, :] .= tile.spectral[tp1:tp1+b_iDim_t-1, :]
        end
    end
    return patch.spectral
end

# 3D Spherical (SLZ) — identical z-major / wavenumber layout to RLZ.
function setSpectralTile!(patch::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}},
                           tile::SpringsteelGrid{SphericalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:Union{ChebyshevBasisArray, SplineBasisArray}})
    patch.spectral[:] .= 0.0
    kDim        = tile.params.iDim + tile.params.patchOffsetL
    b_kDim      = tile.params.b_kDim
    siL         = tile.params.spectralIndexL
    b_iDim_p    = patch.params.b_iDim
    b_iDim_t    = tile.params.b_iDim
    patch_kDim  = patch.params.iDim + patch.params.patchOffsetL
    wn_stride_p = b_iDim_p * (1 + 2 * patch_kDim)
    wn_stride_t = b_iDim_t * (1 + 2 * kDim)

    for z_b in 1:b_kDim
        zp_off = (z_b - 1) * wn_stride_p
        zt_off = (z_b - 1) * wn_stride_t

        pp1 = zp_off + siL
        tp1 = zt_off + 1
        patch.spectral[pp1:pp1+b_iDim_t-1, :] .= tile.spectral[tp1:tp1+b_iDim_t-1, :]

        for k in 1:kDim
            p  = (k - 1) * 2  # SLZ/RLZ convention
            pp1 = zp_off + (p+1)*b_iDim_p + siL
            tp1 = zt_off + (p+1)*b_iDim_t + 1
            patch.spectral[pp1:pp1+b_iDim_t-1, :] .= tile.spectral[tp1:tp1+b_iDim_t-1, :]
            pp1 = zp_off + (p+2)*b_iDim_p + siL
            tp1 = zt_off + (p+2)*b_iDim_t + 1
            patch.spectral[pp1:pp1+b_iDim_t-1, :] .= tile.spectral[tp1:tp1+b_iDim_t-1, :]
        end
    end
    return patch.spectral
end

# Generic fallback (other grid types)
function setSpectralTile!(patch::SpringsteelGrid, tile::SpringsteelGrid)
    patch.spectral[:] .= 0.0
    siL = tile.params.spectralIndexL
    siR = tile.params.spectralIndexR
    patch.spectral[siL:siR, :] .= tile.spectral[:, :]
    return patch.spectral
end

# ────────────────────────────────────────────────────────────────────────────
# sumSharedSpectral
# ────────────────────────────────────────────────────────────────────────────

"""
    sumSharedSpectral(sharedSpectral, tile, patchMap, haloMap) -> Nothing

Write a tile's interior B-vectors into `sharedSpectral` (exclusive region) and accumulate
halo contributions (overlap region).

Uses the pre-computed `patchMap` to identify which rows are exclusive to this tile, and
`haloMap` to identify the 3 rows that overlap with the adjacent tile.

# Arguments
- `sharedSpectral::SharedArray{Float64}`: Shared memory array for the full-patch B-vector
- `tile::SpringsteelGrid`: Source tile providing B-coefficients and spectral index offsets
- `patchMap`: `SparseMatrixCSC` from [`calcPatchMap`](@ref) — exclusive interior region
- `haloMap`: `SparseMatrixCSC` from [`calcHaloMap`](@ref) — halo overlap region

# Concurrency warning (RACE-1)
The halo accumulation (`sharedSpectral[halo_rows, :] .+= ...`) is **non-atomic**.
If two adjacent tiles share halo rows, concurrent writes will produce incorrect results.
Callers **must serialise** halo-zone writes across workers.

See also: [`splineTransform!`](@ref), [`getBorderSpectral`](@ref)
"""
function sumSharedSpectral(sharedSpectral::SharedArray{real},
                             tile::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray},
                             patchMap::SparseArrays.SparseMatrixCSC{Float64, Int64},
                             haloMap::SparseArrays.SparseMatrixCSC{Float64, Int64})
    # Interior (exclusive) write — safe to parallelise across tiles
    siL = tile.params.spectralIndexL
    siR = tile.params.spectralIndexR - 3
    tiR = tile.params.b_iDim - 3
    sharedSpectral[siL:siR, :] .= tile.spectral[1:tiR, :]

    # Halo accumulation (non-atomic — serialise across adjacent tiles)
    biL = tile.params.spectralIndexL
    biR = biL + 2
    sharedSpectral[biL:biR, :] .+= Matrix(haloMap[biL:biR, :])
    return nothing
end

# Generic fallback
function sumSharedSpectral(sharedSpectral::SharedArray,
                             tile::SpringsteelGrid,
                             patchMap::SparseArrays.SparseMatrixCSC,
                             haloMap::SparseArrays.SparseMatrixCSC)
    siL = tile.params.spectralIndexL
    siR = tile.params.spectralIndexR - 3
    if siR >= siL
        sharedSpectral[siL:siR, :] .= tile.spectral[1:tile.params.b_iDim-3, :]
    end
    return nothing
end

# ────────────────────────────────────────────────────────────────────────────
# splineTransform!  (B → A)
# ────────────────────────────────────────────────────────────────────────────

"""
    splineTransform!(sharedSpectral, tile) -> Nothing

Apply the SA (B-vector → A-coefficient) transform for all splines in `tile` using data
from the shared spectral array.

After this call, `tile.spectral[:, v]` contains the A-coefficients for variable `v`
(ready for [`tileTransform!`](@ref) to evaluate physical values).

# Concurrency warning (RACE-3)
Reads from `sharedSpectral` (SharedArray).  The caller **must** ensure that
`sharedSpectral` is fully populated (all tiles have finished their
[`sumSharedSpectral`](@ref) calls) before invoking this function in parallel.

See also: [`tileTransform!`](@ref), [`sumSharedSpectral`](@ref)
"""
function splineTransform!(sharedSpectral::SharedArray{real},
                            tile::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray})
    for v in 1:length(tile.params.vars)
        tile.spectral[:, v] .= SAtransform(tile.ibasis.data[1, v],
                                            view(sharedSpectral, :, v))
    end
    return nothing
end

# ────────────────────────────────────────────────────────────────────────────
# tileTransform!  (A-coefficients → physical)
# ────────────────────────────────────────────────────────────────────────────

"""
    tileTransform!(sharedSpectral, tile, physical, spectral) -> Array{Float64}

Evaluate the field and its derivatives on `tile`'s gridpoints using pre-computed
A-coefficients stored in `spectral`.

Populates:
- `physical[:, v, 1]` — field values
- `physical[:, v, 2]` — first i-derivatives
- `physical[:, v, 3]` — second i-derivatives

# Thread safety (RACE-2)
Safe to parallelise over variables `v` because `ibasis.data[1, v]` and
`physical[:, v, :]` are fully independent per `v`.  Do **not** share basis objects
across variables without reviewing this invariant. See RACE-2 in Developer Notes.

# Arguments
- `sharedSpectral::SharedArray{Float64}`: Shared memory (not used directly; included for API uniformity)
- `tile::SpringsteelGrid`: Target tile whose `physical` array is written
- `physical::Array{Float64}`: Destination physical array (shape `(iDim, nvars, 3)`)
- `spectral::Array{Float64}`: Source A-coefficient array (pre-computed by [`splineTransform!`](@ref))

See also: [`splineTransform!`](@ref), [`gridTransform!`](@ref)
"""
function tileTransform!(sharedSpectral::SharedArray{real},
                          tile::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, NoBasisArray, NoBasisArray},
                          physical::Array{real},
                          spectral::Array{real})
    pts = getGridpoints(tile)
    Threads.@threads for v in 1:length(tile.params.vars)
        tile.ibasis.data[1, v].a .= view(spectral, :, v)
        SItransform(tile.ibasis.data[1, v],   pts, view(physical, :, v, 1))
        SIxtransform(tile.ibasis.data[1, v],  pts, view(physical, :, v, 2))
        SIxxtransform(tile.ibasis.data[1, v], pts, view(physical, :, v, 3))
    end
    return physical
end

# ────────────────────────────────────────────────────────────────────────────
# splineTransform!  (B → A) — 2D Cylindrical (RL)
# ────────────────────────────────────────────────────────────────────────────

"""
    splineTransform!(sharedSpectral, tile::_RLGrid) -> Nothing

Apply the SA (B-vector → A-coefficient) transform for all spline blocks in `tile`
using B-coefficients in `sharedSpectral`.

After this call, `tile.spectral` contains A-coefficients for every wavenumber block
(k=0, and k=1..kDim real/imaginary pairs), ready for [`tileTransform!`](@ref).

The spectral layout (RL convention, `p = k*2`):
- k=0 block: rows `1:b_iDim`
- k real: rows `(p-1)*b_iDim+1 : p*b_iDim`
- k imag: rows `p*b_iDim+1 : (p+1)*b_iDim`

**Usage note**: designed for single-tile or same-sized patch/tile scenarios.
For multi-tile workflows with different tile and patch sizes, use the legacy
5-argument form with explicit patch splines.

# Concurrency warning (RACE-3)
Reads from `sharedSpectral` (SharedArray).  The caller must ensure that
`sharedSpectral` is fully populated before invoking this function.

See also: [`tileTransform!`](@ref), [`sumSharedSpectral`](@ref)
"""
function splineTransform!(sharedSpectral::SharedArray{real}, tile::_RLGrid)
    b_iDim = tile.params.b_iDim
    kDim   = tile.params.iDim + tile.params.patchOffsetL
    nvars  = length(tile.params.vars)

    # Reload the coupled per-wavenumber border coefficients before every solve
    # on the reused splines (see the 3-arg method and gridTransform).
    borders = _slot_borders(tile)

    for v in 1:nvars
        M = _slot_border(borders, v)
        # k = 0 block
        k1 = 1
        k2 = b_iDim
        _load_slot_ahat!(tile.ibasis.data[1, v], M, 0)
        tile.spectral[k1:k2, v] .= SAtransform(tile.ibasis.data[1, v],
                                                 view(sharedSpectral, k1:k2, v))

        # k >= 1: real and imaginary blocks (RL convention: p = k*2)
        for k in 1:kDim
            p  = k * 2
            p1 = ((p - 1) * b_iDim) + 1
            p2 = p * b_iDim
            _load_slot_ahat!(_wn_spline(tile.ibasis, 2, v, k), M, p)
            tile.spectral[p1:p2, v] .= SAtransform(_wn_spline(tile.ibasis, 2, v, k),
                                                     view(sharedSpectral, p1:p2, v))
            p1 = p * b_iDim + 1
            p2 = (p + 1) * b_iDim
            _load_slot_ahat!(_wn_spline(tile.ibasis, 3, v, k), M, p + 1)
            tile.spectral[p1:p2, v] .= SAtransform(_wn_spline(tile.ibasis, 3, v, k),
                                                     view(sharedSpectral, p1:p2, v))
        end
    end
    return nothing
end

# ────────────────────────────────────────────────────────────────────────────
# tileTransform!  (A-coefficients → physical) — 2D Cylindrical (RL)
# ────────────────────────────────────────────────────────────────────────────

"""
    tileTransform!(sharedSpectral, tile::_RLGrid, physical, spectral) -> Array{Float64}

Evaluate the RL field and its radial/azimuthal derivatives on `tile`'s gridpoints
using pre-computed A-coefficients in `spectral`.

`spectral` must have been populated by [`splineTransform!`](@ref) (A-coefficient form).
The SA solve step is **skipped** — spline `.a` fields are set directly from `spectral`.

Populates all 5 physical derivative slots:
- `physical[:, v, 1]` — field values
- `physical[:, v, 2]` — ∂f/∂r  (first radial derivative)
- `physical[:, v, 3]` — ∂²f/∂r²  (second radial derivative)
- `physical[:, v, 4]` — ∂f/∂λ  (first azimuthal derivative)
- `physical[:, v, 5]` — ∂²f/∂λ²  (second azimuthal derivative)

See also: [`splineTransform!`](@ref), [`gridTransform!`](@ref)
"""
function tileTransform!(sharedSpectral::SharedArray{real},
                          tile::_RLGrid,
                          physical::Array{real},
                          spectral::Array{real})
    kDim   = tile.params.iDim + tile.params.patchOffsetL
    b_iDim = tile.params.b_iDim
    iDim   = tile.params.iDim

    # Buffers for radial-derivative evaluations
    spline_r  = zeros(Float64, iDim, kDim * 2 + 1)
    spline_rr = zeros(Float64, iDim, kDim * 2 + 1)

    for v in values(tile.params.vars)

        # ── Wavenumber 0 ─────────────────────────────────────────────────────
        k1 = 1;  k2 = b_iDim
        tile.ibasis.data[1, v].a .= spectral[k1:k2, v]  # A-coefficients already computed
        SItransform!(tile.ibasis.data[1, v])
        spline_r[:, 1]  .= SIxtransform(tile.ibasis.data[1, v])
        spline_rr[:, 1] .= SIxxtransform(tile.ibasis.data[1, v])
        for r in 1:iDim
            tile.jbasis.data[r, v].b[1] = tile.ibasis.data[1, v].uMish[r]
        end

        # ── Higher wavenumbers ────────────────────────────────────────────────
        for k in 1:kDim
            p  = k * 2   # RL convention: p = k*2

            p1 = ((p - 1) * b_iDim) + 1
            p2 = p * b_iDim
            tile.ibasis.data[2, v].a .= spectral[p1:p2, v]
            SItransform!(tile.ibasis.data[2, v])
            spline_r[:, p]  .= SIxtransform(tile.ibasis.data[2, v])
            spline_rr[:, p] .= SIxxtransform(tile.ibasis.data[2, v])

            p1 = p * b_iDim + 1
            p2 = (p + 1) * b_iDim
            tile.ibasis.data[3, v].a .= spectral[p1:p2, v]
            SItransform!(tile.ibasis.data[3, v])
            spline_r[:, p + 1]  .= SIxtransform(tile.ibasis.data[3, v])
            spline_rr[:, p + 1] .= SIxxtransform(tile.ibasis.data[3, v])

            for r in 1:iDim
                if k <= tile.jbasis.data[r, v].params.kmax
                    rk = k + 1
                    ik = tile.jbasis.data[r, v].params.bDim - k + 1
                    tile.jbasis.data[r, v].b[rk] = tile.ibasis.data[2, v].uMish[r]
                    tile.jbasis.data[r, v].b[ik] = tile.ibasis.data[3, v].uMish[r]
                end
            end
        end

        # ── Field values and azimuthal derivatives ────────────────────────────
        l1 = 0;  l2 = 0
        for r in 1:iDim
            FAtransform!(tile.jbasis.data[r, v])
            FItransform!(tile.jbasis.data[r, v])
            l1 = l2 + 1
            l2 = l1 + tile.jbasis.data[r, 1].params.yDim - 1
            physical[l1:l2, v, 1] .= tile.jbasis.data[r, v].uMish
            physical[l1:l2, v, 4] .= FIxtransform(tile.jbasis.data[r, v])
            physical[l1:l2, v, 5] .= FIxxtransform(tile.jbasis.data[r, v])
        end

        # ── First radial derivative ∂f/∂r ─────────────────────────────────────
        for r in 1:iDim
            tile.jbasis.data[r, v].b[1] = spline_r[r, 1]
        end
        for k in 1:kDim
            p = k * 2
            for r in 1:iDim
                if k <= tile.jbasis.data[r, v].params.kmax
                    rk = k + 1
                    ik = tile.jbasis.data[r, v].params.bDim - k + 1
                    tile.jbasis.data[r, v].b[rk] = spline_r[r, p]
                    tile.jbasis.data[r, v].b[ik] = spline_r[r, p + 1]
                end
            end
        end
        l1 = 0;  l2 = 0
        for r in 1:iDim
            FAtransform!(tile.jbasis.data[r, v])
            FItransform!(tile.jbasis.data[r, v])
            l1 = l2 + 1
            l2 = l1 + tile.jbasis.data[r, 1].params.yDim - 1
            physical[l1:l2, v, 2] .= tile.jbasis.data[r, v].uMish
        end

        # ── Second radial derivative ∂²f/∂r² ─────────────────────────────────
        for r in 1:iDim
            tile.jbasis.data[r, v].b[1] = spline_rr[r, 1]
        end
        for k in 1:kDim
            p = k * 2
            for r in 1:iDim
                if k <= tile.jbasis.data[r, v].params.kmax
                    rk = k + 1
                    ik = tile.jbasis.data[r, v].params.bDim - k + 1
                    tile.jbasis.data[r, v].b[rk] = spline_rr[r, p]
                    tile.jbasis.data[r, v].b[ik] = spline_rr[r, p + 1]
                end
            end
        end
        l1 = 0;  l2 = 0
        for r in 1:iDim
            FAtransform!(tile.jbasis.data[r, v])
            FItransform!(tile.jbasis.data[r, v])
            l1 = l2 + 1
            l2 = l1 + tile.jbasis.data[r, 1].params.yDim - 1
            physical[l1:l2, v, 3] .= tile.jbasis.data[r, v].uMish
        end

    end  # for v

    return physical
end

# ────────────────────────────────────────────────────────────────────────────
# splineTransform!  (B → A) — 2D Spherical (SL)
# ────────────────────────────────────────────────────────────────────────────

"""
    splineTransform!(sharedSpectral, tile::_SLGrid) -> Nothing

Apply the SA (B-vector → A-coefficient) transform for all spline blocks in the 2-D
spherical (SL) `tile` using B-coefficients in `sharedSpectral`.

Structurally identical to the RL variant; uses `p = k*2` offset convention.
After this call, `tile.spectral` contains A-coefficients ready for [`tileTransform!`](@ref).

See also: [`tileTransform!`](@ref), [`sumSharedSpectral`](@ref)
"""
function splineTransform!(sharedSpectral::SharedArray{real}, tile::_SLGrid)
    b_iDim = tile.params.b_iDim
    kDim   = tile.params.iDim + tile.params.patchOffsetL
    nvars  = length(tile.params.vars)

    # Each wavenumber's coupled border, as in the RL method above.
    borders = _slot_borders(tile)

    for v in 1:nvars
        M = _slot_border(borders, v)
        # k = 0 block
        k1 = 1;  k2 = b_iDim
        _load_slot_ahat!(tile.ibasis.data[1, v], M, 0)
        tile.spectral[k1:k2, v] .= SAtransform(tile.ibasis.data[1, v],
                                                 view(sharedSpectral, k1:k2, v))

        # k >= 1: real and imaginary blocks (SL/RL convention: p = k*2)
        for k in 1:kDim
            p  = k * 2
            p1 = ((p - 1) * b_iDim) + 1
            p2 = p * b_iDim
            _load_slot_ahat!(tile.ibasis.data[2, v], M, p)
            tile.spectral[p1:p2, v] .= SAtransform(tile.ibasis.data[2, v],
                                                     view(sharedSpectral, p1:p2, v))
            p1 = p * b_iDim + 1
            p2 = (p + 1) * b_iDim
            _load_slot_ahat!(tile.ibasis.data[3, v], M, p + 1)
            tile.spectral[p1:p2, v] .= SAtransform(tile.ibasis.data[3, v],
                                                     view(sharedSpectral, p1:p2, v))
        end
    end
    return nothing
end

# ────────────────────────────────────────────────────────────────────────────
# tileTransform!  (A-coefficients → physical) — 2D Spherical (SL)
# ────────────────────────────────────────────────────────────────────────────

"""
    tileTransform!(sharedSpectral, tile::_SLGrid, physical, spectral) -> Array{Float64}

Evaluate the SL field and its colatitudinal/azimuthal derivatives on `tile`'s
gridpoints using pre-computed A-coefficients in `spectral`.

Structurally identical to the RL variant with two differences:
- Ring size: `lpoints = tile.jbasis.data[r, v].params.yDim` (sin(θ)-based)
- Per-ring kmax: `tile.jbasis.data[r, v].params.kmax` (sin(θ)-based, per-ring cutoff)

Populates all 5 physical derivative slots (values, ∂/∂θ, ∂²/∂θ², ∂/∂λ, ∂²/∂λ²).

See also: [`splineTransform!`](@ref), [`gridTransform!`](@ref)
"""
function tileTransform!(sharedSpectral::SharedArray{real},
                          tile::_SLGrid,
                          physical::Array{real},
                          spectral::Array{real})
    kDim   = tile.params.iDim + tile.params.patchOffsetL
    b_iDim = tile.params.b_iDim
    iDim   = tile.params.iDim

    spline_r  = zeros(Float64, iDim, kDim * 2 + 1)
    spline_rr = zeros(Float64, iDim, kDim * 2 + 1)

    for v in values(tile.params.vars)

        # ── Wavenumber 0 ─────────────────────────────────────────────────────
        k1 = 1;  k2 = b_iDim
        tile.ibasis.data[1, v].a .= spectral[k1:k2, v]
        SItransform!(tile.ibasis.data[1, v])
        spline_r[:, 1]  .= SIxtransform(tile.ibasis.data[1, v])
        spline_rr[:, 1] .= SIxxtransform(tile.ibasis.data[1, v])
        for r in 1:iDim
            tile.jbasis.data[r, v].b[1] = tile.ibasis.data[1, v].uMish[r]
        end

        # ── Higher wavenumbers ────────────────────────────────────────────────
        for k in 1:kDim
            p  = k * 2   # SL/RL convention: p = k*2

            p1 = ((p - 1) * b_iDim) + 1
            p2 = p * b_iDim
            tile.ibasis.data[2, v].a .= spectral[p1:p2, v]
            SItransform!(tile.ibasis.data[2, v])
            spline_r[:, p]  .= SIxtransform(tile.ibasis.data[2, v])
            spline_rr[:, p] .= SIxxtransform(tile.ibasis.data[2, v])

            p1 = p * b_iDim + 1
            p2 = (p + 1) * b_iDim
            tile.ibasis.data[3, v].a .= spectral[p1:p2, v]
            SItransform!(tile.ibasis.data[3, v])
            spline_r[:, p + 1]  .= SIxtransform(tile.ibasis.data[3, v])
            spline_rr[:, p + 1] .= SIxxtransform(tile.ibasis.data[3, v])

            for r in 1:iDim
                # SL check: per-ring kmax (sin(θ)-based)
                if k <= tile.jbasis.data[r, v].params.kmax
                    rk = k + 1
                    ik = tile.jbasis.data[r, v].params.bDim - k + 1
                    tile.jbasis.data[r, v].b[rk] = tile.ibasis.data[2, v].uMish[r]
                    tile.jbasis.data[r, v].b[ik] = tile.ibasis.data[3, v].uMish[r]
                end
            end
        end

        # ── Field values and azimuthal derivatives ────────────────────────────
        l1 = 0;  l2 = 0
        for r in 1:iDim
            FAtransform!(tile.jbasis.data[r, v])
            FItransform!(tile.jbasis.data[r, v])
            lpoints = tile.jbasis.data[r, v].params.yDim   # SL ring size
            l1 = l2 + 1
            l2 = l1 + lpoints - 1
            physical[l1:l2, v, 1] .= tile.jbasis.data[r, v].uMish
            physical[l1:l2, v, 4] .= FIxtransform(tile.jbasis.data[r, v])
            physical[l1:l2, v, 5] .= FIxxtransform(tile.jbasis.data[r, v])
        end

        # ── First colatitudinal derivative ∂f/∂θ ─────────────────────────────
        for r in 1:iDim
            tile.jbasis.data[r, v].b[1] = spline_r[r, 1]
        end
        for k in 1:kDim
            p = k * 2
            for r in 1:iDim
                if k <= tile.jbasis.data[r, v].params.kmax
                    rk = k + 1
                    ik = tile.jbasis.data[r, v].params.bDim - k + 1
                    tile.jbasis.data[r, v].b[rk] = spline_r[r, p]
                    tile.jbasis.data[r, v].b[ik] = spline_r[r, p + 1]
                end
            end
        end
        l1 = 0;  l2 = 0
        for r in 1:iDim
            FAtransform!(tile.jbasis.data[r, v])
            FItransform!(tile.jbasis.data[r, v])
            lpoints = tile.jbasis.data[r, v].params.yDim
            l1 = l2 + 1
            l2 = l1 + lpoints - 1
            physical[l1:l2, v, 2] .= tile.jbasis.data[r, v].uMish
        end

        # ── Second colatitudinal derivative ∂²f/∂θ² ──────────────────────────
        for r in 1:iDim
            tile.jbasis.data[r, v].b[1] = spline_rr[r, 1]
        end
        for k in 1:kDim
            p = k * 2
            for r in 1:iDim
                if k <= tile.jbasis.data[r, v].params.kmax
                    rk = k + 1
                    ik = tile.jbasis.data[r, v].params.bDim - k + 1
                    tile.jbasis.data[r, v].b[rk] = spline_rr[r, p]
                    tile.jbasis.data[r, v].b[ik] = spline_rr[r, p + 1]
                end
            end
        end
        l1 = 0;  l2 = 0
        for r in 1:iDim
            FAtransform!(tile.jbasis.data[r, v])
            FItransform!(tile.jbasis.data[r, v])
            lpoints = tile.jbasis.data[r, v].params.yDim
            l1 = l2 + 1
            l2 = l1 + lpoints - 1
            physical[l1:l2, v, 3] .= tile.jbasis.data[r, v].uMish
        end

    end  # for v

    return physical
end

# ────────────────────────────────────────────────────────────────────────────
# splineTransform!  (B → A) — 3D Cylindrical (RLZ)
# ────────────────────────────────────────────────────────────────────────────

"""
    splineTransform!(sharedSpectral, tile::_RLZGrid) -> Nothing

Apply the SA (B-vector → A-coefficient) transform for all spline blocks in the 3-D
cylindrical (RLZ) `tile` using B-coefficients in `sharedSpectral`.

The spectral layout is z-major with `b_kDim` Chebyshev-coefficient levels.  Within
each z-level the layout is wavenumber-interleaved (RLZ convention: `p = (k-1)*2`):
```
z-level z_b, k=0:     rows r1:r2  where r1 = (z_b-1)*b_iDim*(1+kDim_wn*2)+1
z-level z_b, k real:  r2+1 + (k-1)*2*b_iDim ... + b_iDim
z-level z_b, k imag:  r2+1 + (k-1)*2*b_iDim + b_iDim ... + b_iDim
```

After this call, `tile.spectral` contains A-coefficients ready for [`tileTransform!`](@ref).

See also: [`tileTransform!`](@ref), [`sumSharedSpectral`](@ref)
"""
function splineTransform!(sharedSpectral::SharedArray{real}, tile::_RLZGrid)
    b_iDim  = tile.params.b_iDim
    b_kDim  = tile.params.b_kDim
    kDim_wn = tile.params.iDim + tile.params.patchOffsetL
    nvars   = length(tile.params.vars)

    # Each wavenumber's coupled border on every vertical level (slots as in gridTransform).
    borders = _slot_borders(tile)
    slots_per_z = 1 + 2 * kDim_wn

    for v in 1:nvars
        M = _slot_border(borders, v)
        for z_b in 1:b_kDim
            r1 = (z_b - 1) * b_iDim * (1 + kDim_wn * 2) + 1
            r2 = r1 + b_iDim - 1
            z_slot_base = (z_b - 1) * slots_per_z

            # k = 0 block
            _load_slot_ahat!(tile.ibasis.data[1, v], M, z_slot_base + 0)
            tile.spectral[r1:r2, v] .= SAtransform(tile.ibasis.data[1, v],
                                                     view(sharedSpectral, r1:r2, v))

            # k >= 1: real and imaginary (RLZ convention: p = (k-1)*2)
            for k in 1:kDim_wn
                p  = (k - 1) * 2
                p1 = r2 + 1 + (p * b_iDim)
                p2 = p1 + b_iDim - 1
                _load_slot_ahat!(_wn_spline(tile.ibasis, 2, v, k), M, z_slot_base + 1 + p)
                tile.spectral[p1:p2, v] .= SAtransform(_wn_spline(tile.ibasis, 2, v, k),
                                                         view(sharedSpectral, p1:p2, v))
                p1 = p2 + 1
                p2 = p1 + b_iDim - 1
                _load_slot_ahat!(_wn_spline(tile.ibasis, 3, v, k), M, z_slot_base + 2 + p)
                tile.spectral[p1:p2, v] .= SAtransform(_wn_spline(tile.ibasis, 3, v, k),
                                                         view(sharedSpectral, p1:p2, v))
            end
        end
    end
    return nothing
end

# ────────────────────────────────────────────────────────────────────────────
# tileTransform!  (A-coefficients → physical) — 3D Cylindrical (RLZ)
# ────────────────────────────────────────────────────────────────────────────

"""
    tileTransform!(sharedSpectral, tile::_RLZGrid, physical, spectral) -> Array{Float64}

Evaluate the RLZ field and all derivatives on `tile`'s gridpoints using pre-computed
A-coefficients in `spectral`.

The SA solve step is skipped — spline `.a` fields are set directly.  The function
mirrors `gridTransform(::_RLZGrid, ...)` but reads A-coefficients instead of B-coefficients.

Populates all 7 physical derivative slots:
- `physical[:, v, 1]` — field values
- `physical[:, v, 2]` — ∂f/∂r,  `[:, v, 3]` — ∂²f/∂r²
- `physical[:, v, 4]` — ∂f/∂λ,  `[:, v, 5]` — ∂²f/∂λ²
- `physical[:, v, 6]` — ∂f/∂z,  `[:, v, 7]` — ∂²f/∂z²

See also: [`splineTransform!`](@ref), [`gridTransform!`](@ref)
"""
function tileTransform!(sharedSpectral::SharedArray{real},
                          tile::_RLZGrid,
                          physical::Array{real},
                          spectral::Array{real})
    kDim_wn = tile.params.iDim + tile.params.patchOffsetL
    kDim    = tile.params.kDim
    b_kDim  = tile.params.b_kDim
    iDim    = tile.params.iDim
    b_iDim  = tile.params.b_iDim

    splineBuffer = zeros(Float64, iDim, 3)

    for v in values(tile.params.vars)
        for dr in 0:2

            # ── Spline + FAtransform stage ────────────────────────────────────
            for z_b in 1:b_kDim
                r1 = (z_b - 1) * b_iDim * (1 + kDim_wn * 2) + 1
                r2 = r1 + b_iDim - 1

                # k = 0: read A-coefficients directly
                tile.ibasis.data[1, v].a .= spectral[r1:r2, v]
                if dr == 0
                    splineBuffer[:, 1] .= SItransform!(tile.ibasis.data[1, v])
                elseif dr == 1
                    splineBuffer[:, 1] .= SIxtransform(tile.ibasis.data[1, v])
                else
                    splineBuffer[:, 1] .= SIxxtransform(tile.ibasis.data[1, v])
                end
                for r in 1:iDim
                    tile.jbasis.data[r, z_b].b[1] = splineBuffer[r, 1]
                end

                # k >= 1 (RLZ convention: p = (k-1)*2)
                for k in 1:kDim_wn
                    p  = (k - 1) * 2
                    p1 = r2 + 1 + (p * b_iDim)
                    p2 = p1 + b_iDim - 1

                    tile.ibasis.data[2, v].a .= spectral[p1:p2, v]
                    if dr == 0
                        splineBuffer[:, 2] .= SItransform!(tile.ibasis.data[2, v])
                    elseif dr == 1
                        splineBuffer[:, 2] .= SIxtransform(tile.ibasis.data[2, v])
                    else
                        splineBuffer[:, 2] .= SIxxtransform(tile.ibasis.data[2, v])
                    end

                    p1 = p2 + 1
                    p2 = p1 + b_iDim - 1
                    tile.ibasis.data[3, v].a .= spectral[p1:p2, v]
                    if dr == 0
                        splineBuffer[:, 3] .= SItransform!(tile.ibasis.data[3, v])
                    elseif dr == 1
                        splineBuffer[:, 3] .= SIxtransform(tile.ibasis.data[3, v])
                    else
                        splineBuffer[:, 3] .= SIxxtransform(tile.ibasis.data[3, v])
                    end

                    for r in 1:iDim
                        if k <= tile.jbasis.data[r, z_b].params.kmax
                            rk = k + 1
                            ik = tile.jbasis.data[r, z_b].params.bDim - k + 1
                            tile.jbasis.data[r, z_b].b[rk] = splineBuffer[r, 2]
                            tile.jbasis.data[r, z_b].b[ik] = splineBuffer[r, 3]
                        end
                    end
                end

                for r in 1:iDim
                    FAtransform!(tile.jbasis.data[r, z_b])
                end
            end  # for z_b

            # ── Fourier + Chebyshev inverse stage ─────────────────────────────
            zi = 1
            for r in 1:iDim
                lpoints = tile.jbasis.data[r, 1].params.yDim
                ringBuffer = zeros(Float64, lpoints, b_kDim)

                for dl in 0:2
                    if dr > 0 && dl > 0
                        continue
                    end

                    for z_b in 1:b_kDim
                        if dr == 0
                            if dl == 0
                                ringBuffer[:, z_b] .= FItransform!(tile.jbasis.data[r, z_b])
                            elseif dl == 1
                                ringBuffer[:, z_b] .= FIxtransform(tile.jbasis.data[r, z_b])
                            else
                                ringBuffer[:, z_b] .= FIxxtransform(tile.jbasis.data[r, z_b])
                            end
                        else
                            ringBuffer[:, z_b] .= FItransform!(tile.jbasis.data[r, z_b])
                        end
                    end

                    for l in 1:lpoints
                        for z_b in 1:b_kDim
                            tile.kbasis.data[v].b[z_b] = ringBuffer[l, z_b]
                        end
                        CAtransform!(tile.kbasis.data[v])
                        CItransform!(tile.kbasis.data[v])

                        z1 = zi + (l-1)*kDim
                        z2 = z1 + kDim - 1
                        if dr == 0 && dl == 0
                            physical[z1:z2, v, 1] .= tile.kbasis.data[v].uMish
                            physical[z1:z2, v, 6] .= CIxtransform(tile.kbasis.data[v])
                            physical[z1:z2, v, 7] .= CIxxtransform(tile.kbasis.data[v])
                        elseif dr == 0 && dl == 1
                            physical[z1:z2, v, 4] .= tile.kbasis.data[v].uMish
                        elseif dr == 0 && dl == 2
                            physical[z1:z2, v, 5] .= tile.kbasis.data[v].uMish
                        elseif dr == 1
                            physical[z1:z2, v, 2] .= tile.kbasis.data[v].uMish
                        elseif dr == 2
                            physical[z1:z2, v, 3] .= tile.kbasis.data[v].uMish
                        end
                    end
                end  # for dl

                zi += lpoints * kDim
            end  # for r
        end  # for dr
    end  # for v

    return physical
end

# ────────────────────────────────────────────────────────────────────────────
# splineTransform!  (B → A) — 3D Spherical (SLZ)
# ────────────────────────────────────────────────────────────────────────────

"""
    splineTransform!(sharedSpectral, tile::_SLZGrid) -> Nothing

Apply the SA (B-vector → A-coefficient) transform for all spline blocks in the 3-D
spherical (SLZ) `tile`.

Layout identical to RLZ: z-major, with `p = (k-1)*2` wavenumber offset convention.
After this call, `tile.spectral` contains A-coefficients ready for [`tileTransform!`](@ref).

See also: [`tileTransform!`](@ref), [`sumSharedSpectral`](@ref)
"""
function splineTransform!(sharedSpectral::SharedArray{real}, tile::_SLZGrid)
    b_iDim  = tile.params.b_iDim
    b_kDim  = tile.params.b_kDim
    kDim_wn = tile.params.iDim + tile.params.patchOffsetL
    nvars   = length(tile.params.vars)

    # Each wavenumber's coupled border on every vertical level (slots as in gridTransform).
    borders = _slot_borders(tile)
    slots_per_z = 1 + 2 * kDim_wn

    for v in 1:nvars
        M = _slot_border(borders, v)
        for z_b in 1:b_kDim
            r1 = (z_b - 1) * b_iDim * (1 + kDim_wn * 2) + 1
            r2 = r1 + b_iDim - 1
            z_slot_base = (z_b - 1) * slots_per_z

            # k = 0 block
            _load_slot_ahat!(tile.ibasis.data[1, v], M, z_slot_base + 0)
            tile.spectral[r1:r2, v] .= SAtransform(tile.ibasis.data[1, v],
                                                     view(sharedSpectral, r1:r2, v))

            # k >= 1: real and imaginary (SLZ/RLZ convention: p = (k-1)*2)
            for k in 1:kDim_wn
                p  = (k - 1) * 2
                p1 = r2 + 1 + (p * b_iDim)
                p2 = p1 + b_iDim - 1
                _load_slot_ahat!(tile.ibasis.data[2, v], M, z_slot_base + 1 + p)
                tile.spectral[p1:p2, v] .= SAtransform(tile.ibasis.data[2, v],
                                                         view(sharedSpectral, p1:p2, v))
                p1 = p2 + 1
                p2 = p1 + b_iDim - 1
                _load_slot_ahat!(tile.ibasis.data[3, v], M, z_slot_base + 2 + p)
                tile.spectral[p1:p2, v] .= SAtransform(tile.ibasis.data[3, v],
                                                         view(sharedSpectral, p1:p2, v))
            end
        end
    end
    return nothing
end

# ────────────────────────────────────────────────────────────────────────────
# tileTransform!  (A-coefficients → physical) — 3D Spherical (SLZ)
# ────────────────────────────────────────────────────────────────────────────

"""
    tileTransform!(sharedSpectral, tile::_SLZGrid, physical, spectral) -> Array{Float64}

Evaluate the SLZ field and all derivatives on `tile`'s gridpoints using pre-computed
A-coefficients in `spectral`.

Structurally identical to the RLZ variant with sin(θ)-based ring sizes:
- `lpoints = tile.jbasis.data[r, z_b].params.yDim`
- `k <= tile.jbasis.data[r, z_b].params.kmax` (per-ring kmax check)

Populates all 7 physical derivative slots.

See also: [`splineTransform!`](@ref), [`gridTransform!`](@ref)
"""
function tileTransform!(sharedSpectral::SharedArray{real},
                          tile::_SLZGrid,
                          physical::Array{real},
                          spectral::Array{real})
    kDim_wn = tile.params.iDim + tile.params.patchOffsetL
    kDim    = tile.params.kDim
    b_kDim  = tile.params.b_kDim
    iDim    = tile.params.iDim
    b_iDim  = tile.params.b_iDim

    splineBuffer = zeros(Float64, iDim, 3)

    for v in values(tile.params.vars)
        for dr in 0:2

            # ── Spline + FAtransform stage ────────────────────────────────────
            for z_b in 1:b_kDim
                r1 = (z_b - 1) * b_iDim * (1 + kDim_wn * 2) + 1
                r2 = r1 + b_iDim - 1

                tile.ibasis.data[1, v].a .= spectral[r1:r2, v]
                if dr == 0
                    splineBuffer[:, 1] .= SItransform!(tile.ibasis.data[1, v])
                elseif dr == 1
                    splineBuffer[:, 1] .= SIxtransform(tile.ibasis.data[1, v])
                else
                    splineBuffer[:, 1] .= SIxxtransform(tile.ibasis.data[1, v])
                end
                for r in 1:iDim
                    tile.jbasis.data[r, z_b].b[1] = splineBuffer[r, 1]
                end

                for k in 1:kDim_wn
                    p  = (k - 1) * 2
                    p1 = r2 + 1 + (p * b_iDim)
                    p2 = p1 + b_iDim - 1

                    tile.ibasis.data[2, v].a .= spectral[p1:p2, v]
                    if dr == 0
                        splineBuffer[:, 2] .= SItransform!(tile.ibasis.data[2, v])
                    elseif dr == 1
                        splineBuffer[:, 2] .= SIxtransform(tile.ibasis.data[2, v])
                    else
                        splineBuffer[:, 2] .= SIxxtransform(tile.ibasis.data[2, v])
                    end

                    p1 = p2 + 1
                    p2 = p1 + b_iDim - 1
                    tile.ibasis.data[3, v].a .= spectral[p1:p2, v]
                    if dr == 0
                        splineBuffer[:, 3] .= SItransform!(tile.ibasis.data[3, v])
                    elseif dr == 1
                        splineBuffer[:, 3] .= SIxtransform(tile.ibasis.data[3, v])
                    else
                        splineBuffer[:, 3] .= SIxxtransform(tile.ibasis.data[3, v])
                    end

                    for r in 1:iDim
                        # SLZ check: per-ring kmax (spherical)
                        if k <= tile.jbasis.data[r, z_b].params.kmax
                            rk = k + 1
                            ik = tile.jbasis.data[r, z_b].params.bDim - k + 1
                            tile.jbasis.data[r, z_b].b[rk] = splineBuffer[r, 2]
                            tile.jbasis.data[r, z_b].b[ik] = splineBuffer[r, 3]
                        end
                    end
                end

                for r in 1:iDim
                    FAtransform!(tile.jbasis.data[r, z_b])
                end
            end  # for z_b

            # ── Fourier + Chebyshev inverse stage ─────────────────────────────
            zi = 1
            for r in 1:iDim
                lpoints    = tile.jbasis.data[r, 1].params.yDim   # spherical ring size
                ringBuffer = zeros(Float64, lpoints, b_kDim)

                for dl in 0:2
                    if dr > 0 && dl > 0
                        continue
                    end

                    for z_b in 1:b_kDim
                        if dr == 0
                            if dl == 0
                                ringBuffer[:, z_b] .= FItransform!(tile.jbasis.data[r, z_b])
                            elseif dl == 1
                                ringBuffer[:, z_b] .= FIxtransform(tile.jbasis.data[r, z_b])
                            else
                                ringBuffer[:, z_b] .= FIxxtransform(tile.jbasis.data[r, z_b])
                            end
                        else
                            ringBuffer[:, z_b] .= FItransform!(tile.jbasis.data[r, z_b])
                        end
                    end

                    for l in 1:lpoints
                        for z_b in 1:b_kDim
                            tile.kbasis.data[v].b[z_b] = ringBuffer[l, z_b]
                        end
                        CAtransform!(tile.kbasis.data[v])
                        CItransform!(tile.kbasis.data[v])

                        z1 = zi + (l - 1)*kDim
                        z2 = z1 + kDim - 1
                        if dr == 0 && dl == 0
                            physical[z1:z2, v, 1] .= tile.kbasis.data[v].uMish
                            physical[z1:z2, v, 6] .= CIxtransform(tile.kbasis.data[v])
                            physical[z1:z2, v, 7] .= CIxxtransform(tile.kbasis.data[v])
                        elseif dr == 0 && dl == 1
                            physical[z1:z2, v, 4] .= tile.kbasis.data[v].uMish
                        elseif dr == 0 && dl == 2
                            physical[z1:z2, v, 5] .= tile.kbasis.data[v].uMish
                        elseif dr == 1
                            physical[z1:z2, v, 2] .= tile.kbasis.data[v].uMish
                        elseif dr == 2
                            physical[z1:z2, v, 3] .= tile.kbasis.data[v].uMish
                        end
                    end
                end  # for dl

                zi += lpoints * kDim
            end  # for r
        end  # for dr
    end  # for v

    return physical
end

# ────────────────────────────────────────────────────────────────────────────
# splineTransform! / tileTransform!  (B → A) — 3D Cylindrical (RLR)
# ────────────────────────────────────────────────────────────────────────────
#
# Same spectral layout as RLZ, so the SA solve walks identical (z_b, k) blocks
# and uses the same wavenumber-offset convention.

function splineTransform!(sharedSpectral::SharedArray{real}, tile::_RLRGrid)
    b_iDim  = tile.params.b_iDim
    b_kDim  = tile.params.b_kDim
    kDim_wn = tile.params.iDim + tile.params.patchOffsetL
    nvars   = length(tile.params.vars)

    # Multi-patch coupling: reload the per-wavenumber R3X borders before every
    # reused-spline solve (slots z_slot_base + 0 / 1+p / 2+p, matching
    # gridTransform(_RLRGrid)); see the RL method above.
    borders = _slot_borders(tile)
    slots_per_z = 1 + 2 * kDim_wn

    for v in 1:nvars
        M = _slot_border(borders, v)
        for z_b in 1:b_kDim
            r1 = (z_b - 1) * b_iDim * (1 + kDim_wn * 2) + 1
            r2 = r1 + b_iDim - 1
            z_slot_base = (z_b - 1) * slots_per_z

            _load_slot_ahat!(tile.ibasis.data[1, v], M, z_slot_base + 0)
            tile.spectral[r1:r2, v] .= SAtransform(tile.ibasis.data[1, v],
                                                     view(sharedSpectral, r1:r2, v))

            for k in 1:kDim_wn
                p  = (k - 1) * 2
                p1 = r2 + 1 + (p * b_iDim)
                p2 = p1 + b_iDim - 1
                _load_slot_ahat!(_wn_spline(tile.ibasis, 2, v, k), M, z_slot_base + 1 + p)
                tile.spectral[p1:p2, v] .= SAtransform(_wn_spline(tile.ibasis, 2, v, k),
                                                         view(sharedSpectral, p1:p2, v))
                p1 = p2 + 1
                p2 = p1 + b_iDim - 1
                _load_slot_ahat!(_wn_spline(tile.ibasis, 3, v, k), M, z_slot_base + 2 + p)
                tile.spectral[p1:p2, v] .= SAtransform(_wn_spline(tile.ibasis, 3, v, k),
                                                         view(sharedSpectral, p1:p2, v))
            end
        end
    end
    return nothing
end

"""
    tileTransform!(sharedSpectral, tile::RLR_Grid, physical, spectral) -> Array{Float64}

Field values and all six derivatives (value, ∂r, ∂r², ∂λ, ∂λ², ∂z, ∂z²) on `tile`'s
gridpoints from the A-coefficients in `spectral`. Variables are processed in parallel on
the default thread pool, as for RiRk/RRR, with per-chunk copies of the azimuthal ring
buffers; the output is bitwise the same for any thread count, and the call is serial and
allocation-free with one thread. The rings `tile.jbasis.data[r, z]` are not written (their
buffers are scratch for every transform; they no longer hold the last variable's
coefficients after this call).
"""
function tileTransform!(sharedSpectral::SharedArray{real},
                          tile::_RLRGrid,
                          physical::Array{real},
                          spectral::Array{real})
    return _tileTransform_chunked!(tile, physical, spectral,
                                   _tile_nchunks(length(tile.params.vars)))
end

# Variables `vrange` of the RLR tile transform with the chunk scratch `s`.
#
# The v1.3.0 algorithm step for step, except that the azimuthal leg runs on the chunk's
# copies of the ring buffers instead of the rings' own `b`/`a`/`uMish`/`ax`/`_scratch_ax`
# (the rings are shared by all variables, `jbasis.data[r, z_b]`):
#   * ring B-coefficients  -> `s.bstore[r][:, z_b]`, filled by the radial leg exactly as
#     the ring's `b` was (every slot is written before it is read);
#   * FAtransform!          -> `apply_phasefilter_inverse!` into `s.abuf[r]`, done just
#     before each inverse FFT of that ring instead of once right after the radial leg. It
#     is a pure function of b and the ring's phase filter and writes all of `a`, so redoing
#     it per derivative order changes nothing, and it needs one A buffer per radius instead
#     of one per (radius, vertical mode);
#   * FItransform! / FIxtransform / FIxxtransform -> the same FIxcoefficients and `mul!`
#     with the ring's own HC2R plan on the chunk buffers. `ax` starts as a copy of the
#     ring's `ax`, because FIxcoefficients leaves the slots it does not write as they
#     were. This relies on an HC2R execute not altering its input (pinned in the tests);
#     FFTW.jl refuses a buffer whose size or alignment differs from the plan's.
# Every radial spline (`ibasis.data[1:3, v]`) and the vertical spline (`kbasis.data[v]`)
# is per variable, so a chunk owns the variables it is given (RACE-2). One visible
# difference from v1.3.0: the rings' buffers are no longer written, so after the call they
# do not hold the last variable's azimuthal coefficients (nothing reads them; every
# transform writes a ring's buffers before reading them).
function _rlr_tile_vars!(tile::_RLRGrid, physical::Array{real}, spectral::Array{real},
                         vrange::UnitRange{Int}, s::_TileScratchRLR)
    kDim_wn = tile.params.iDim + tile.params.patchOffsetL
    kDim    = tile.params.kDim
    b_kDim  = tile.params.b_kDim
    iDim    = tile.params.iDim
    b_iDim  = tile.params.b_iDim
    offL    = tile.params.patchOffsetL

    splineBuffer    = s.splineBuffer
    scratch_i       = s.scratch_i
    kspline_scratch = s.kspline_scratch
    bstore          = s.bstore
    ringBuffer      = s.ringBuffer

    for v in vrange
        kspl = tile.kbasis.data[v]
        isp1 = tile.ibasis.data[1, v]
        isp2 = tile.ibasis.data[2, v]
        isp3 = tile.ibasis.data[3, v]
        for dr in 0:2

            for z_b in 1:b_kDim
                r1 = (z_b - 1) * b_iDim * (1 + kDim_wn * 2) + 1
                r2 = r1 + b_iDim - 1

                copyto!(isp1.a, view(spectral, r1:r2, v))
                _rlr_radial_si!(splineBuffer, 1, isp1, dr, scratch_i)
                @inbounds for r in 1:iDim
                    bstore[r][1, z_b] = splineBuffer[r, 1]
                end

                for k in 1:kDim_wn
                    p  = (k - 1) * 2
                    p1 = r2 + 1 + (p * b_iDim)
                    p2 = p1 + b_iDim - 1

                    copyto!(isp2.a, view(spectral, p1:p2, v))
                    _rlr_radial_si!(splineBuffer, 2, isp2, dr, scratch_i)

                    p1 = p2 + 1
                    p2 = p1 + b_iDim - 1
                    copyto!(isp3.a, view(spectral, p1:p2, v))
                    _rlr_radial_si!(splineBuffer, 3, isp3, dr, scratch_i)

                    @inbounds for r in 1:iDim
                        if k <= tile.jbasis.data[r, z_b].params.kmax
                            br = bstore[r]
                            rk = k + 1
                            ik = size(br, 1) - k + 1     # the ring's bDim - k + 1
                            br[rk, z_b] = splineBuffer[r, 2]
                            br[ik, z_b] = splineBuffer[r, 3]
                        end
                    end
                end
            end  # for z_b

            zi = 1
            for r in 1:iDim
                lpoints = tile.jbasis.data[r, 1].params.yDim

                for dl in 0:2
                    if dr > 0 && dl > 0
                        continue
                    end

                    for z_b in 1:b_kDim
                        ring = tile.jbasis.data[r, z_b]
                        _rlr_ring_inverse!(ringBuffer, z_b, ring, s, r, dr == 0 ? dl : 0)
                    end

                    for l in 1:lpoints
                        @inbounds for z_b in 1:b_kDim
                            kspl.b[z_b] = ringBuffer[l, z_b]
                        end
                        SAtransform!(kspl)

                        z1 = zi + (l-1)*kDim
                        z2 = z1 + kDim - 1
                        if dr == 0 && dl == 0
                            SItransform!(kspl)
                            physical[z1:z2, v, 1] .= kspl.uMish
                            SIxtransform(kspl, kspline_scratch)
                            physical[z1:z2, v, 6] .= kspline_scratch
                            SIxxtransform(kspl, kspline_scratch)
                            physical[z1:z2, v, 7] .= kspline_scratch
                        elseif dr == 0 && dl == 1
                            SItransform!(kspl)
                            physical[z1:z2, v, 4] .= kspl.uMish
                        elseif dr == 0 && dl == 2
                            SItransform!(kspl)
                            physical[z1:z2, v, 5] .= kspl.uMish
                        elseif dr == 1
                            SItransform!(kspl)
                            physical[z1:z2, v, 2] .= kspl.uMish
                        elseif dr == 2
                            SItransform!(kspl)
                            physical[z1:z2, v, 3] .= kspl.uMish
                        end
                    end
                end  # for dl

                zi += lpoints * kDim
            end  # for r
        end  # for dr
    end  # for v

    return physical
end

# Radial inverse of derivative order `dr` into column `col` of `splineBuffer`. Order 0 runs
# `SItransform!` (as v1.3.0, which leaves the result in `isp.uMish`); orders 1 and 2 the
# in-place SIx/SIxx into `scratch` (v1.3.0 used the allocating forms: same values).
@inline function _rlr_radial_si!(splineBuffer::Matrix{real}, col::Int, isp::Spline1D,
                                 dr::Int, scratch::Vector{real})
    if dr == 0
        u = SItransform!(isp)
    elseif dr == 1
        u = SIxtransform(isp, scratch)
    else
        u = SIxxtransform(isp, scratch)
    end
    @inbounds for r in eachindex(u)
        splineBuffer[r, col] = u[r]
    end
    return splineBuffer
end

# Azimuthal inverse (derivative order `dl`) of the ring at radius `r`, vertical mode `col`:
# FAtransform! from the chunk's B-coefficients, then the FItransform! / FIxtransform /
# FIxxtransform sequence of v1.3.0, on the chunk's buffers for radius `r`, into column
# `col` of `ringBuffer`.
function _rlr_ring_inverse!(ringBuffer::Matrix{real}, col::Int, ring::Fourier.Fourier1D,
                            s::_TileScratchRLR, r::Int, dl::Int)
    a   = s.abuf[r]
    out = s.outbuf[r]
    Fourier.apply_phasefilter_inverse!(a, view(s.bstore[r], :, col), ring.phasefilter)
    if dl == 0
        mul!(out, ring.ifftPlan, a)
    else
        ax = s.axbuf[r]
        copyto!(ax, ring.ax)
        Fourier.FIxcoefficients(ring.params, a, ax)
        if dl == 2
            scr = s.scrbuf[r]
            copyto!(scr, ax)
            Fourier.FIxcoefficients(ring.params, scr, ax)
        end
        mul!(out, ring.ifftPlan, ax)
    end
    @inbounds for l in eachindex(out)
        ringBuffer[l, col] = out[l]
    end
    return ringBuffer
end

function _tileTransform_chunked!(tile::_RLRGrid, physical::Array{real},
                                 spectral::Array{real}, nchunks::Int)
    nvars = length(tile.params.vars)
    nch = clamp(nchunks, 1, max(nvars, 1))
    pool = _tile_scratch_pool(tile, nch)
    if nch == 1
        _rlr_tile_vars!(tile, physical, spectral, 1:nvars, pool[1])
    else
        Threads.@threads :dynamic for c in 1:nch
            _rlr_tile_vars!(tile, physical, spectral, _chunk_range(nvars, nch, c), pool[c])
        end
    end
    return physical
end

# ────────────────────────────────────────────────────────────────────────────
# splineTransform! / tileTransform!  (B → A) — 3D Spherical (SLR)
# ────────────────────────────────────────────────────────────────────────────

function splineTransform!(sharedSpectral::SharedArray{real}, tile::_SLRGrid)
    b_iDim  = tile.params.b_iDim
    b_kDim  = tile.params.b_kDim
    kDim_wn = tile.params.iDim + tile.params.patchOffsetL
    nvars   = length(tile.params.vars)

    # Each wavenumber's coupled border on every vertical level (slots as in gridTransform).
    borders = _slot_borders(tile)
    slots_per_z = 1 + 2 * kDim_wn

    for v in 1:nvars
        M = _slot_border(borders, v)
        for z_b in 1:b_kDim
            r1 = (z_b - 1) * b_iDim * (1 + kDim_wn * 2) + 1
            r2 = r1 + b_iDim - 1
            z_slot_base = (z_b - 1) * slots_per_z

            _load_slot_ahat!(tile.ibasis.data[1, v], M, z_slot_base + 0)
            tile.spectral[r1:r2, v] .= SAtransform(tile.ibasis.data[1, v],
                                                     view(sharedSpectral, r1:r2, v))

            for k in 1:kDim_wn
                p  = (k - 1) * 2
                p1 = r2 + 1 + (p * b_iDim)
                p2 = p1 + b_iDim - 1
                _load_slot_ahat!(tile.ibasis.data[2, v], M, z_slot_base + 1 + p)
                tile.spectral[p1:p2, v] .= SAtransform(tile.ibasis.data[2, v],
                                                         view(sharedSpectral, p1:p2, v))
                p1 = p2 + 1
                p2 = p1 + b_iDim - 1
                _load_slot_ahat!(tile.ibasis.data[3, v], M, z_slot_base + 2 + p)
                tile.spectral[p1:p2, v] .= SAtransform(tile.ibasis.data[3, v],
                                                         view(sharedSpectral, p1:p2, v))
            end
        end
    end
    return nothing
end

function tileTransform!(sharedSpectral::SharedArray{real},
                          tile::_SLRGrid,
                          physical::Array{real},
                          spectral::Array{real})
    kDim_wn = tile.params.iDim + tile.params.patchOffsetL
    kDim    = tile.params.kDim
    b_kDim  = tile.params.b_kDim
    iDim    = tile.params.iDim
    b_iDim  = tile.params.b_iDim

    splineBuffer    = zeros(Float64, iDim, 3)
    kspline_scratch = Vector{Float64}(undef, kDim)

    for v in values(tile.params.vars)
        kspl = tile.kbasis.data[v]
        for dr in 0:2

            for z_b in 1:b_kDim
                r1 = (z_b - 1) * b_iDim * (1 + kDim_wn * 2) + 1
                r2 = r1 + b_iDim - 1

                tile.ibasis.data[1, v].a .= spectral[r1:r2, v]
                if dr == 0
                    splineBuffer[:, 1] .= SItransform!(tile.ibasis.data[1, v])
                elseif dr == 1
                    splineBuffer[:, 1] .= SIxtransform(tile.ibasis.data[1, v])
                else
                    splineBuffer[:, 1] .= SIxxtransform(tile.ibasis.data[1, v])
                end
                for r in 1:iDim
                    tile.jbasis.data[r, z_b].b[1] = splineBuffer[r, 1]
                end

                for k in 1:kDim_wn
                    p  = (k - 1) * 2
                    p1 = r2 + 1 + (p * b_iDim)
                    p2 = p1 + b_iDim - 1

                    tile.ibasis.data[2, v].a .= spectral[p1:p2, v]
                    if dr == 0
                        splineBuffer[:, 2] .= SItransform!(tile.ibasis.data[2, v])
                    elseif dr == 1
                        splineBuffer[:, 2] .= SIxtransform(tile.ibasis.data[2, v])
                    else
                        splineBuffer[:, 2] .= SIxxtransform(tile.ibasis.data[2, v])
                    end

                    p1 = p2 + 1
                    p2 = p1 + b_iDim - 1
                    tile.ibasis.data[3, v].a .= spectral[p1:p2, v]
                    if dr == 0
                        splineBuffer[:, 3] .= SItransform!(tile.ibasis.data[3, v])
                    elseif dr == 1
                        splineBuffer[:, 3] .= SIxtransform(tile.ibasis.data[3, v])
                    else
                        splineBuffer[:, 3] .= SIxxtransform(tile.ibasis.data[3, v])
                    end

                    for r in 1:iDim
                        if k <= tile.jbasis.data[r, z_b].params.kmax
                            rk = k + 1
                            ik = tile.jbasis.data[r, z_b].params.bDim - k + 1
                            tile.jbasis.data[r, z_b].b[rk] = splineBuffer[r, 2]
                            tile.jbasis.data[r, z_b].b[ik] = splineBuffer[r, 3]
                        end
                    end
                end

                for r in 1:iDim
                    FAtransform!(tile.jbasis.data[r, z_b])
                end
            end  # for z_b

            zi = 1
            for r in 1:iDim
                lpoints    = tile.jbasis.data[r, 1].params.yDim
                ringBuffer = zeros(Float64, lpoints, b_kDim)

                for dl in 0:2
                    if dr > 0 && dl > 0
                        continue
                    end

                    for z_b in 1:b_kDim
                        if dr == 0
                            if dl == 0
                                ringBuffer[:, z_b] .= FItransform!(tile.jbasis.data[r, z_b])
                            elseif dl == 1
                                ringBuffer[:, z_b] .= FIxtransform(tile.jbasis.data[r, z_b])
                            else
                                ringBuffer[:, z_b] .= FIxxtransform(tile.jbasis.data[r, z_b])
                            end
                        else
                            ringBuffer[:, z_b] .= FItransform!(tile.jbasis.data[r, z_b])
                        end
                    end

                    for l in 1:lpoints
                        for z_b in 1:b_kDim
                            kspl.b[z_b] = ringBuffer[l, z_b]
                        end
                        SAtransform!(kspl)

                        z1 = zi + (l - 1) * kDim
                        z2 = z1 + kDim - 1
                        if dr == 0 && dl == 0
                            SItransform!(kspl)
                            physical[z1:z2, v, 1] .= kspl.uMish
                            SIxtransform(kspl, kspline_scratch)
                            physical[z1:z2, v, 6] .= kspline_scratch
                            SIxxtransform(kspl, kspline_scratch)
                            physical[z1:z2, v, 7] .= kspline_scratch
                        elseif dr == 0 && dl == 1
                            SItransform!(kspl)
                            physical[z1:z2, v, 4] .= kspl.uMish
                        elseif dr == 0 && dl == 2
                            SItransform!(kspl)
                            physical[z1:z2, v, 5] .= kspl.uMish
                        elseif dr == 1
                            SItransform!(kspl)
                            physical[z1:z2, v, 2] .= kspl.uMish
                        elseif dr == 2
                            SItransform!(kspl)
                            physical[z1:z2, v, 3] .= kspl.uMish
                        end
                    end
                end  # for dl

                zi += lpoints * kDim
            end  # for r
        end  # for dr
    end  # for v

    return physical
end

# ════════════════════════════════════════════════════════════════════════════
# Convenience wrappers / backward-compat helpers
# ════════════════════════════════════════════════════════════════════════════

"""
    gridTransform!(patch, tile)

Evaluate `patch`'s spectral representation at `tile`'s gridpoints and write the
result into `tile.physical` (values and first + second i-derivatives).

This 2-argument form is the primary cross-grid evaluation interface.  It reads
`patch.spectral`, runs the B→A transform on the patch's own spline objects, then
evaluates at the tile gridpoints.

See also: [`gridTransform!`](@ref), [`spectralTransform!`](@ref)
"""
function gridTransform!(patch::_1DCartesianGrid, tile::_1DCartesianGrid)
    tile_pts = getGridpoints(tile)
    nvars = size(patch.spectral, 2)
    for v in 1:nvars
        sp = patch.ibasis.data[1, v]
        sp.b .= view(patch.spectral, :, v)
        SAtransform!(sp)
        SItransform(sp,   tile_pts, view(tile.physical, :, v, 1))
        SIxtransform(sp,  tile_pts, view(tile.physical, :, v, 2))
        SIxxtransform(sp, tile_pts, view(tile.physical, :, v, 3))
    end
    return tile.physical
end

"""
    gridTransform!(patchSplines, patchSpectral, patchParams, tile, splineBuffer)

5-argument explicit form of the cross-grid inverse transform.  Reads B-coefficients
from `patchSpectral`, uses `patchSplines` for the SA transform, and evaluates at
`tile`'s gridpoints.  `splineBuffer` is accepted for API uniformity but is unused
for 1-D grids.

See also: [`gridTransform!`](@ref)
"""
function gridTransform!(patchSplines::SplineBasisArray,
                         patchSpectral::Array{real},
                         patchParams::SpringsteelGridParameters,
                         tile::_1DCartesianGrid,
                         splineBuffer::Array)
    tile_pts = getGridpoints(tile)
    nvars = size(patchSpectral, 2)
    for v in 1:nvars
        sp = patchSplines.data[1, v]
        sp.b .= view(patchSpectral, :, v)
        SAtransform!(sp)
        SItransform(sp,   tile_pts, view(tile.physical, :, v, 1))
        SIxtransform(sp,  tile_pts, view(tile.physical, :, v, 2))
        SIxxtransform(sp, tile_pts, view(tile.physical, :, v, 3))
    end
    return tile.physical
end

"""
    allocateSplineBuffer(patch, tile) -> Array

2-argument form: allocate a spline buffer sized for `tile`.
Delegates to the 1-argument form `allocateSplineBuffer(tile)`.

See also: [`allocateSplineBuffer`](@ref)
"""
function allocateSplineBuffer(patch::SpringsteelGrid, tile::SpringsteelGrid)
    return allocateSplineBuffer(tile)
end

"""
    calcHaloMap(patch, tile) -> SparseMatrixCSC{Float64, Int64}

2-argument convenience form of `calcHaloMap`.  Calls the 3-argument internal
implementation with `tile` used as both left and right neighbours (sufficient
for the halo-map computation, which only reads `tile1`).

See also: [`calcHaloMap`](@ref)
"""
function calcHaloMap(patch::SpringsteelGrid, tile::SpringsteelGrid)
    return calcHaloMap(patch, tile, tile)
end

"""
    sumSpectralTile(dest, tileSpectral, siL, siR)

Lower-level accumulation: add `tileSpectral` into `dest[siL:siR, :]`.

This is the array-only variant (no `SpringsteelGrid` objects required).
Multiple calls accumulate (sum) contributions.

See also: [`sumSpectralTile!`](@ref)
"""
function sumSpectralTile(dest::Array{real}, tileSpectral::Array{real},
                          siL::int, siR::int)
    dest[siL:siR, :] .+= tileSpectral[:, :]
    return dest
end

"""
    setSpectralTile(dest, patchParams, tile)

3-argument array form: zero `dest` then write `tile.spectral` into the rows
`tile.params.spectralIndexL : tile.params.spectralIndexR`.

See also: [`setSpectralTile!`](@ref)
"""
function setSpectralTile(dest::Array{real}, patchParams::SpringsteelGridParameters,
                          tile::SpringsteelGrid)
    dest[:] .= 0.0
    siL = tile.params.spectralIndexL
    siR = tile.params.spectralIndexR
    dest[siL:siR, :] .= tile.spectral[:, :]
    return dest
end

# ════════════════════════════════════════════════════════════════════════════
# 2-D Cartesian Spline×Chebyshev (RZ) tiling
# ════════════════════════════════════════════════════════════════════════════
#
# The RZ spectral array is laid out as b_kDim consecutive blocks of b_iDim
# rows: block z holds the i-direction (spline) coefficients for Chebyshev
# mode z (see transforms_cartesian.jl). Tiles split the i-dimension only, so
# every block has the same tile window starting at spectralIndexL and the
# same 3-row right halo as the 1-D Cartesian case, repeated per block.

"""
    calcPatchMap(patch::RZ_Grid, tile::RZ_Grid) -> SparseMatrixCSC{Float64, Int64}

Mark the inner (non-halo) spectral rows contributed by `tile` within the patch
spectral array, repeated for each of the `b_kDim` Chebyshev-mode blocks.

See also: [`calcHaloMap`](@ref)
"""
function calcPatchMap(patch::Union{_2DCartesianRZ, _2DCartesianRiRk},
                      tile::Union{_2DCartesianRZ, _2DCartesianRiRk})
    n           = size(patch.spectral, 1)
    nvars       = size(patch.spectral, 2)
    b_kDim      = tile.params.b_kDim
    siL         = tile.params.spectralIndexL
    patchStride = patch.params.b_iDim
    tileShare   = tile.params.b_iDim - 4  # inner rows (excluding 3-row halo)

    map_arr = spzeros(Float64, n, nvars)
    for z in 1:b_kDim
        p1 = (z - 1) * patchStride + siL
        p2 = p1 + tileShare
        if p1 >= 1 && p2 <= n
            map_arr[p1:p2, :] .= 1.0
        end
    end
    return map_arr
end

"""
    calcHaloMap(patch::RZ_Grid, tile1::RZ_Grid, tile2::RZ_Grid) -> SparseMatrixCSC{Float64, Int64}

Mark the 3-row right-edge halo of `tile1` within the patch spectral array,
repeated for each of the `b_kDim` Chebyshev-mode blocks.

See also: [`calcPatchMap`](@ref)
"""
function calcHaloMap(patch::Union{_2DCartesianRZ, _2DCartesianRiRk},
                     tile1::Union{_2DCartesianRZ, _2DCartesianRiRk},
                     tile2::Union{_2DCartesianRZ, _2DCartesianRiRk})
    n           = size(patch.spectral, 1)
    nvars       = size(patch.spectral, 2)
    b_kDim      = tile1.params.b_kDim
    siL         = tile1.params.spectralIndexL
    patchStride = patch.params.b_iDim
    tileShare   = tile1.params.b_iDim - 3  # first halo index within tile block

    map_arr = spzeros(Float64, n, nvars)
    for z in 1:b_kDim
        p1 = (z - 1) * patchStride + siL + tileShare
        if p1 >= 1 && p1 + 2 <= n
            map_arr[p1:p1+2, :] .= 1.0
        end
    end
    return map_arr
end

"""
    splineTransform!(sharedSpectral, tile::RZ_Grid) -> Nothing

Apply the SA (B-vector → A-coefficient) transform for every Chebyshev-mode
block in `tile`, reading B-coefficients from `sharedSpectral`. Single-tile
form: `tile` spans the full patch.

See also: [`tileTransform!`](@ref)
"""
function splineTransform!(sharedSpectral::SharedArray{real},
                          tile::Union{_2DCartesianRZ, _2DCartesianRiRk})
    b_iDim = tile.params.b_iDim
    b_kDim = tile.params.b_kDim

    for v in 1:length(tile.params.vars)
        for z in 1:b_kDim
            r1 = (z - 1) * b_iDim + 1
            r2 = r1 + b_iDim - 1
            # Bounded form: this is where the i-direction A-coefficients of the STATE are
            # produced, so it is where an i-direction positivity bound has to bite. With no
            # bound installed it is the plain `SAtransform`. See the MULTI-DIMENSIONAL
            # DESIGN note in CubicBSpline.jl — bounding this leg is what keeps the k-leg
            # feasible.
            tile.spectral[r1:r2, v] .= SAtransform_bounded(tile.ibasis.data[z, v],
                                                           view(sharedSpectral, r1:r2, v))
        end
    end
    return nothing
end

"""
    splineTransform!(sharedSpectral, patch::RZ_Grid, tile::RZ_Grid) -> Nothing

Apply the SA transform per Chebyshev-mode block using the patch splines, then
extract the tile's A-coefficient window (starting at `spectralIndexL`) into
`tile.spectral`.

See also: [`tileTransform!`](@ref)
"""
function splineTransform!(sharedSpectral::SharedArray{real},
                            patch::Union{_2DCartesianRZ, _2DCartesianRiRk},
                            tile::Union{_2DCartesianRZ, _2DCartesianRiRk})
    b_iDim_tile  = tile.params.b_iDim
    b_iDim_patch = patch.params.b_iDim
    b_kDim       = tile.params.b_kDim
    siL          = tile.params.spectralIndexL

    for v in 1:length(tile.params.vars)
        for z in 1:b_kDim
            pp1 = (z - 1) * b_iDim_patch + 1
            tp1 = (z - 1) * b_iDim_tile + 1
            patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                SAtransform_bounded(patch.ibasis.data[z, v],
                                    view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
            tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]
        end
    end
    return nothing
end

"""
    tileTransform!(sharedSpectral, tile::RZ_Grid, physical, spectral) -> Array{Float64}

Evaluate field values and derivatives on `tile`'s gridpoints from the
A-coefficients in `spectral` (populated by [`splineTransform!`](@ref)).

Mirrors [`gridTransform!`](@ref) for the RZ layout, but starts from spline
A-coefficients instead of B-vectors. Populates all five derivative slots of
`physical` (value, ∂i, ∂i², ∂k, ∂k²).
"""
function tileTransform!(sharedSpectral::SharedArray{real},
                          tile::_2DCartesianRZ,
                          physical::Array{real},
                          spectral::Array{real})
    iDim   = tile.params.iDim
    kDim   = tile.params.kDim
    b_iDim = tile.params.b_iDim
    b_kDim = tile.params.b_kDim
    nvars  = length(tile.params.vars)
    s = _scratch(tile)
    splineBuffer   = s.splineBuffer
    spline_scratch = s.spline_scratch

    for v in 1:nvars
        for dr in 0:2
            # i-direction inverse transform per Chebyshev-mode block
            for z in 1:b_kDim
                r1 = (z - 1) * b_iDim + 1
                isp = tile.ibasis.data[z, v]
                copyto!(isp.a, view(spectral, r1:r1+b_iDim-1, v))
                if dr == 0
                    SItransform!(isp)
                    @inbounds for r in 1:iDim
                        splineBuffer[r, z] = isp.uMish[r]
                    end
                elseif dr == 1
                    SIxtransform(isp, spline_scratch)
                    @inbounds for r in 1:iDim
                        splineBuffer[r, z] = spline_scratch[r]
                    end
                else
                    SIxxtransform(isp, spline_scratch)
                    @inbounds for r in 1:iDim
                        splineBuffer[r, z] = spline_scratch[r]
                    end
                end
            end

            # k-direction inverse transform per i gridpoint
            kcol = tile.kbasis.data[v]
            for r in 1:iDim
                @inbounds for z in 1:b_kDim
                    kcol.b[z] = splineBuffer[r, z]
                end
                CAtransform!(kcol)
                CItransform!(kcol)
                z1 = (r - 1) * kDim + 1
                z2 = z1 + kDim - 1
                if dr == 0
                    copyto!(view(physical, z1:z2, v, 1), kcol.uMish)
                    # Reuse kcol.uMish as scratch — its prior content was just copied above.
                    CIxtransform(kcol, kcol.uMish)
                    copyto!(view(physical, z1:z2, v, 4), kcol.uMish)
                    CIxxtransform(kcol, kcol.uMish)
                    copyto!(view(physical, z1:z2, v, 5), kcol.uMish)
                elseif dr == 1
                    copyto!(view(physical, z1:z2, v, 2), kcol.uMish)
                else
                    copyto!(view(physical, z1:z2, v, 3), kcol.uMish)
                end
            end
        end
    end
    return physical
end

"""
    tileTransform!(sharedSpectral, tile::RiRk_Grid, physical, spectral) -> Array{Float64}

RiRk (spline-i × spline-k) analog of the RZ [`tileTransform!`](@ref): the
i-direction inverse transform is identical, while the k-direction uses cubic
B-spline transforms (`SAtransform!`/`SItransform!`/`SIxtransform`/`SIxxtransform`)
instead of Chebyshev. Populates all five derivative slots (value, ∂i, ∂i², ∂k, ∂k²).

Variables are processed in parallel on the default thread pool (one contiguous
chunk of variables per thread, at most one chunk per variable); each variable's
arithmetic does not depend on the split, so the output is bitwise the same for any
thread count. With one thread (or one variable) the call is serial and allocation-free.
"""
function tileTransform!(sharedSpectral::SharedArray{real},
                          tile::_2DCartesianRiRk,
                          physical::Array{real},
                          spectral::Array{real})
    return _tileTransform_chunked!(tile, physical, spectral,
                                   _tile_nchunks(length(tile.params.vars)))
end

# Variables `vrange` of the RiRk tile transform, using the given scratch. Each variable
# touches only its own splines (`ibasis.data[:, v]`, `kbasis.data[v]`) and its own slice
# `physical[:, v, :]`, and the scratch is fully written before it is read, so any split of
# the variables gives bitwise the same result as the serial loop (RACE-2).
function _rirk_tile_vars!(tile::_2DCartesianRiRk, physical::Array{real},
                          spectral::Array{real}, vrange::UnitRange{Int},
                          splineBuffer::Matrix{real}, spline_scratch::Vector{real})
    iDim   = tile.params.iDim
    kDim   = tile.params.kDim
    b_iDim = tile.params.b_iDim
    b_kDim = tile.params.b_kDim

    for v in vrange
        for dr in 0:2
            # i-direction inverse transform per vertical-spline-mode block
            for z in 1:b_kDim
                r1 = (z - 1) * b_iDim + 1
                isp = tile.ibasis.data[z, v]
                copyto!(isp.a, view(spectral, r1:r1+b_iDim-1, v))
                if dr == 0
                    SItransform!(isp)
                    @inbounds for r in 1:iDim
                        splineBuffer[r, z] = isp.uMish[r]
                    end
                elseif dr == 1
                    SIxtransform(isp, spline_scratch)
                    @inbounds for r in 1:iDim
                        splineBuffer[r, z] = spline_scratch[r]
                    end
                else
                    SIxxtransform(isp, spline_scratch)
                    @inbounds for r in 1:iDim
                        splineBuffer[r, z] = spline_scratch[r]
                    end
                end
            end

            # k-direction inverse transform per i gridpoint
            kcol = tile.kbasis.data[v]
            # Inhomogeneous Neumann (R1T1X) — see the identical block in
            # `gridTransform(::_2DCartesianRiRk, …)`. This is the per-step path
            # in a tiled/distributed run, so it must apply the same per-column
            # wall derivative or the tiled and single-patch fits disagree.
            wall_du = tile.kbasis.wall_du
            xL = haskey(kcol.params.BCL, "X1") && !isempty(wall_du)
            xR = haskey(kcol.params.BCR, "X1") && !isempty(wall_du)
            for r in 1:iDim
                @inbounds for z in 1:b_kDim
                    kcol.b[z] = splineBuffer[r, z]
                end
                xL && CubicBSpline.set_ahat_neumann!(kcol, wall_du[r, v, 1, dr+1], :left)
                xR && CubicBSpline.set_ahat_neumann!(kcol, wall_du[r, v, 2, dr+1], :right)
                # Value pass only; see the identical block in
                # `gridTransform(::_2DCartesianRiRk, …)`.
                dr == 0 ? SAtransform_bounded!(kcol) : SAtransform!(kcol)
                SItransform!(kcol)
                z1 = (r - 1) * kDim + 1
                z2 = z1 + kDim - 1
                if dr == 0
                    copyto!(view(physical, z1:z2, v, 1), kcol.uMish)
                    # Reuse kcol.uMish as scratch — its prior content was just copied above.
                    SIxtransform(kcol, kcol.uMish)
                    copyto!(view(physical, z1:z2, v, 4), kcol.uMish)
                    SIxxtransform(kcol, kcol.uMish)
                    copyto!(view(physical, z1:z2, v, 5), kcol.uMish)
                elseif dr == 1
                    copyto!(view(physical, z1:z2, v, 2), kcol.uMish)
                else
                    copyto!(view(physical, z1:z2, v, 3), kcol.uMish)
                end
            end
        end
    end
    return physical
end

function _tileTransform_chunked!(tile::_2DCartesianRiRk, physical::Array{real},
                                 spectral::Array{real}, nchunks::Int)
    nvars = length(tile.params.vars)
    nch = clamp(nchunks, 1, max(nvars, 1))
    if nch == 1
        s = _scratch(tile)
        _rirk_tile_vars!(tile, physical, spectral, 1:nvars, s.splineBuffer, s.spline_scratch)
    else
        pool = _tile_scratch_pool(tile, nch)
        Threads.@threads :dynamic for c in 1:nch
            sc = pool[c]
            _rirk_tile_vars!(tile, physical, spectral, _chunk_range(nvars, nch, c),
                             sc.splineBuffer, sc.spline_scratch)
        end
    end
    return physical
end

# ════════════════════════════════════════════════════════════════════════════
# 3-D Cartesian Spline×Spline×Spline (RRR) i-tiling
# ════════════════════════════════════════════════════════════════════════════
#
# The RRR spectral array is b_jDim*b_kDim consecutive blocks of b_iDim rows:
# block q = (z-1)*b_jDim + l holds the i-direction coefficients of j-mode l and
# k-mode z (`spectral[(z-1)*b_jDim*b_iDim + (l-1)*b_iDim + i]`,
# transforms_cartesian.jl). Tiles split the i-dimension only (calcTileSizes with an
# integer tile count; the j and k bases are the patch's), so every block carries the
# same tile window at spectralIndexL and the same 3-row right halo -- exactly the
# RiRk layout with b_kDim blocks replaced by b_jDim*b_kDim. The generic fallbacks
# (calcPatchMap / calcHaloMap on SpringsteelGrid) mark the FIRST block only, and no
# splineTransform! / tileTransform! existed for this grid.

"""
    calcPatchMap(patch::RRR_Grid, tile::RRR_Grid) -> SparseMatrixCSC{Float64, Int64}

Mark the inner (non-halo) spectral rows of `tile` within the patch spectral array,
repeated for each of the `b_jDim*b_kDim` i-blocks of the RRR layout.
"""
function calcPatchMap(patch::_3DCartesianRRR, tile::_3DCartesianRRR)
    n           = size(patch.spectral, 1)
    nvars       = size(patch.spectral, 2)
    nblk        = tile.params.b_jDim * tile.params.b_kDim
    siL         = tile.params.spectralIndexL
    patchStride = patch.params.b_iDim
    tileShare   = tile.params.b_iDim - 4  # inner rows (excluding 3-row halo)

    map_arr = spzeros(Float64, n, nvars)
    for q in 1:nblk
        p1 = (q - 1) * patchStride + siL
        p2 = p1 + tileShare
        if p1 >= 1 && p2 <= n
            map_arr[p1:p2, :] .= 1.0
        end
    end
    return map_arr
end

"""
    calcHaloMap(patch::RRR_Grid, tile1::RRR_Grid, tile2::RRR_Grid) -> SparseMatrixCSC{Float64, Int64}

Mark the 3-row right-edge halo of `tile1` within the patch spectral array, repeated for
each of the `b_jDim*b_kDim` i-blocks of the RRR layout.
"""
function calcHaloMap(patch::_3DCartesianRRR, tile1::_3DCartesianRRR, tile2::_3DCartesianRRR)
    n           = size(patch.spectral, 1)
    nvars       = size(patch.spectral, 2)
    nblk        = tile1.params.b_jDim * tile1.params.b_kDim
    siL         = tile1.params.spectralIndexL
    patchStride = patch.params.b_iDim
    tileShare   = tile1.params.b_iDim - 3  # first halo index within tile block

    map_arr = spzeros(Float64, n, nvars)
    for q in 1:nblk
        p1 = (q - 1) * patchStride + siL + tileShare
        if p1 >= 1 && p1 + 2 <= n
            map_arr[p1:p1+2, :] .= 1.0
        end
    end
    return map_arr
end

"""
    splineTransform!(sharedSpectral, tile::RRR_Grid) -> Nothing

The SA (B-vector → A-coefficient) transform of every i-block of `tile`, reading the
B-coefficients from `sharedSpectral`. Single-tile form: `tile` spans the whole patch.
"""
function splineTransform!(sharedSpectral::SharedArray{real}, tile::_3DCartesianRRR)
    b_iDim = tile.params.b_iDim
    b_jDim = tile.params.b_jDim
    b_kDim = tile.params.b_kDim
    for v in 1:length(tile.params.vars)
        for z in 1:b_kDim, l in 1:b_jDim
            r1 = ((z - 1) * b_jDim + (l - 1)) * b_iDim + 1
            r2 = r1 + b_iDim - 1
            tile.spectral[r1:r2, v] .= SAtransform_bounded(tile.ibasis.data[l, z, v],
                                                           view(sharedSpectral, r1:r2, v))
        end
    end
    return nothing
end

"""
    splineTransform!(sharedSpectral, patch::RRR_Grid, tile::RRR_Grid) -> Nothing

SA transform of every i-block on the PATCH splines, then the tile's A-coefficient window
(starting at `spectralIndexL`) of each block copied into `tile.spectral`.
"""
function splineTransform!(sharedSpectral::SharedArray{real},
                          patch::_3DCartesianRRR, tile::_3DCartesianRRR)
    b_iDim_tile  = tile.params.b_iDim
    b_iDim_patch = patch.params.b_iDim
    b_jDim       = tile.params.b_jDim
    b_kDim       = tile.params.b_kDim
    siL          = tile.params.spectralIndexL

    for v in 1:length(tile.params.vars)
        for z in 1:b_kDim, l in 1:b_jDim
            q = (z - 1) * b_jDim + l
            pp1 = (q - 1) * b_iDim_patch + 1
            tp1 = (q - 1) * b_iDim_tile + 1
            patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                SAtransform_bounded(patch.ibasis.data[l, z, v],
                                    view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
            tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]
        end
    end
    return nothing
end

"""
    tileTransform!(sharedSpectral, tile::RRR_Grid, physical, spectral) -> Array{Float64}

Field values and all six derivatives on `tile`'s gridpoints from the i-direction
A-coefficients in `spectral` (populated by [`splineTransform!`](@ref)). This is the RRR
[`gridTransform`](@ref) with its first step reading the A-coefficients directly (no
`SAtransform!`); the j and k legs are identical, so the seven slots follow the same
convention (value, ∂i, ∂i², ∂j, ∂j², ∂k, ∂k²).

Threaded over variables exactly as the RiRk method: bitwise independent of the thread
count, serial and allocation-free with one thread.
"""
function tileTransform!(sharedSpectral::SharedArray{real},
                        tile::_3DCartesianRRR,
                        physical::Array{real},
                        spectral::Array{real})
    return _tileTransform_chunked!(tile, physical, spectral,
                                   _tile_nchunks(length(tile.params.vars)))
end

# Variables `vrange` of the RRR tile transform with the scratch `s` (a `_ScratchRRR` or
# `_TileScratchRRR`). Per-variable independent, as `_rirk_tile_vars!`.
function _rrr_tile_vars!(tile::_3DCartesianRRR, physical::Array{real},
                         spectral::Array{real}, vrange::UnitRange{Int}, s)
    iDim   = tile.params.iDim
    jDim   = tile.params.jDim
    kDim   = tile.params.kDim
    b_iDim = tile.params.b_iDim
    b_jDim = tile.params.b_jDim
    b_kDim = tile.params.b_kDim
    splineBuffer_r     = s.splineBuffer_r
    splineBuffer_l     = s.splineBuffer_l
    splineBuffer_l_1st = s.splineBuffer_l_1st
    splineBuffer_l_2nd = s.splineBuffer_l_2nd
    scratch_i          = s.scratch_i
    scratch_j          = s.scratch_j

    for v in vrange
        for dr in 0:2
            # i-direction inverse transform from the A-coefficients
            for z in 1:b_kDim
                for l in 1:b_jDim
                    idx = (z-1)*b_jDim*b_iDim + (l-1)*b_iDim + 1
                    isp = tile.ibasis.data[l, z, v]
                    copyto!(isp.a, view(spectral, idx:idx+b_iDim-1, v))
                    if dr == 0
                        SItransform!(isp)
                        @inbounds for r in 1:iDim
                            splineBuffer_r[r, l, z] = isp.uMish[r]
                        end
                    elseif dr == 1
                        SIxtransform(isp, scratch_i)
                        @inbounds for r in 1:iDim
                            splineBuffer_r[r, l, z] = scratch_i[r]
                        end
                    else
                        SIxxtransform(isp, scratch_i)
                        @inbounds for r in 1:iDim
                            splineBuffer_r[r, l, z] = scratch_i[r]
                        end
                    end
                end
            end

            # j and k legs, as gridTransform for RRR
            for r in 1:iDim
                for z in 1:b_kDim
                    jsp = tile.jbasis.data[r, z, v]
                    @inbounds for l in 1:b_jDim
                        jsp.b[l] = splineBuffer_r[r, l, z]
                    end
                    SAtransform!(jsp)
                    SItransform!(jsp)
                    @inbounds for l in 1:jDim
                        splineBuffer_l[l, z] = jsp.uMish[l]
                    end
                    if dr == 0
                        SIxtransform(jsp, scratch_j)
                        @inbounds for l in 1:jDim
                            splineBuffer_l_1st[l, z] = scratch_j[l]
                        end
                        SIxxtransform(jsp, scratch_j)
                        @inbounds for l in 1:jDim
                            splineBuffer_l_2nd[l, z] = scratch_j[l]
                        end
                    end
                end

                for l in 1:jDim
                    ksp = tile.kbasis.data[r, l, v]
                    @inbounds for zb in 1:b_kDim
                        ksp.b[zb] = splineBuffer_l[l, zb]
                    end
                    SAtransform!(ksp)
                    SItransform!(ksp)

                    i_flat = (r-1)*jDim*kDim + (l-1)*kDim + 1
                    i_flat_end = i_flat + kDim - 1
                    if dr == 0
                        copyto!(view(physical, i_flat:i_flat_end, v, 1), ksp.uMish)
                        SIxtransform(ksp, ksp.uMish)
                        copyto!(view(physical, i_flat:i_flat_end, v, 6), ksp.uMish)
                        SIxxtransform(ksp, ksp.uMish)
                        copyto!(view(physical, i_flat:i_flat_end, v, 7), ksp.uMish)

                        @inbounds for zb in 1:b_kDim
                            ksp.b[zb] = splineBuffer_l_1st[l, zb]
                        end
                        SAtransform!(ksp)
                        SItransform!(ksp)
                        copyto!(view(physical, i_flat:i_flat_end, v, 4), ksp.uMish)

                        @inbounds for zb in 1:b_kDim
                            ksp.b[zb] = splineBuffer_l_2nd[l, zb]
                        end
                        SAtransform!(ksp)
                        SItransform!(ksp)
                        copyto!(view(physical, i_flat:i_flat_end, v, 5), ksp.uMish)
                    elseif dr == 1
                        copyto!(view(physical, i_flat:i_flat_end, v, 2), ksp.uMish)
                    else
                        copyto!(view(physical, i_flat:i_flat_end, v, 3), ksp.uMish)
                    end
                end
            end
        end
    end
    return physical
end

function _tileTransform_chunked!(tile::_3DCartesianRRR, physical::Array{real},
                                 spectral::Array{real}, nchunks::Int)
    nvars = length(tile.params.vars)
    nch = clamp(nchunks, 1, max(nvars, 1))
    if nch == 1
        _rrr_tile_vars!(tile, physical, spectral, 1:nvars, _scratch(tile))
    else
        pool = _tile_scratch_pool(tile, nch)
        Threads.@threads :dynamic for c in 1:nch
            _rrr_tile_vars!(tile, physical, spectral, _chunk_range(nvars, nch, c), pool[c])
        end
    end
    return physical
end


# ════════════════════════════════════════════════════════════════════════════
# Multi-Dimensional Tiling
# ════════════════════════════════════════════════════════════════════════════
#
# Extends tiling to Cartesian Spline×Spline (RR) and Spline×Spline×Spline
# (RRR) grids where multiple dimensions can be partitioned simultaneously.
#
# The spectral array for a 2D Spline×Spline grid is laid out as:
#   flat_index = (j_mode - 1) * b_iDim + i_mode
# A multi-dim tile covers a contiguous i-mode range [siL_i, siR_i] for every
# j-mode block it owns [sjL_j, sjR_j].  Face halos (3 modes wide) exist on
# every tiled-dimension boundary; corner halos (3×3, 3×3×3) arise where two
# or three tiled dimensions meet.
#
# CONCURRENCY note: The same RACE-1/RACE-3 warnings from 1D tiling apply.
# Halo zones in multi-dim extend along dimension borders AND dimension corners.
# ════════════════════════════════════════════════════════════════════════════

# ────────────────────────────────────────────────────────────────────────────
# Internal helper: split a spline domain into n_tiles sub-domains (by cells)
#
# Returns: (nc_vec, xMins, xMaxs, siL_vec)
#   nc_vec  — number of cells per tile
#   xMins   — physical left boundary of each tile
#   xMaxs   — physical right boundary of each tile
#   siL_vec — 1-based spectral index (within whole patch) for each tile
# ────────────────────────────────────────────────────────────────────────────
function _split_cells_1d(xMin::Float64, xMax::Float64, nc_total::Int64,
                           n_tiles::Int64, min_cells::Int64=3)
    if nc_total / n_tiles < min_cells
        throw(DomainError(n_tiles,
            "Too many tiles: need at least $min_cells cells per tile (have $nc_total cells)"))
    end
    DX = (xMax - xMin) / nc_total
    q, r = divrem(nc_total, n_tiles)
    nc   = [i <= r ? q+1 : q for i in 1:n_tiles]

    xMins = zeros(Float64, n_tiles)
    xMaxs = zeros(Float64, n_tiles)
    siL   = ones(Int64, n_tiles)

    xMins[1] = xMin
    xMaxs[1] = nc[1] * DX + xMins[1]
    for idx in 2:n_tiles-1
        xMins[idx] = xMaxs[idx-1]
        xMaxs[idx] = nc[idx] * DX + xMins[idx]
        siL[idx]   = siL[idx-1] + nc[idx-1]
    end
    if n_tiles > 1
        xMins[n_tiles] = xMaxs[n_tiles-1]
        xMaxs[n_tiles] = xMax
        siL[n_tiles]   = siL[n_tiles-1] + nc[n_tiles-1]
        nc[n_tiles]    = nc_total - siL[n_tiles] + 1
    end
    return nc, xMins, xMaxs, siL
end

# ────────────────────────────────────────────────────────────────────────────
# calcTileSizes — 2D Cartesian Spline×Spline (RR)  [NamedTuple overload]
# ────────────────────────────────────────────────────────────────────────────

"""
    calcTileSizes(patch::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, <:SplineBasisArray, NoBasisArray},
                  tile_spec::NamedTuple) -> Vector{SpringsteelGrid}

Multi-dimensional tile decomposition for a 2-D Cartesian Spline×Spline grid (RR or
Spline2D).  Returns a flat `Vector` of `ni × nj` tile sub-grids.

`tile_spec` is a `NamedTuple` with optional keys `:i` (number of i-tiles, default 1)
and `:j` (number of j-tiles, default 1).  The resulting tiles are ordered with j
varying fastest: `tiles[(ti-1)*nj + tj]` corresponds to i-strip `ti`, j-strip `tj`.

Each tile is a fully-initialised `SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, <:SplineBasisArray, NoBasisArray}` spanning the sub-domain
`[iMin_ti, iMax_ti] × [jMin_tj, jMax_tj]`.

# Splitting strategy
Both i and j dimensions are split by cell count (`nc ≥ 3` per tile).  The i-direction
spectral index (`spectralIndexL`) for each tile records its position within the patch
i-spectral array; j-tiles have independent j-spectral layouts within each tile.

# Throws
- `DomainError` if any tile would have fewer than 3 cells in any tiled dimension.

# See also
[`calcTileSizes(::SpringsteelGrid, ::Int64)`](@ref),
[`calcPatchMap_multidim`](@ref), [`calcHaloMap_multidim`](@ref)
"""
function calcTileSizes(patch::_2DCartesianRR, tile_spec::NamedTuple)
    ni = get(tile_spec, :i, 1)
    nj = get(tile_spec, :j, 1)

    if ni == 1 && nj == 1
        return [patch]
    end
    if nj == 1
        return calcTileSizes(patch, ni)   # delegate to 1D Cartesian
    end

    nc_i_total = patch.params.num_cells
    nc_j_total = patch.params.b_jDim - 3

    # ── i-direction splitting (by gridpoints, matching 1D Cartesian logic) ─
    # Minimum is 3 cells = 9 gridpoints; split gridpoints then back-convert.
    i_gpts = patch.params.iDim
    if i_gpts / ni < 9.0
        throw(DomainError(ni,
            "Too many i-tiles for this grid (need ≥ 9 i-gridpoints per tile)"))
    end
    DX_cell = (patch.params.iMax - patch.params.iMin) / nc_i_total
    qi, ri   = divrem(i_gpts, ni)
    i_sizes  = [k <= ri ? qi+1 : qi for k in 1:ni]   # gridpoints per i-tile

    iMins  = zeros(Float64, ni)
    iMaxs  = zeros(Float64, ni)
    nc_i   = zeros(Int64, ni)
    siL_i  = ones(Int64, ni)

    iMins[1] = patch.params.iMin
    nc_i[1]  = Int64(ceil(i_sizes[1] / patch.params.mubar))
    iMaxs[1] = nc_i[1] * DX_cell + iMins[1]
    for idx in 2:ni-1
        iMins[idx] = iMaxs[idx-1]
        nc_i[idx]  = Int64(ceil(i_sizes[idx] / patch.params.mubar))
        iMaxs[idx] = nc_i[idx] * DX_cell + iMins[idx]
        siL_i[idx] = siL_i[idx-1] + nc_i[idx-1]
    end
    if ni > 1
        iMins[ni] = iMaxs[ni-1]
        iMaxs[ni] = patch.params.iMax
        siL_i[ni] = siL_i[ni-1] + nc_i[ni-1]
        nc_i[ni]  = nc_i_total - siL_i[ni] + 1
    end

    # ── j-direction splitting (by cell count) ─────────────────────────────
    nc_j_vec, jMins, jMaxs, _ = _split_cells_1d(
        patch.params.jMin, patch.params.jMax, nc_j_total, nj, 3)

    # ── Build Cartesian-product tile array ─────────────────────────────────
    tiles = Vector{typeof(patch)}(undef, ni * nj)
    t = 1
    for ti in 1:ni
        for tj in 1:nj
            tile_gp = SpringsteelGridParameters(
                geometry       = "RR",
                iMin           = iMins[ti],
                iMax           = iMaxs[ti],
                num_cells      = nc_i[ti],
                jMin           = jMins[tj],
                jMax           = jMaxs[tj],
                num_cells_j    = nc_j_vec[tj],
                l_q            = patch.params.l_q,
                BCL            = patch.params.BCL,
                BCR            = patch.params.BCR,
                BCU            = patch.params.BCU,
                BCD            = patch.params.BCD,
                vars           = patch.params.vars,
                fourier_filter = patch.params.fourier_filter,
                chebyshev_filter = patch.params.chebyshev_filter,
                spline_filter  = patch.params.spline_filter,
                positivity     = patch.params.positivity,
                mubar          = patch.params.mubar,
                quadrature     = patch.params.quadrature,
                spectralIndexL = siL_i[ti],
                tile_num       = t,
                i_weight       = patch.params.i_weight)
            tiles[t] = createGrid(tile_gp)
            t += 1
        end
    end
    return tiles
end

# ────────────────────────────────────────────────────────────────────────────
# calcTileSizes — 3D Cartesian Spline×Spline×Spline (RRR)  [NamedTuple overload]
# ────────────────────────────────────────────────────────────────────────────

"""
    calcTileSizes(patch::SpringsteelGrid{CartesianGeometry, <:SplineBasisArray, <:SplineBasisArray, <:SplineBasisArray},
                  tile_spec::NamedTuple) -> Vector{SpringsteelGrid}

Multi-dimensional tile decomposition for a 3-D Cartesian Spline×Spline×Spline grid (RRR).
Returns a flat `Vector` of `ni × nj × nk` tile sub-grids.

`tile_spec` accepts optional keys `:i`, `:j`, `:k` (default 1 each).  Tiles are ordered
with k varying fastest: `tiles[(ti-1)*nj*nk + (tj-1)*nk + tk]`.

# Throws
- `DomainError` if any tile would have fewer than 3 cells in any tiled dimension.

# See also
[`calcTileSizes(::_2DCartesianRR, ::NamedTuple)`](@ref)
"""
function calcTileSizes(patch::_3DCartesianRRR, tile_spec::NamedTuple)
    ni = get(tile_spec, :i, 1)
    nj = get(tile_spec, :j, 1)
    nk = get(tile_spec, :k, 1)

    if ni == 1 && nj == 1 && nk == 1
        return [patch]
    end
    if nj == 1 && nk == 1
        return calcTileSizes(patch, ni)   # delegate to 1D Cartesian
    end

    nc_i_total = patch.params.num_cells
    nc_j_total = patch.params.b_jDim - 3
    nc_k_total = patch.params.b_kDim - 3

    # ── i-direction splitting ───────────────────────────────────────────────
    i_gpts = patch.params.iDim
    if i_gpts / ni < 9.0
        throw(DomainError(ni,
            "Too many i-tiles for this grid (need ≥ 9 i-gridpoints per tile)"))
    end
    DX_cell   = (patch.params.iMax - patch.params.iMin) / nc_i_total
    qi, ri    = divrem(i_gpts, ni)
    i_sizes   = [k <= ri ? qi+1 : qi for k in 1:ni]

    iMins  = zeros(Float64, ni)
    iMaxs  = zeros(Float64, ni)
    nc_i   = zeros(Int64, ni)
    siL_i  = ones(Int64, ni)

    iMins[1] = patch.params.iMin
    nc_i[1]  = Int64(ceil(i_sizes[1] / patch.params.mubar))
    iMaxs[1] = nc_i[1] * DX_cell + iMins[1]
    for idx in 2:ni-1
        iMins[idx] = iMaxs[idx-1]
        nc_i[idx]  = Int64(ceil(i_sizes[idx] / patch.params.mubar))
        iMaxs[idx] = nc_i[idx] * DX_cell + iMins[idx]
        siL_i[idx] = siL_i[idx-1] + nc_i[idx-1]
    end
    if ni > 1
        iMins[ni] = iMaxs[ni-1]
        iMaxs[ni] = patch.params.iMax
        siL_i[ni] = siL_i[ni-1] + nc_i[ni-1]
        nc_i[ni]  = nc_i_total - siL_i[ni] + 1
    end

    # ── j-direction splitting ───────────────────────────────────────────────
    nc_j_vec, jMins, jMaxs, _ = _split_cells_1d(
        patch.params.jMin, patch.params.jMax, nc_j_total, nj, 3)

    # ── k-direction splitting ───────────────────────────────────────────────
    nc_k_vec, kMins, kMaxs, _ = _split_cells_1d(
        patch.params.kMin, patch.params.kMax, nc_k_total, nk, 3)

    # ── Build Cartesian-product tile array ─────────────────────────────────
    tiles = Vector{typeof(patch)}(undef, ni * nj * nk)
    t = 1
    for ti in 1:ni
        for tj in 1:nj
            for tk in 1:nk
                tile_gp = SpringsteelGridParameters(
                    geometry       = "RRR",
                    iMin           = iMins[ti],
                    iMax           = iMaxs[ti],
                    num_cells      = nc_i[ti],
                    jMin           = jMins[tj],
                    jMax           = jMaxs[tj],
                    num_cells_j    = nc_j_vec[tj],
                    kMin           = kMins[tk],
                    kMax           = kMaxs[tk],
                    num_cells_k    = nc_k_vec[tk],
                    l_q            = patch.params.l_q,
                    BCL            = patch.params.BCL,
                    BCR            = patch.params.BCR,
                    BCU            = patch.params.BCU,
                    BCD            = patch.params.BCD,
                    BCB            = patch.params.BCB,
                    BCT            = patch.params.BCT,
                    vars           = patch.params.vars,
                    fourier_filter = patch.params.fourier_filter,
                    chebyshev_filter = patch.params.chebyshev_filter,
                    spline_filter  = patch.params.spline_filter,
                    positivity     = patch.params.positivity,
                    mubar          = patch.params.mubar,
                    quadrature     = patch.params.quadrature,
                    spectralIndexL = siL_i[ti],
                    tile_num       = t,
                    i_weight       = patch.params.i_weight)
                tiles[t] = createGrid(tile_gp)
                t += 1
            end
        end
    end
    return tiles
end

# ────────────────────────────────────────────────────────────────────────────
# calcTileSizes — generic NamedTuple fallback
# ────────────────────────────────────────────────────────────────────────────

"""
    calcTileSizes(patch::SpringsteelGrid{G, <:SplineBasisArray, J, K}, tile_spec::NamedTuple) -> Vector{SpringsteelGrid}

Generic NamedTuple dispatch for grids whose i-dimension uses a Spline basis.

For grids where only the i-dimension is tiled (`tile_spec = (i=N,)`) this delegates to
the existing 1-D [`calcTileSizes`](@ref) overload.  If `:j` or `:k` counts exceed 1, but
the corresponding basis is not a `SplineBasisArray`, a `DomainError` is thrown — tiling
requires a Spline basis in the tiled dimension.

This is the entry point for calls such as `calcTileSizes(rl_patch, (i=4,))` (single
i-strip tiling via NamedTuple) or `calcTileSizes(rl_patch, (i=2, j=2))` (error: j is
Fourier, not Spline).

# Throws
- `DomainError` if `:j > 1` and `J` is not `SplineBasisArray`, or `:k > 1` and `K` is
  not `SplineBasisArray`.
"""
function calcTileSizes(patch::SpringsteelGrid{G, <:SplineBasisArray, J, K},
                        tile_spec::NamedTuple) where {G, J, K}
    ni = get(tile_spec, :i, 1)
    nj = get(tile_spec, :j, 1)
    nk = get(tile_spec, :k, 1)

    # Validate: can only tile a dimension that uses the Spline basis
    if nj > 1 && !(J <: SplineBasisArray)
        throw(DomainError(nj,
            "Cannot tile j-dimension: j-basis is $(J), not SplineBasisArray"))
    end
    if nk > 1 && !(K <: SplineBasisArray)
        throw(DomainError(nk,
            "Cannot tile k-dimension: k-basis is $(K), not SplineBasisArray"))
    end

    # Delegate i-only tiling to the existing Int64 dispatch
    return calcTileSizes(patch, ni)
end

# ────────────────────────────────────────────────────────────────────────────
# calcPatchMap_multidim
# ────────────────────────────────────────────────────────────────────────────

"""
    calcPatchMap_multidim(patch::SpringsteelGrid, tile::SpringsteelGrid) -> SparseMatrixCSC

Compute a `SparseMatrixCSC` marking the non-halo (interior) spectral rows of `patch`
that belong exclusively to `tile` in a multi-dimensional tiling context.

For a 2-D Cartesian Spline×Spline grid the spectral array is laid out as
`spectral[(j_mode - 1) * b_iDim + i_mode, v]`.  The interior i-mode range for the
tile is `[siL, siR - 3]` (excludes the 3-mode halo on the right boundary), and the
interior j-mode range is `[1, tile.params.b_jDim - 3]` within the tile's own spectral
array.  This function marks the corresponding rows in the **patch** spectral array.

The returned sparse matrix has shape `(size(patch.spectral, 1), length(patch.params.vars))`
with nonzero value 1.0 at each (row, var) that is exclusively owned by this tile.

For a 1-D (non-multi-dim) tile, this reduces to the same result as [`calcPatchMap`](@ref).

See also: [`calcHaloMap_multidim`](@ref), [`calcPatchMap`](@ref)
"""
function calcPatchMap_multidim(patch::SpringsteelGrid, tile::SpringsteelGrid)
    patch_rows = size(patch.spectral, 1)
    nvars      = size(patch.spectral, 2)
    pmap = spzeros(Float64, patch_rows, nvars)

    siL   = tile.params.spectralIndexL
    b_iDim_patch = patch.params.b_iDim
    b_jDim_tile  = tile.params.b_jDim   # 0 for 1D grids

    if b_jDim_tile == 0 || b_jDim_tile == 1
        # 1D case: fall through to row-based inner region
        siR_inner = tile.params.spectralIndexR - 3
        for v in 1:nvars
            for row in siL:siR_inner
                pmap[row, v] = 1.0
            end
        end
        return pmap
    end

    # 2D+ case: mark (j_block, i_range) pairs in patchSpectral
    # tile's inner i-range in patch coordinates: siL .. spectralIndexR - 3
    siR_inner    = tile.params.spectralIndexR - 3
    b_jDim_inner = b_jDim_tile - 3   # j inner modes (excl. 3-mode j halo)

    for jt in 1:b_jDim_inner
        # j-mode jt in the tile maps to j-mode jt in the patch for the
        # tile's j sub-domain (the tile has its own j spectral array).
        # Flat row in patch: (jt-1)*b_iDim_patch + siL .. siR_inner
        jt_offset = (jt - 1) * b_iDim_patch
        for v in 1:nvars
            for row in siL:siR_inner
                patch_row = jt_offset + row
                if 1 <= patch_row <= patch_rows
                    pmap[patch_row, v] = 1.0
                end
            end
        end
    end
    return pmap
end

# ────────────────────────────────────────────────────────────────────────────
# calcHaloMap_multidim
# ────────────────────────────────────────────────────────────────────────────

"""
    calcHaloMap_multidim(patch::SpringsteelGrid, tile_L::SpringsteelGrid, tile_R::SpringsteelGrid) -> SparseMatrixCSC

Compute the **face halo** `SparseMatrixCSC` between two adjacent tiles that share an
i-direction boundary in a multi-dimensional tiling context.

The halo region consists of the 3 i-spectral modes at the right boundary of `tile_L`
(indices `spectralIndexR - 2 : spectralIndexR` in patch coordinates) for all j-mode
blocks owned by `tile_L`.

The returned sparse matrix has shape `(size(patch.spectral, 1), length(patch.params.vars))`
with nonzero value 1.0 at each halo (row, var) entry.

Corner halos (where two or three tiled dimensions overlap) require calling this function
per face and intersecting the results — or using dedicated corner-halo logic for
performance.  See Developer Notes §12 (Multi-Dimensional Tiling) for the full multi-dim halo design.

# Arguments
- `patch`: Full-domain patch grid (provides spectral layout)
- `tile_L`: Left tile (halo is on its right i-boundary)
- `tile_R`: Right tile (not used directly; present for API symmetry with 1-D version)

See also: [`calcPatchMap_multidim`](@ref), [`calcHaloMap`](@ref)
"""
function calcHaloMap_multidim(patch::SpringsteelGrid, tile_L::SpringsteelGrid,
                                tile_R::SpringsteelGrid)
    patch_rows   = size(patch.spectral, 1)
    nvars        = size(patch.spectral, 2)
    hmap         = spzeros(Float64, patch_rows, nvars)

    biL          = tile_L.params.spectralIndexR - 2
    biR          = tile_L.params.spectralIndexR
    b_iDim_patch = patch.params.b_iDim
    b_jDim_tile  = tile_L.params.b_jDim

    if b_jDim_tile == 0 || b_jDim_tile == 1
        # 1D case: 3 contiguous halo rows
        for v in 1:nvars
            for row in biL:biR
                if 1 <= row <= patch_rows
                    hmap[row, v] = 1.0
                end
            end
        end
        return hmap
    end

    # 2D+ case: halo extends across all j-mode blocks of tile_L
    for jt in 1:b_jDim_tile
        jt_offset = (jt - 1) * b_iDim_patch
        for v in 1:nvars
            for row in biL:biR
                patch_row = jt_offset + row
                if 1 <= patch_row <= patch_rows
                    hmap[patch_row, v] = 1.0
                end
            end
        end
    end
    return hmap
end

# ════════════════════════════════════════════════════════════════════════════
# 3-argument splineTransform!  (multi-tile B → A)
#
# The 2-argument splineTransform!(sharedSpectral, tile) applies the TILE's
# SA matrix to convert B-coefficients → A-coefficients.  This is correct
# only when tile = patch (single-tile mode), because the tile's SA matrix
# does not match the patch-level B-coefficients in the shared spectral.
#
# These 3-argument methods use the PATCH's SA matrix on the full shared
# spectral, then extract the tile's portion of A-coefficients.  This is the
# correct approach for multi-tile distributed workflows where the tiles
# are subdomains of the patch.
#
# After this call, tile.spectral contains valid A-coefficients for
# tileTransform!.  patch.spectral is used as a scratch buffer.
# ════════════════════════════════════════════════════════════════════════════

"""
    splineTransform!(sharedSpectral, patch, tile) -> Nothing

Multi-tile variant: apply the SA transform using `patch`'s splines on the
full `sharedSpectral`, then extract the tile's portion of A-coefficients into
`tile.spectral`.

Use this form in distributed workflows where `tile` is a subdomain of `patch`.
The 2-argument form `splineTransform!(sharedSpectral, tile)` remains valid for
single-tile (tile = patch) scenarios.

# Arguments
- `sharedSpectral::SharedArray{Float64}`: patch-sized shared spectral (B-coefficients).
- `patch`: full-domain grid whose `ibasis.data` splines provide the SA matrix.
- `tile`: tile grid whose `spectral` array receives the extracted A-coefficients.

See also: [`tileTransform!`](@ref)
"""
function splineTransform!(sharedSpectral::SharedArray{real},
                            patch::_1DCartesianGrid,
                            tile::_1DCartesianGrid)
    siL    = tile.params.spectralIndexL
    b_iDim = tile.params.b_iDim

    for v in 1:length(tile.params.vars)
        patch.spectral[:, v] .= SAtransform(patch.ibasis.data[1, v],
                                             view(sharedSpectral, :, v))
        tile.spectral[1:b_iDim, v] .= patch.spectral[siL:siL+b_iDim-1, v]
    end
    return nothing
end

function splineTransform!(sharedSpectral::SharedArray{real},
                            patch::_RLGrid,
                            tile::_RLGrid)
    b_iDim_tile  = tile.params.b_iDim
    b_iDim_patch = patch.params.b_iDim
    siL          = tile.params.spectralIndexL
    kDim         = tile.params.iDim + tile.params.patchOffsetL
    nvars        = length(tile.params.vars)

    # Multi-patch coupling: the reused splines (k0/real/imag) are shared across
    # wavenumbers, so the coupled border coefficients must be reloaded from the
    # per-wavenumber registry before EVERY SAtransform, exactly as the non-tiled
    # gridTransform does — otherwise every k >= 1 solve reuses whatever ahat the
    # last apply_interface_payload! left behind.
    borders = _slot_borders(patch)

    for v in 1:nvars
        M = _slot_border(borders, v)
        # k = 0 block
        _load_slot_ahat!(patch.ibasis.data[1, v], M, 0)
        patch.spectral[1:b_iDim_patch, v] .=
            SAtransform(patch.ibasis.data[1, v],
                        view(sharedSpectral, 1:b_iDim_patch, v))
        tile.spectral[1:b_iDim_tile, v] .=
            patch.spectral[siL:siL+b_iDim_tile-1, v]

        # k >= 1: real and imaginary blocks
        for k in 1:kDim
            p = k * 2

            # Real part
            pp1 = (p - 1) * b_iDim_patch + 1
            tp1 = (p - 1) * b_iDim_tile + 1
            _load_slot_ahat!(_wn_spline(patch.ibasis, 2, v, k), M, p)
            patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                SAtransform(_wn_spline(patch.ibasis, 2, v, k),
                            view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
            tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]

            # Imaginary part
            pp1 = p * b_iDim_patch + 1
            tp1 = p * b_iDim_tile + 1
            _load_slot_ahat!(_wn_spline(patch.ibasis, 3, v, k), M, p + 1)
            patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                SAtransform(_wn_spline(patch.ibasis, 3, v, k),
                            view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
            tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]
        end
    end
    return nothing
end

function splineTransform!(sharedSpectral::SharedArray{real},
                            patch::_SLGrid,
                            tile::_SLGrid)
    b_iDim_tile  = tile.params.b_iDim
    b_iDim_patch = patch.params.b_iDim
    siL          = tile.params.spectralIndexL
    kDim         = tile.params.iDim + tile.params.patchOffsetL
    nvars        = length(tile.params.vars)

    # Each wavenumber's coupled border, as in the RL method above.
    borders = _slot_borders(patch)

    for v in 1:nvars
        M = _slot_border(borders, v)
        _load_slot_ahat!(patch.ibasis.data[1, v], M, 0)
        patch.spectral[1:b_iDim_patch, v] .=
            SAtransform(patch.ibasis.data[1, v],
                        view(sharedSpectral, 1:b_iDim_patch, v))
        tile.spectral[1:b_iDim_tile, v] .=
            patch.spectral[siL:siL+b_iDim_tile-1, v]

        for k in 1:kDim
            p = k * 2

            pp1 = (p - 1) * b_iDim_patch + 1
            tp1 = (p - 1) * b_iDim_tile + 1
            _load_slot_ahat!(patch.ibasis.data[2, v], M, p)
            patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                SAtransform(patch.ibasis.data[2, v],
                            view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
            tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]

            pp1 = p * b_iDim_patch + 1
            tp1 = p * b_iDim_tile + 1
            _load_slot_ahat!(patch.ibasis.data[3, v], M, p + 1)
            patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                SAtransform(patch.ibasis.data[3, v],
                            view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
            tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]
        end
    end
    return nothing
end

function splineTransform!(sharedSpectral::SharedArray{real},
                            patch::_RLZGrid,
                            tile::_RLZGrid)
    b_iDim_tile  = tile.params.b_iDim
    b_iDim_patch = patch.params.b_iDim
    siL          = tile.params.spectralIndexL
    b_kDim       = tile.params.b_kDim
    kDim_wn      = tile.params.iDim + tile.params.patchOffsetL
    nvars        = length(tile.params.vars)
    # Sub-blocks are aligned by wavenumber, but an inner tile carries FEWER
    # wavenumbers than the patch (kDim_wn follows the tile's outermost ring), so
    # the z-level strides differ between the tile and patch layouts.
    patch_kDim   = patch.params.iDim + patch.params.patchOffsetL
    nblocks      = 1 + kDim_wn * 2
    nblocks_p    = 1 + patch_kDim * 2

    # Each wavenumber's coupled border on every vertical level, counted in the PATCH's slots
    # (see the RLR method).
    borders = _slot_borders(patch)
    slots_per_z = 1 + 2 * patch_kDim

    for v in 1:nvars
        M = _slot_border(borders, v)
        for z_b in 1:b_kDim
            # z-level base indices (tile-local and patch-level)
            tr_base = (z_b - 1) * b_iDim_tile * nblocks
            pr_base = (z_b - 1) * b_iDim_patch * nblocks_p
            z_slot_base = (z_b - 1) * slots_per_z

            # k = 0 block
            pr1 = pr_base + 1
            tr1 = tr_base + 1
            _load_slot_ahat!(patch.ibasis.data[1, v], M, z_slot_base + 0)
            patch.spectral[pr1:pr1+b_iDim_patch-1, v] .=
                SAtransform(patch.ibasis.data[1, v],
                            view(sharedSpectral, pr1:pr1+b_iDim_patch-1, v))
            tile.spectral[tr1:tr1+b_iDim_tile-1, v] .=
                patch.spectral[pr1+siL-1:pr1+siL+b_iDim_tile-2, v]

            # k >= 1: real and imaginary
            for k in 1:kDim_wn
                p = (k - 1) * 2

                # Real part
                pp1 = pr_base + b_iDim_patch + p * b_iDim_patch + 1
                tp1 = tr_base + b_iDim_tile + p * b_iDim_tile + 1
                _load_slot_ahat!(_wn_spline(patch.ibasis, 2, v, k), M, z_slot_base + 1 + p)
                patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                    SAtransform(_wn_spline(patch.ibasis, 2, v, k),
                                view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
                tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                    patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]

                # Imaginary part
                pp1 = pp1 + b_iDim_patch
                tp1 = tp1 + b_iDim_tile
                _load_slot_ahat!(_wn_spline(patch.ibasis, 3, v, k), M, z_slot_base + 2 + p)
                patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                    SAtransform(_wn_spline(patch.ibasis, 3, v, k),
                                view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
                tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                    patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]
            end
        end
    end
    return nothing
end

function splineTransform!(sharedSpectral::SharedArray{real},
                            patch::_RLRGrid,
                            tile::_RLRGrid)
    # Same per-z_b block layout as the RLZ method above (k = 0 block, then
    # real/imag pairs per wavenumber), with the spline vertical's b_kDim blocks.
    b_iDim_tile  = tile.params.b_iDim
    b_iDim_patch = patch.params.b_iDim
    siL          = tile.params.spectralIndexL
    b_kDim       = tile.params.b_kDim
    kDim_wn      = tile.params.iDim + tile.params.patchOffsetL
    nvars        = length(tile.params.vars)
    patch_kDim   = patch.params.iDim + patch.params.patchOffsetL
    nblocks      = 1 + kDim_wn * 2
    nblocks_p    = 1 + patch_kDim * 2

    # Multi-patch coupling: the reused splines are shared across (z_b, k)
    # blocks, so the coupled R3X border coefficients must be reloaded from the
    # per-wavenumber registry before EVERY SAtransform, exactly as
    # gridTransform(_RLRGrid) does (slots z_slot_base + 0 / 1+p / 2+p) —
    # otherwise a nested patch's coupled borders are silently ignored (the RL
    # tiled-transform bug reincarnated on RLR).
    borders = _slot_borders(patch)
    slots_per_z = 1 + 2 * patch_kDim

    for v in 1:nvars
        M = _slot_border(borders, v)
        for z_b in 1:b_kDim
            # z-level base indices (tile-local and patch-level)
            tr_base = (z_b - 1) * b_iDim_tile * nblocks
            pr_base = (z_b - 1) * b_iDim_patch * nblocks_p
            z_slot_base = (z_b - 1) * slots_per_z

            # k = 0 block
            pr1 = pr_base + 1
            tr1 = tr_base + 1
            _load_slot_ahat!(patch.ibasis.data[1, v], M, z_slot_base + 0)
            patch.spectral[pr1:pr1+b_iDim_patch-1, v] .=
                SAtransform(patch.ibasis.data[1, v],
                            view(sharedSpectral, pr1:pr1+b_iDim_patch-1, v))
            tile.spectral[tr1:tr1+b_iDim_tile-1, v] .=
                patch.spectral[pr1+siL-1:pr1+siL+b_iDim_tile-2, v]

            # k >= 1: real and imaginary
            for k in 1:kDim_wn
                p = (k - 1) * 2

                # Real part
                pp1 = pr_base + b_iDim_patch + p * b_iDim_patch + 1
                tp1 = tr_base + b_iDim_tile + p * b_iDim_tile + 1
                _load_slot_ahat!(_wn_spline(patch.ibasis, 2, v, k), M, z_slot_base + 1 + p)
                patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                    SAtransform(_wn_spline(patch.ibasis, 2, v, k),
                                view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
                tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                    patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]

                # Imaginary part
                pp1 = pp1 + b_iDim_patch
                tp1 = tp1 + b_iDim_tile
                _load_slot_ahat!(_wn_spline(patch.ibasis, 3, v, k), M, z_slot_base + 2 + p)
                patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                    SAtransform(_wn_spline(patch.ibasis, 3, v, k),
                                view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
                tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                    patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]
            end
        end
    end
    return nothing
end

function splineTransform!(sharedSpectral::SharedArray{real},
                            patch::_SLZGrid,
                            tile::_SLZGrid)
    b_iDim_tile  = tile.params.b_iDim
    b_iDim_patch = patch.params.b_iDim
    siL          = tile.params.spectralIndexL
    b_kDim       = tile.params.b_kDim
    kDim_wn      = tile.params.iDim + tile.params.patchOffsetL
    nvars        = length(tile.params.vars)
    patch_kDim   = patch.params.iDim + patch.params.patchOffsetL
    nblocks      = 1 + kDim_wn * 2
    nblocks_p    = 1 + patch_kDim * 2

    # Each wavenumber's coupled border on every vertical level, counted in the PATCH's slots
    # (see the RLR method).
    borders = _slot_borders(patch)
    slots_per_z = 1 + 2 * patch_kDim

    for v in 1:nvars
        M = _slot_border(borders, v)
        for z_b in 1:b_kDim
            tr_base = (z_b - 1) * b_iDim_tile * nblocks
            pr_base = (z_b - 1) * b_iDim_patch * nblocks_p
            z_slot_base = (z_b - 1) * slots_per_z

            pr1 = pr_base + 1
            tr1 = tr_base + 1
            _load_slot_ahat!(patch.ibasis.data[1, v], M, z_slot_base + 0)
            patch.spectral[pr1:pr1+b_iDim_patch-1, v] .=
                SAtransform(patch.ibasis.data[1, v],
                            view(sharedSpectral, pr1:pr1+b_iDim_patch-1, v))
            tile.spectral[tr1:tr1+b_iDim_tile-1, v] .=
                patch.spectral[pr1+siL-1:pr1+siL+b_iDim_tile-2, v]

            for k in 1:kDim_wn
                p = (k - 1) * 2

                pp1 = pr_base + b_iDim_patch + p * b_iDim_patch + 1
                tp1 = tr_base + b_iDim_tile + p * b_iDim_tile + 1
                _load_slot_ahat!(patch.ibasis.data[2, v], M, z_slot_base + 1 + p)
                patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                    SAtransform(patch.ibasis.data[2, v],
                                view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
                tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                    patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]

                pp1 = pp1 + b_iDim_patch
                tp1 = tp1 + b_iDim_tile
                _load_slot_ahat!(patch.ibasis.data[3, v], M, z_slot_base + 2 + p)
                patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                    SAtransform(patch.ibasis.data[3, v],
                                view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
                tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                    patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]
            end
        end
    end
    return nothing
end

function splineTransform!(sharedSpectral::SharedArray{real},
                            patch::_SLRGrid,
                            tile::_SLRGrid)
    # Same per-z_b block layout as the RLR method (k = 0 block, then real/imag
    # pairs per wavenumber), with the spline vertical's b_kDim blocks.
    b_iDim_tile  = tile.params.b_iDim
    b_iDim_patch = patch.params.b_iDim
    siL          = tile.params.spectralIndexL
    b_kDim       = tile.params.b_kDim
    kDim_wn      = tile.params.iDim + tile.params.patchOffsetL
    nvars        = length(tile.params.vars)
    patch_kDim   = patch.params.iDim + patch.params.patchOffsetL
    nblocks      = 1 + kDim_wn * 2
    nblocks_p    = 1 + patch_kDim * 2

    # Each wavenumber's coupled border on every vertical level, counted in the PATCH's slots
    # (see the RLR method).
    borders = _slot_borders(patch)
    slots_per_z = 1 + 2 * patch_kDim

    for v in 1:nvars
        M = _slot_border(borders, v)
        for z_b in 1:b_kDim
            # z-level base indices (tile-local and patch-level)
            tr_base = (z_b - 1) * b_iDim_tile * nblocks
            pr_base = (z_b - 1) * b_iDim_patch * nblocks_p
            z_slot_base = (z_b - 1) * slots_per_z

            # k = 0 block
            pr1 = pr_base + 1
            tr1 = tr_base + 1
            _load_slot_ahat!(patch.ibasis.data[1, v], M, z_slot_base + 0)
            patch.spectral[pr1:pr1+b_iDim_patch-1, v] .=
                SAtransform(patch.ibasis.data[1, v],
                            view(sharedSpectral, pr1:pr1+b_iDim_patch-1, v))
            tile.spectral[tr1:tr1+b_iDim_tile-1, v] .=
                patch.spectral[pr1+siL-1:pr1+siL+b_iDim_tile-2, v]

            # k >= 1: real and imaginary
            for k in 1:kDim_wn
                p = (k - 1) * 2

                # Real part
                pp1 = pr_base + b_iDim_patch + p * b_iDim_patch + 1
                tp1 = tr_base + b_iDim_tile + p * b_iDim_tile + 1
                _load_slot_ahat!(patch.ibasis.data[2, v], M, z_slot_base + 1 + p)
                patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                    SAtransform(patch.ibasis.data[2, v],
                                view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
                tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                    patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]

                # Imaginary part
                pp1 = pp1 + b_iDim_patch
                tp1 = tp1 + b_iDim_tile
                _load_slot_ahat!(patch.ibasis.data[3, v], M, z_slot_base + 2 + p)
                patch.spectral[pp1:pp1+b_iDim_patch-1, v] .=
                    SAtransform(patch.ibasis.data[3, v],
                                view(sharedSpectral, pp1:pp1+b_iDim_patch-1, v))
                tile.spectral[tp1:tp1+b_iDim_tile-1, v] .=
                    patch.spectral[pp1+siL-1:pp1+siL+b_iDim_tile-2, v]
            end
        end
    end
    return nothing
end
