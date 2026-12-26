# ────────────────────────────────────────────────────────────────────────────
# Grid relocation for cylindrical (RL, RLZ, RLR) grids
# ────────────────────────────────────────────────────────────────────────────
#
# Reprojects spectral data to a new coordinate center. For RL/RLZ/RLR grids,
# this means shifting the axis of the polar/cylindrical coordinate system
# and re-evaluating all fields on the new grid.
#
# Must be included AFTER interpolation.jl (uses evaluate_unstructured).

const _RL_Grid  = SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:NoBasisArray}
const _RLZ_Grid_Reloc = SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:ChebyshevBasisArray}
const _RLR_Grid_Reloc = SpringsteelGrid{CylindricalGeometry, <:SplineBasisArray, <:FourierBasisArray, <:SplineBasisArray}

# objectid(grid) => centre, for grids that have been moved. `save_grid` stores it.
const _GRID_CENTER_REGISTRY = _GridRegistry{Tuple{Float64, Float64}}()

"""
    grid_center(grid) -> Tuple{Float64, Float64}

Return the current center `(x, y)` of a cylindrical grid in Cartesian
coordinates, relative to its construction origin.

Defaults to `(0.0, 0.0)` for grids that have never been relocated.
Updated automatically by `relocate_grid!`, and kept by [`save_grid`](@ref) /
[`load_grid`](@ref) (files of Springsteel 1.5.0 and earlier do not hold it and
load with `(0.0, 0.0)`).
"""
function grid_center(grid::Union{_RL_Grid, _RLZ_Grid_Reloc, _RLR_Grid_Reloc})
    return get(_GRID_CENTER_REGISTRY, objectid(grid), (0.0, 0.0))
end

"""
    grid_center(mg::SpringsteelMultiGrid) -> Tuple{Float64, Float64}

Return the cumulative center shift of the multigrid's first patch.
"""
function grid_center end

"""
    relocate_grid(grid, new_center; boundary=:azimuthal_mean, out_of_bounds=:nan, taper_width=0)

Return a new grid with spectral/physical data reprojected to `new_center`.

Implemented for the cylindrical grids `RL`, `RLZ` and `RLR`. The shift is
horizontal: on `RLZ` and `RLR` every vertical level is read at the same shifted
column, so the vertical structure (and the vertical BCs and filter, applied by
the grid's own transform) carries through unchanged.

`new_center` is `(Δx, Δy)` — the displacement of the new center relative to
the current center in Cartesian coordinates. The new grid's coordinate system
has its origin at the shifted center.

# Boundary strategies for OOB points (where mapped radius exceeds `iMax`):
- `:nan` — fill with NaN
- `:nearest` — clamp source radius to `iMax`
- `:azimuthal_mean` — use only the `k=0` (azimuthal mean) coefficient
- `:bc_respecting` — extrapolate using the grid's radial BCs

# Returns
A new `SpringsteelGrid` with relocated spectral and physical data.

See also: [`relocate_grid!`](@ref)
"""
function relocate_grid(grid::_RL_Grid,
                       new_center::NTuple{2, Float64};
                       boundary::Symbol = :azimuthal_mean,
                       out_of_bounds = :nan,
                       taper_width::Int = 0)
    if boundary == :bc_respecting
        new_grid = createGrid(grid.params)
        _relocate_core!(new_grid, grid, new_center; boundary=boundary,
                        out_of_bounds=out_of_bounds, taper_width=taper_width)
        return new_grid
    end
    new_grid = createGrid(grid.params)
    _relocate_rl_fast!(new_grid, grid, new_center; boundary=boundary, taper_width=taper_width)
    return new_grid
end

function relocate_grid(grid::Union{_RLZ_Grid_Reloc, _RLR_Grid_Reloc},
                       new_center::NTuple{2, Float64};
                       boundary::Symbol = :azimuthal_mean,
                       out_of_bounds = :nan,
                       taper_width::Int = 0)
    new_grid = createGrid(grid.params)
    if boundary == :bc_respecting
        _relocate_core!(new_grid, grid, new_center; boundary=boundary,
                        out_of_bounds=out_of_bounds, taper_width=taper_width)
    else
        _relocate_fast!(new_grid, grid, new_center; boundary=boundary, taper_width=taper_width)
    end
    return new_grid
end

"""
    relocate_grid!(grid, new_center; boundary=:azimuthal_mean, out_of_bounds=:nan, taper_width=0)

Relocate `grid` in place by reprojecting its spectral/physical data to `new_center`.
Implemented for `RL`, `RLZ` and `RLR` grids and for multigrids of them (see
[`relocate_grid`](@ref) for the arguments).

The grid's `.spectral` and `.physical` arrays are overwritten. The source data
is snapshot before evaluation, so in-place operation is safe.

Returns the modified `grid`.

See also: [`relocate_grid`](@ref)
"""
function relocate_grid!(grid::_RL_Grid,
                        new_center::NTuple{2, Float64};
                        boundary::Symbol = :azimuthal_mean,
                        out_of_bounds = :nan,
                        taper_width::Int = 0)
    if boundary == :bc_respecting
        _relocate_core!(grid, grid, new_center; boundary=boundary,
                        out_of_bounds=out_of_bounds, taper_width=taper_width)
    else
        _relocate_rl_fast!(grid, grid, new_center; boundary=boundary, taper_width=taper_width)
    end
    _update_grid_center!(grid, new_center)
    return grid
end

function relocate_grid!(grid::Union{_RLZ_Grid_Reloc, _RLR_Grid_Reloc},
                        new_center::NTuple{2, Float64};
                        boundary::Symbol = :azimuthal_mean,
                        out_of_bounds = :nan,
                        taper_width::Int = 0)
    if boundary == :bc_respecting
        _relocate_core!(grid, grid, new_center; boundary=boundary,
                        out_of_bounds=out_of_bounds, taper_width=taper_width)
    else
        _relocate_fast!(grid, grid, new_center; boundary=boundary, taper_width=taper_width)
    end
    _update_grid_center!(grid, new_center)
    return grid
end

function _update_grid_center!(grid::SpringsteelGrid, shift::NTuple{2, Float64})
    old = grid_center(grid)
    _GRID_CENTER_REGISTRY[objectid(grid)] = (old[1] + shift[1], old[2] + shift[2])
    return nothing
end

function relocate_grid(grid::SpringsteelGrid, new_center::NTuple{2, Float64}; kwargs...)
    throw(ArgumentError("relocate_grid is only implemented for RL, RLZ and RLR grids, got $(typeof(grid))"))
end

function relocate_grid!(grid::SpringsteelGrid, new_center::NTuple{2, Float64}; kwargs...)
    throw(ArgumentError("relocate_grid! is only implemented for RL, RLZ and RLR grids, got $(typeof(grid))"))
end

# ── Fast per-radius relocation for RL grids ────────────────────────────────

function _relocate_rl_fast!(target::_RL_Grid, source::_RL_Grid,
                            new_center::NTuple{2, Float64};
                            boundary::Symbol, taper_width::Int)
    if boundary ∉ (:nan, :nearest, :azimuthal_mean)
        throw(ArgumentError("Unknown boundary strategy: $boundary. " *
            "Fast path supports :nan, :nearest, :azimuthal_mean."))
    end
    Δx, Δy = new_center
    gp = source.params
    b_iDim = gp.b_iDim
    iDim = gp.iDim
    kDim = iDim + gp.patchOffsetL

    spectral_copy = copy(source.spectral)
    eval_grid = _make_eval_grid(source, spectral_copy)
    try

        n_kslots = 1 + 2 * kDim
        dr = (gp.iMax - gp.iMin) / gp.num_cells
        taper_r_start = taper_width > 0 ? gp.iMax - taper_width * dr : gp.iMax

        max_lpoints = _cyl_max_ring_points(gp)
        r_src = Vector{Float64}(undef, max_lpoints)
        λ_src = Vector{Float64}(undef, max_lpoints)
        oob   = falses(max_lpoints)
        ak    = zeros(Float64, max_lpoints, n_kslots)

        for vname in sort(collect(keys(gp.vars)))
            sv = gp.vars[vname]
            a_cache = _get_ahat_cache_rl(eval_grid, sv)
            sp0 = eval_grid.ibasis.data[1, sv]

            flat = 0
            for r in 1:iDim
                lpoints = target.jbasis.data[r, 1].params.yDim
                r_mish = target.ibasis.data[1, 1].mishPoints[r]

                fill!(oob, false)

                for l in 1:lpoints
                    λ_new = target.jbasis.data[r, 1].mishPoints[l]
                    x_old = r_mish * cos(λ_new) + Δx
                    y_old = r_mish * sin(λ_new) + Δy
                    r_old = sqrt(x_old^2 + y_old^2)
                    λ_old = atan(y_old, x_old)

                    if r_old > gp.iMax || r_old < gp.iMin
                        oob[l] = true
                        r_src[l] = clamp(r_old, gp.iMin + 1e-10, gp.iMax - 1e-10)
                    else
                        r_src[l] = r_old
                    end
                    λ_src[l] = λ_old
                end

                for col in 1:n_kslots
                    for row in 1:lpoints
                        ak[row, col] = 0.0
                    end
                end

                n_ib = 0
                for l in 1:lpoints
                    if !oob[l]; n_ib += 1; end
                end

                if n_ib == lpoints
                    r_view = view(r_src, 1:lpoints)
                    for slot in 1:n_kslots
                        CubicBSpline.SItransform(sp0.params, view(a_cache, :, slot),
                                                 r_view, view(ak, 1:lpoints, slot))
                    end
                elseif n_ib > 0
                    for slot in 1:n_kslots
                        for l in 1:lpoints
                            if !oob[l]
                                ak[l, slot] = CubicBSpline.SItransform(
                                    sp0.params, view(a_cache, :, slot), r_src[l], 0)
                            end
                        end
                    end
                end

                # FFTW halfcomplex convention: the sine slot holds MINUS the sine
                # amplitude, so the synthesis is a0 + Σ 2(aR cos kλ − aI sin kλ), as in
                # _eval_unstructured_rl and evaluate_grid_points. The former `+ sin`
                # evaluated the source at (x, −y).
                for l in 1:lpoints
                    idx = flat + l
                    if oob[l]
                        if boundary == :nan
                            target.physical[idx, sv, 1] = NaN
                        elseif boundary == :azimuthal_mean
                            r_eval = r_src[l]
                            target.physical[idx, sv, 1] = CubicBSpline.SItransform(
                                sp0.params, view(a_cache, :, 1), r_eval, 0)
                        elseif boundary == :nearest
                            for slot in 1:n_kslots
                                ak[l, slot] = CubicBSpline.SItransform(
                                    sp0.params, view(a_cache, :, slot), r_src[l], 0)
                            end
                            f = ak[l, 1]
                            λ = λ_src[l]
                            for k in 1:kDim
                                f += 2.0 * (ak[l, 2k] * cos(k * λ) - ak[l, 2k + 1] * sin(k * λ))
                            end
                            target.physical[idx, sv, 1] = f
                        end
                    else
                        f = ak[l, 1]
                        λ = λ_src[l]
                        for k in 1:kDim
                            f += 2.0 * (ak[l, 2k] * cos(k * λ) - ak[l, 2k + 1] * sin(k * λ))
                        end
                        target.physical[idx, sv, 1] = f

                        if taper_width > 0 && r_src[l] > taper_r_start
                            w = 0.5 * (1.0 + cos(π * (r_src[l] - taper_r_start) / (gp.iMax - taper_r_start)))
                            azm_val = CubicBSpline.SItransform(
                                sp0.params, view(a_cache, :, 1), r_src[l], 0)
                            target.physical[idx, sv, 1] = w * f + (1.0 - w) * azm_val
                        end
                    end
                end

                flat += lpoints
            end

            for d in 2:size(target.physical, 3)
                target.physical[:, sv, d] .= NaN
            end
        end
    finally
        _release_eval_grid!(eval_grid)
    end

    spectralTransform!(target)
    gridTransform!(target)
    return target
end

# ── Fast per-radius relocation for RLZ grids ──────────────────────────────

function _relocate_rlz_fast!(target::_RLZ_Grid_Reloc, source::_RLZ_Grid_Reloc,
                              new_center::NTuple{2, Float64};
                              boundary::Symbol, taper_width::Int)
    if boundary ∉ (:nan, :nearest, :azimuthal_mean)
        throw(ArgumentError("Unknown boundary strategy: $boundary. " *
            "Fast path supports :nan, :nearest, :azimuthal_mean."))
    end
    Δx, Δy = new_center
    gp = source.params
    b_iDim = gp.b_iDim
    iDim = gp.iDim
    kDim_wn = iDim + gp.patchOffsetL
    b_kDim = gp.b_kDim
    kDim_z = gp.kDim

    spectral_copy = copy(source.spectral)
    eval_grid = _make_eval_grid(source, spectral_copy)
    try

        n_kslots = 1 + 2 * kDim_wn
        dr = (gp.iMax - gp.iMin) / gp.num_cells
        taper_r_start = taper_width > 0 ? gp.iMax - taper_width * dr : gp.iMax

        max_lpoints = _cyl_max_ring_points(gp)
        r_src = Vector{Float64}(undef, max_lpoints)
        λ_src = Vector{Float64}(undef, max_lpoints)
        oob   = falses(max_lpoints)
        ak    = zeros(Float64, max_lpoints, b_kDim, n_kslots)
        fourier_vals = zeros(Float64, max_lpoints, b_kDim)
        cheb_out = zeros(Float64, kDim_z)

        z_pts = target.kbasis.data[1].mishPoints
        cheb_col = eval_grid.kbasis.data[1]

        for vname in sort(collect(keys(gp.vars)))
            sv = gp.vars[vname]
            a_cache = _get_ahat_cache_rlz(eval_grid, sv)
            sp0 = eval_grid.ibasis.data[1, sv]
            cheb_col_v = eval_grid.kbasis.data[sv]

            flat = 0
            for r in 1:iDim
                lpoints = target.jbasis.data[r, 1].params.yDim
                r_mish = target.ibasis.data[1, 1].mishPoints[r]

                fill!(oob, false)
                for l in 1:lpoints
                    λ_new = target.jbasis.data[r, 1].mishPoints[l]
                    x_old = r_mish * cos(λ_new) + Δx
                    y_old = r_mish * sin(λ_new) + Δy
                    r_old = sqrt(x_old^2 + y_old^2)
                    r_src[l] = r_old
                    λ_src[l] = atan(y_old, x_old)
                    if r_old > gp.iMax || r_old < gp.iMin
                        oob[l] = true
                        r_src[l] = clamp(r_old, gp.iMin + 1e-10, gp.iMax - 1e-10)
                    end
                end

                for z_b in 1:b_kDim
                    for slot in 1:n_kslots
                        for l in 1:lpoints; ak[l, z_b, slot] = 0.0; end
                    end
                end

                # Out-of-bounds points carry the clamped source radius, at which
                # `:azimuthal_mean` (k = 0) and `:nearest` (all k) read the source, as
                # in _relocate_rl_fast!. Only `:nan` can skip them.
                n_ib = count(l -> !oob[l], 1:lpoints)
                if n_ib == lpoints || boundary != :nan
                    r_view = view(r_src, 1:lpoints)
                    for z_b in 1:b_kDim
                        stripe_offset = (z_b - 1) * n_kslots
                        for slot in 1:n_kslots
                            CubicBSpline.SItransform(sp0.params,
                                view(a_cache, :, stripe_offset + slot),
                                r_view, view(ak, 1:lpoints, z_b, slot))
                        end
                    end
                elseif n_ib > 0
                    for z_b in 1:b_kDim
                        stripe_offset = (z_b - 1) * n_kslots
                        for slot in 1:n_kslots
                            for l in 1:lpoints
                                if !oob[l]
                                    ak[l, z_b, slot] = CubicBSpline.SItransform(
                                        sp0.params, view(a_cache, :, stripe_offset + slot),
                                        r_src[l], 0)
                                end
                            end
                        end
                    end
                end

                for l in 1:lpoints
                    for z_b in 1:b_kDim
                        fourier_vals[l, z_b] = 0.0
                    end
                end

                for l in 1:lpoints
                    if oob[l] && boundary == :nan
                        for z in 1:kDim_z
                            target.physical[flat + (l-1)*kDim_z + z, sv, 1] = NaN
                        end
                        continue
                    end

                    λ = λ_src[l]
                    # FFTW halfcomplex: the sine slot holds MINUS the sine amplitude
                    # (see _relocate_rl_fast!), so the synthesis subtracts the sine term.
                    for z_b in 1:b_kDim
                        if oob[l] && boundary == :azimuthal_mean
                            fourier_vals[l, z_b] = ak[l, z_b, 1]
                        else
                            val = ak[l, z_b, 1]
                            for k in 1:kDim_wn
                                val += 2.0 * (ak[l, z_b, 2k] * cos(k * λ) -
                                              ak[l, z_b, 2k + 1] * sin(k * λ))
                            end
                            fourier_vals[l, z_b] = val
                        end
                    end

                    for z_b in 1:b_kDim
                        cheb_col_v.b[z_b] = fourier_vals[l, z_b]
                    end
                    CAtransform!(cheb_col_v)

                    for z in 1:kDim_z
                        target.physical[flat + (l-1)*kDim_z + z, sv, 1] =
                            _cheb_eval_single(cheb_col_v, z_pts[z])
                    end

                    if taper_width > 0 && !oob[l] && r_src[l] > taper_r_start
                        w = 0.5 * (1.0 + cos(π * (r_src[l] - taper_r_start) / (gp.iMax - taper_r_start)))
                        for z_b in 1:b_kDim
                            cheb_col_v.b[z_b] = ak[l, z_b, 1]
                        end
                        CAtransform!(cheb_col_v)
                        for z in 1:kDim_z
                            azm_val = _cheb_eval_single(cheb_col_v, z_pts[z])
                            idx = flat + (l-1)*kDim_z + z
                            target.physical[idx, sv, 1] =
                                w * target.physical[idx, sv, 1] + (1.0 - w) * azm_val
                        end
                    end
                end

                flat += lpoints * kDim_z
            end

            for d in 2:size(target.physical, 3)
                target.physical[:, sv, d] .= NaN
            end
        end
    finally
        _release_eval_grid!(eval_grid)
    end

    spectralTransform!(target)
    gridTransform!(target)
    return target
end

# ── Fast per-radius relocation for RLR grids ──────────────────────────────
#
# The RLZ path with a cubic B-spline vertical: at each target point the Fourier
# sum of the source's radial splines gives the vertical B-coefficients of the
# source column (the spectral layout is z-major × wavenumber-interleaved, as on
# RLZ), SAtransform! applies the vertical BCs and filter, and the column is read
# at the vertical mish points from the spline's tabulated weights. Ring point
# counts and azimuths are read from the target's ring objects.
#
# Cost: radial splines O(N_h · b_kDim · (1 + 2K)) evaluations, batched per ring;
# per horizontal point a Fourier sum O(b_kDim · K), one banded vertical solve
# O(b_kDim) and one mish evaluation O(kDim) (two of each inside a taper).
# N_h horizontal points, K = iDim + patchOffsetL wavenumber slots. Scratch is
# allocated once per call; there is no per-point allocation.

_relocate_fast!(target::_RLZ_Grid_Reloc, source::_RLZ_Grid_Reloc, new_center; kw...) =
    _relocate_rlz_fast!(target, source, new_center; kw...)
_relocate_fast!(target::_RLR_Grid_Reloc, source::_RLR_Grid_Reloc, new_center; kw...) =
    _relocate_rlr_fast!(target, source, new_center; kw...)

function _relocate_rlr_fast!(target::_RLR_Grid_Reloc, source::_RLR_Grid_Reloc,
                              new_center::NTuple{2, Float64};
                              boundary::Symbol, taper_width::Int)
    if boundary ∉ (:nan, :nearest, :azimuthal_mean)
        throw(ArgumentError("Unknown boundary strategy: $boundary. " *
            "Fast path supports :nan, :nearest, :azimuthal_mean."))
    end
    Δx, Δy = new_center
    gp = source.params
    iDim = gp.iDim
    kDim_wn = iDim + gp.patchOffsetL
    b_kDim = gp.b_kDim
    kDim_z = gp.kDim

    spectral_copy = copy(source.spectral)
    eval_grid = _make_eval_grid(source, spectral_copy)
    try

        n_kslots = 1 + 2 * kDim_wn
        dr = (gp.iMax - gp.iMin) / gp.num_cells
        taper_r_start = taper_width > 0 ? gp.iMax - taper_width * dr : gp.iMax

        max_lpoints = maximum(target.jbasis.data[r, 1].params.yDim for r in 1:iDim)
        r_src = Vector{Float64}(undef, max_lpoints)
        λ_src = Vector{Float64}(undef, max_lpoints)
        oob   = falses(max_lpoints)
        ak    = zeros(Float64, max_lpoints, b_kDim, n_kslots)
        azm   = zeros(Float64, kDim_z)
        cs    = zeros(Float64, kDim_wn)
        sn    = zeros(Float64, kDim_wn)

        r_mish = target.ibasis.data[1, 1].mishPoints
        rings = [target.jbasis.data[r, 1] for r in 1:iDim]
        for vname in sort(collect(keys(gp.vars)))
            sv = gp.vars[vname]
            a_cache = _get_ahat_cache_rlz(eval_grid, sv)
            sp0 = eval_grid.ibasis.data[1, sv]
            kspl = eval_grid.kbasis.data[sv]
            length(kspl.uMish) == kDim_z || throw(DimensionMismatch(
                "RLR vertical spline has $(length(kspl.uMish)) mish points, kDim = $kDim_z"))
            # function barrier: the basis containers are abstractly typed
            _relocate_rlr_var!(target.physical, sv, rings, r_mish, sp0.params, a_cache, kspl,
                               Δx, Δy, gp.iMin, gp.iMax, kDim_wn, b_kDim, kDim_z, boundary,
                               taper_width, taper_r_start, r_src, λ_src, oob, ak, azm, cs, sn)
        end
    finally
        _release_eval_grid!(eval_grid)
    end

    spectralTransform!(target)
    gridTransform!(target)
    return target
end

function _relocate_rlr_var!(phys, sv, rings, r_mish, sp_params, a_cache, kspl,
                            Δx, Δy, iMin, iMax, kDim_wn, b_kDim, kDim_z, boundary,
                            taper_width, taper_r_start, r_src, λ_src, oob, ak, azm, cs, sn)
    n_kslots = 1 + 2 * kDim_wn
    flat = 0
    for r in eachindex(rings)
        ring = rings[r]
        lpoints = ring.params.yDim
        rm = r_mish[r]

        fill!(oob, false)
        for l in 1:lpoints
            λ_new = ring.mishPoints[l]
            x_old = rm * cos(λ_new) + Δx
            y_old = rm * sin(λ_new) + Δy
            r_old = sqrt(x_old^2 + y_old^2)
            r_src[l] = r_old
            λ_src[l] = atan(y_old, x_old)
            if r_old > iMax || r_old < iMin
                oob[l] = true
                r_src[l] = clamp(r_old, iMin + 1e-10, iMax - 1e-10)
            end
        end

        # Every point is evaluated at its (clamped) source radius; `:nan`
        # discards the out-of-bounds ones below.
        r_view = view(r_src, 1:lpoints)
        for z_b in 1:b_kDim
            stripe_offset = (z_b - 1) * n_kslots
            for slot in 1:n_kslots
                CubicBSpline.SItransform(sp_params,
                    view(a_cache, :, stripe_offset + slot),
                    r_view, view(ak, 1:lpoints, z_b, slot))
            end
        end

        for l in 1:lpoints
            base = flat + (l - 1) * kDim_z
            if oob[l] && boundary == :nan
                for z in 1:kDim_z
                    phys[base + z, sv, 1] = NaN
                end
                continue
            end

            # FFTW halfcomplex: the sine slot holds MINUS the sine amplitude
            # (see _relocate_rl_fast!), so the synthesis subtracts the sine term.
            λ = λ_src[l]
            mean_only = oob[l] && boundary == :azimuthal_mean
            if !mean_only
                for k in 1:kDim_wn
                    cs[k], sn[k] = cos(k * λ), sin(k * λ)
                end
            end
            for z_b in 1:b_kDim
                val = ak[l, z_b, 1]
                if !mean_only
                    for k in 1:kDim_wn
                        val += 2.0 * (ak[l, z_b, 2k] * cs[k] - ak[l, z_b, 2k + 1] * sn[k])
                    end
                end
                kspl.b[z_b] = val
            end
            SAtransform!(kspl)
            SItransform!(kspl)
            for z in 1:kDim_z
                phys[base + z, sv, 1] = kspl.uMish[z]
            end

            if taper_width > 0 && !oob[l] && r_src[l] > taper_r_start
                w = 0.5 * (1.0 + cos(π * (r_src[l] - taper_r_start) / (iMax - taper_r_start)))
                for z_b in 1:b_kDim
                    kspl.b[z_b] = ak[l, z_b, 1]
                end
                SAtransform!(kspl)
                SItransform!(kspl)
                copyto!(azm, kspl.uMish)
                for z in 1:kDim_z
                    idx = base + z
                    phys[idx, sv, 1] =
                        w * phys[idx, sv, 1] + (1.0 - w) * azm[z]
                end
            end
        end

        flat += lpoints * kDim_z
    end

    for d in 2:size(phys, 3)
        phys[:, sv, d] .= NaN
    end
    return phys
end

# Value at `z` of a vertical column whose B-coefficients are in `col.b`
# (Chebyshev on RLZ, cubic B-spline on RLR).
function _vertical_value!(col::Chebyshev.Chebyshev1D, z::Float64)
    CAtransform!(col)
    return _cheb_eval_single(col, z)
end
function _vertical_value!(col::CubicBSpline.Spline1D, z::Float64)
    SAtransform!(col)
    return CubicBSpline.SItransform(col.params, col.a, z, 0)
end

# ── Core relocation (naive fallback) ──────────────────────────────────────

function _relocate_core!(target::SpringsteelGrid, source::SpringsteelGrid,
                         new_center::NTuple{2, Float64};
                         boundary::Symbol, out_of_bounds, taper_width::Int = 0)
    if boundary ∉ (:nan, :nearest, :azimuthal_mean, :bc_respecting)
        throw(ArgumentError("Unknown boundary strategy: $boundary. " *
            "Must be :nan, :nearest, :azimuthal_mean, or :bc_respecting."))
    end

    Δx, Δy = new_center
    gp = source.params

    spectral_copy = copy(source.spectral)

    pts = getGridpoints(target)
    nphys = size(pts, 1)
    nvars = length(gp.vars)
    is_3d = !(target.kbasis isa NoBasisArray)

    ndims_grid = is_3d ? 3 : 2
    src_pts = zeros(Float64, nphys, ndims_grid)

    oob_mask = falses(nphys)
    r_old_arr = zeros(Float64, nphys)

    for i in 1:nphys
        r_new = pts[i, 1]
        λ_new = pts[i, 2]

        x_old = r_new * cos(λ_new) + Δx
        y_old = r_new * sin(λ_new) + Δy
        r_old = sqrt(x_old^2 + y_old^2)
        λ_old = atan(y_old, x_old)

        r_old_arr[i] = r_old

        if r_old > gp.iMax || r_old < gp.iMin
            oob_mask[i] = true
            if boundary == :nearest
                r_old = clamp(r_old, gp.iMin, gp.iMax)
            end
        end

        src_pts[i, 1] = r_old
        src_pts[i, 2] = λ_old
        if is_3d
            src_pts[i, 3] = pts[i, 3]
        end
    end

    taper_r_start = gp.iMax
    if taper_width > 0
        dr = (gp.iMax - gp.iMin) / gp.num_cells
        taper_r_start = gp.iMax - taper_width * dr
    end

    source_eval = _make_eval_grid(source, spectral_copy)
    try

        ib_mask = .!oob_mask
        any_ib = any(ib_mask)

        for vname in sort(collect(keys(gp.vars)))
            sv = gp.vars[vname]

            if any_ib
                ib_idx = findall(ib_mask)
                pts_ib = src_pts[ib_idx, :]
                vals_ib = evaluate_unstructured(source_eval, pts_ib;
                                                vars=[vname], out_of_bounds=:nan)
                for (k, idx) in enumerate(ib_idx)
                    target.physical[idx, sv, 1] = vals_ib[k, sv]
                end
            end

            if any(oob_mask)
                _fill_oob!(target, source_eval, spectral_copy, sv, gp,
                           pts, src_pts, oob_mask, boundary, out_of_bounds, is_3d)
            end

            if taper_width > 0 && boundary ∈ (:azimuthal_mean, :nearest)
                _apply_taper!(target, source_eval, spectral_copy, sv, gp,
                              pts, r_old_arr, taper_r_start, is_3d)
            end

            for d in 2:size(target.physical, 3)
                target.physical[:, sv, d] .= NaN
            end
        end
    finally
        _release_eval_grid!(source_eval)
    end

    spectralTransform!(target)
    gridTransform!(target)

    return target
end

# The evaluation grid: a fresh grid on the source's parameters holding a snapshot of its
# spectral data, so that the source (which may also be the target) can be overwritten while
# it is read, and the source's own splines are left alone.
#
# A patch that receives border data from a parent (an R3X child after update_interface! /
# multiGridTransform!) carries its per-slot coupled-border `ahat` in the wavenumber registry,
# keyed by `objectid(grid)`; `gridTransform!` and `_get_ahat_cache_rl`/`_rlz` restore it before
# every solve on the reused radial splines. A fresh grid has no entry, so without a copy its
# borders would be read as zero. The source's entry is copied (deep) under the evaluation
# grid's id; the source's entry is never touched. `_release_eval_grid!` removes the copy and
# the evaluation grid's ahat-cache entries, so neither outlives the relocation (an `objectid`
# can be reused once the evaluation grid is collected). Uncoupled sources have no entry and
# nothing is copied. Every caller releases the evaluation grid in a `finally`.
function _make_eval_grid(source::SpringsteelGrid, spectral_copy::Matrix{Float64})
    eval_grid = createGrid(source.params)
    eval_grid.spectral .= spectral_copy
    entry = get(_WN_AHAT_REGISTRY, objectid(source), nothing)
    if entry !== nothing
        _WN_AHAT_REGISTRY[objectid(eval_grid)] = deepcopy(entry)
    end
    return eval_grid
end

function _release_eval_grid!(eval_grid::SpringsteelGrid)
    _clear_wavenumber_ahat!(eval_grid)
    id = objectid(eval_grid)
    lock(_AHAT_CACHE_LOCK) do
        for sv in values(eval_grid.params.vars)
            delete!(_AHAT_CACHE, (id, sv))
        end
    end
    return nothing
end


function _fill_oob!(target, source_eval, spectral_copy, sv, gp,
                    pts, src_pts, oob_mask, boundary, out_of_bounds, is_3d)
    oob_idx = findall(oob_mask)

    if boundary == :nan
        for idx in oob_idx
            target.physical[idx, sv, 1] = NaN
        end

    elseif boundary == :nearest
        pts_nearest = src_pts[oob_idx, :]
        for (k, idx) in enumerate(oob_idx)
            pts_nearest[k, 1] = clamp(pts_nearest[k, 1], gp.iMin + 1e-10, gp.iMax - 1e-10)
        end
        vname = nothing
        for (name, vidx) in gp.vars
            if vidx == sv; vname = name; break; end
        end
        vals = evaluate_unstructured(source_eval, pts_nearest;
                                     vars=[vname], out_of_bounds=:nan)
        for (k, idx) in enumerate(oob_idx)
            target.physical[idx, sv, 1] = vals[k, sv]
        end

    elseif boundary == :azimuthal_mean
        _fill_oob_azimuthal_mean!(target, source_eval, spectral_copy, sv, gp,
                                  pts, oob_idx, is_3d)

    elseif boundary == :bc_respecting
        _fill_oob_bc_respecting!(target, source_eval, sv, gp, pts, src_pts, oob_idx, is_3d)

    else
        throw(ArgumentError("Unknown boundary strategy: $boundary"))
    end
end

function _fill_oob_azimuthal_mean!(target, source_eval, spectral_copy, sv, gp,
                                    pts, oob_idx, is_3d)
    b_iDim = gp.b_iDim

    # The k = 0 spline is reused for every vertical stripe: restore each stripe's
    # coupled-border ahat from the registry before its solve (a no-op without one).
    M = _wavenumber_ahat_matrix(source_eval, sv)
    sp0 = source_eval.ibasis.data[1, sv]
    sp0.b .= view(spectral_copy, 1:b_iDim, sv)
    _load_slot_ahat!(sp0, M, 0)
    SAtransform!(sp0)

    if !is_3d
        for idx in oob_idx
            r_new = pts[idx, 1]
            r_eval = clamp(r_new, gp.iMin + 1e-10, gp.iMax - 1e-10)
            target.physical[idx, sv, 1] = CubicBSpline.SItransform(
                sp0.params, sp0.a, r_eval, 0)
        end
    else
        b_kDim = gp.b_kDim
        kDim_wn = gp.iDim + gp.patchOffsetL
        cheb_col = source_eval.kbasis.data[sv]

        for idx in oob_idx
            r_new = pts[idx, 1]
            z = pts[idx, 3]
            r_eval = clamp(r_new, gp.iMin + 1e-10, gp.iMax - 1e-10)

            for z_b in 1:b_kDim
                r1_base = (z_b - 1) * b_iDim * (1 + kDim_wn * 2) + 1
                r2_base = r1_base + b_iDim - 1
                sp0.b .= view(spectral_copy, r1_base:r2_base, sv)
                _load_slot_ahat!(sp0, M, (z_b - 1) * (1 + 2 * kDim_wn))
                SAtransform!(sp0)
                cheb_col.b[z_b] = CubicBSpline.SItransform(
                    sp0.params, sp0.a, r_eval, 0)
            end

            target.physical[idx, sv, 1] = _vertical_value!(cheb_col, z)
        end
    end
end

function _apply_taper!(target, source_eval, spectral_copy, sv, gp,
                       pts, r_old_arr, taper_r_start, is_3d)
    b_iDim = gp.b_iDim
    taper_r_end = gp.iMax

    sp0 = source_eval.ibasis.data[1, sv]
    M = _wavenumber_ahat_matrix(source_eval, sv)   # per-stripe border ahat, or nothing

    for i in 1:size(pts, 1)
        r_old = r_old_arr[i]
        if r_old < taper_r_start || r_old > taper_r_end
            continue
        end

        w = 0.5 * (1.0 + cos(π * (r_old - taper_r_start) / (taper_r_end - taper_r_start)))

        r_eval = clamp(r_old, gp.iMin + 1e-10, gp.iMax - 1e-10)

        if !is_3d
            sp0.b .= view(spectral_copy, 1:b_iDim, sv)
            _load_slot_ahat!(sp0, M, 0)
            SAtransform!(sp0)
            azm_val = CubicBSpline.SItransform(sp0.params, sp0.a, r_eval, 0)
        else
            b_kDim = gp.b_kDim
            kDim_wn = gp.iDim + gp.patchOffsetL
            cheb_col = source_eval.kbasis.data[sv]
            for z_b in 1:b_kDim
                r1_base = (z_b - 1) * b_iDim * (1 + kDim_wn * 2) + 1
                r2_base = r1_base + b_iDim - 1
                sp0.b .= view(spectral_copy, r1_base:r2_base, sv)
                _load_slot_ahat!(sp0, M, (z_b - 1) * (1 + 2 * kDim_wn))
                SAtransform!(sp0)
                cheb_col.b[z_b] = CubicBSpline.SItransform(sp0.params, sp0.a, r_eval, 0)
            end
            azm_val = _vertical_value!(cheb_col, pts[i, 3])
        end

        full_val = target.physical[i, sv, 1]
        target.physical[i, sv, 1] = w * full_val + (1.0 - w) * azm_val
    end
end

function _fill_oob_bc_respecting!(target, source_eval, sv, gp, pts, src_pts, oob_idx, is_3d)
    vname = nothing
    for (name, vidx) in gp.vars
        if vidx == sv; vname = name; break; end
    end

    bcl_dict = get(gp.BCL, vname, get(gp.BCL, "default", CubicBSpline.R0))
    bcr_dict = get(gp.BCR, vname, get(gp.BCR, "default", CubicBSpline.R0))

    if bcr_dict == CubicBSpline.R0
        throw(ArgumentError(
            "boundary=:bc_respecting requires non-R0 (non-free) outer radial BC. " *
            "Got BCR=$bcr_dict for variable '$vname'. " *
            "Use boundary=:azimuthal_mean or :nearest instead."))
    end

    pts_boundary = copy(src_pts[oob_idx, :])
    for k in 1:length(oob_idx)
        pts_boundary[k, 1] = clamp(pts_boundary[k, 1], gp.iMin + 1e-10, gp.iMax - 1e-10)
    end
    vals = evaluate_unstructured(source_eval, pts_boundary;
                                 vars=[vname], out_of_bounds=:nan)
    for (k, idx) in enumerate(oob_idx)
        target.physical[idx, sv, 1] = vals[k, sv]
    end
end
