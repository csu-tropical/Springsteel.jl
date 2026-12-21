# ────────────────────────────────────────────────────────────────────────────
# Multi-patch grid connections via R3X coupling
# ────────────────────────────────────────────────────────────────────────────


"""
    COUPLING_MATRIX_2X

Exact 3×3 coupling matrix for 2:1 coarse-to-fine B-spline basis conversion.

Maps three primary (coarse) nodal amplitudes `[A_{outer}, A_{interface}, A_{inner}]`
to three secondary (fine) border coefficients `[a_{border-1}, a_{border}, a_{border+1}]`
at a patch interface where the fine grid cell width is exactly half the coarse.

The matrix arises from cubic B-spline basis evaluation at staggered node positions:
- `a_{border}` and `A_{interface}` are collocated at the interface point
- `a_{border±1}` sit at half-cell offsets relative to the coarse grid

No approximation — the values are exact for cubic B-splines with 2x refinement.
"""
const COUPLING_MATRIX_2X = [0.5   0.5   0.0;
                            0.125 0.75  0.125;
                            0.0   0.5   0.5]

"""
    COUPLING_MATRIX_1X

Identity 3×3 coupling matrix for 1:1 same-resolution B-spline basis conversion.

Used for domain decomposition where adjacent patches have the same cell width.
The border coefficients are copied directly without transformation.
"""
const COUPLING_MATRIX_1X = Float64[1 0 0; 0 1 0; 0 0 1]

"""
    _build_coupling_matrix(primary_DX, secondary_DX) -> Matrix{Float64}

Return the 3×3 coupling matrix for the given cell-width ratio.
Supports 1:1 (identity) and 2:1 (coarse-to-fine) ratios.
Throws an error for unsupported ratios.
"""
function _build_coupling_matrix(primary_DX::Float64, secondary_DX::Float64)
    ratio = primary_DX / secondary_DX
    tol = 1e-12 * max(primary_DX, secondary_DX)
    if abs(ratio - 1.0) < tol
        return copy(COUPLING_MATRIX_1X)
    elseif abs(ratio - 2.0) < tol
        return copy(COUPLING_MATRIX_2X)
    else
        throw(ArgumentError(
            "Only 1:1 and 2:1 coarse-to-fine ratios are supported, got $(ratio):1"))
    end
end

# ────────────────────────────────────────────────────────────────────────────
# Spline-coupling scheme trait
# ────────────────────────────────────────────────────────────────────────────

"""
    _is_reused_spline_grid(grid) -> Bool

Return `true` if the grid reuses spline objects across wavenumbers.
RL, RLZ, SL, SLZ grids have only 3 ibasis splines (k=0, k-real, k-imag)
shared across all wavenumbers, unlike R/RR/RRR which have dedicated splines
per spectral mode.
"""
function _is_reused_spline_grid(grid::SpringsteelGrid)
    return (grid.jbasis isa FourierBasisArray) && (grid.ibasis isa SplineBasisArray)
end

"""
    _spline_coupling_scheme(grid::SpringsteelGrid) -> Symbol

Return the spline-coupling scheme used by `gridTransform!` and
`update_interface!`:

- `:per_mode`   — dedicated splines per j/k spectral mode (R, RR, RRR, RZ).
- `:reused_2d`  — Fourier λ + reused splines, no Chebyshev (RL, SL).
- `:reused_3d`  — Fourier λ + reused splines + Chebyshev z (RLZ, SLZ).

Single extension point: a new spline-coupled geometry only needs a method on
this function, not on `compute_interface_payload` / `apply_interface_payload!`.
"""
function _spline_coupling_scheme(grid::SpringsteelGrid)
    if _is_reused_spline_grid(grid)
        return grid.kbasis isa NoBasisArray ? :reused_2d : :reused_3d
    else
        return :per_mode
    end
end

# ────────────────────────────────────────────────────────────────────────────
# PatchInterfaceMetadata, InterfacePayload, PatchInterface
# ────────────────────────────────────────────────────────────────────────────

"""
    PatchInterfaceMetadata

Side / coupling / topology data plus the minimum secondary descriptors needed
to size and dispatch interface payloads.  Safe to replicate across processes;
carries no grid pointers.

# Fields
- `primary_side::Symbol`, `secondary_side::Symbol`, `dimension::Symbol`
- `coupling_matrix::Matrix{Float64}` — 3×3 basis-conversion matrix
- `is_stacked::Bool`
- `primary_node_indices::Tuple{Int,Int,Int}`
- `scheme::Symbol` — `:per_mode | :reused_2d | :reused_3d`; both ends agree
- `nvars::Int`
- `n_modes::Int` — `:per_mode` mode count; `1` otherwise
- `kDim_couple::Int` — the coupled wavenumbers for `:reused_*`: `min(kDim_p, kDim_s)`, and at
  most the secondary's top ring wavenumber `N_cap/4 - 1` when it has a ring cap; `0` otherwise
- `b_kDim::Int` — `:reused_3d` Chebyshev levels; `0` otherwise
- `n_slots::Int` — secondary registry slot count (also the payload's slot dim)
- `b_iDim_p::Int`, `b_iDim_s::Int` — primary/secondary spline lengths along `:i`
- `kDim_s::Int` — secondary kDim along Fourier dim (for `:reused_*`)
"""
struct PatchInterfaceMetadata
    primary_side::Symbol
    secondary_side::Symbol
    dimension::Symbol
    coupling_matrix::Matrix{Float64}
    is_stacked::Bool
    primary_node_indices::Tuple{Int,Int,Int}
    scheme::Symbol
    nvars::Int
    n_modes::Int
    kDim_couple::Int
    b_kDim::Int
    n_slots::Int
    b_iDim_p::Int
    b_iDim_s::Int
    kDim_s::Int
end

"""
    InterfacePayload

Wire-format buffer carrying coupled border coefficients from a primary to a
secondary patch.  Layout is opaque to callers; consumed only by
[`apply_interface_payload!`](@ref).  Plain `Array{Float64}` for trivial
`Serialization.serialize` round-trip.

# Fields
- `scheme::Symbol` — `:per_mode | :reused_2d | :reused_3d`
- `side::Symbol`   — secondary side (`:left | :right`)
- `nvars::Int`
- `n_slots::Int`   — `n_modes` for `:per_mode`; total slot count otherwise
- `border::Array{Float64,3}` — `(3, n_slots, nvars)`
"""
struct InterfacePayload
    scheme::Symbol
    side::Symbol
    nvars::Int
    n_slots::Int
    border::Array{Float64,3}
end

function _allocate_payload(meta::PatchInterfaceMetadata)
    border = zeros(Float64, 3, meta.n_slots, meta.nvars)
    return InterfacePayload(meta.scheme, meta.secondary_side,
                            meta.nvars, meta.n_slots, border)
end

"""
    PatchInterface

Describes a directional connection between a primary (coarse/free) patch and a
secondary (fine/constrained) patch.  The primary patch has R0 (free) boundary
conditions at the interface, and the secondary has R3X to receive data.

After `gridTransform!` on the primary, call `update_interface!` to transfer
spectral coefficients to the secondary's `ahat` vector before transforming the
secondary.

# Fields
- `metadata::PatchInterfaceMetadata` — side / coupling / topology info
- `primary::SpringsteelGrid`   — freely-evolving patch
- `secondary::SpringsteelGrid` — patch receiving boundary data via R3X
- `_a_extract`, `_a_border`   — per-call 3-element scratch buffers
- `_payload_buf::InterfacePayload` — preallocated payload (zero-alloc path)

For backwards compatibility, the legacy fields `primary_side`, `secondary_side`,
`dimension`, `coupling_matrix`, `is_stacked`, `primary_node_indices` are forwarded
to `metadata` via `Base.getproperty`.

See also: [`MultiPatchGrid`](@ref), [`update_interface!`](@ref),
[`PatchChain`](@ref), [`PatchEmbedded`](@ref)
"""
struct PatchInterface{P<:SpringsteelGrid, S<:SpringsteelGrid}
    metadata::PatchInterfaceMetadata
    primary::P
    secondary::S
    # Per-call scratch buffers for the 3-element extract / coupling matvec
    _a_extract::Vector{Float64}
    _a_border::Vector{Float64}
    # Preallocated payload buffer to keep the single-process update_interface!
    # path zero-alloc (as recorded in project memory).
    _payload_buf::InterfacePayload
end

# Forward legacy field names (primary_side, coupling_matrix, etc.) onto
# metadata.  The compiler inlines this when the property name is a literal,
# so hot paths inside this file pay no extra cost.
function Base.getproperty(iface::PatchInterface, name::Symbol)
    if name === :primary_side    || name === :secondary_side       ||
       name === :dimension       || name === :coupling_matrix      ||
       name === :is_stacked      || name === :primary_node_indices
        return getfield(getfield(iface, :metadata), name)
    else
        return getfield(iface, name)
    end
end

# ── Validation helpers ─────────────────────────────────────────────────────

function _get_spline_DX(grid::SpringsteelGrid, dim::Symbol)
    if dim == :i
        return (grid.params.iMax - grid.params.iMin) / grid.params.num_cells
    else
        throw(ArgumentError("Only :i dimension is supported for patching, got :$dim"))
    end
end

function _get_domain_bounds(grid::SpringsteelGrid, dim::Symbol)
    if dim == :i
        return (grid.params.iMin, grid.params.iMax)
    else
        throw(ArgumentError("Only :i dimension is supported for patching, got :$dim"))
    end
end

function _get_spline_bDim(grid::SpringsteelGrid, dim::Symbol)
    if dim == :i
        return grid.params.b_iDim
    else
        throw(ArgumentError("Only :i dimension is supported for patching, got :$dim"))
    end
end

function _has_spline_basis(grid::SpringsteelGrid, dim::Symbol)
    if dim == :i
        return grid.ibasis isa SplineBasisArray
    elseif dim == :j
        return grid.jbasis isa SplineBasisArray
    else
        return false
    end
end

function _check_r3x_bc(grid::SpringsteelGrid, side::Symbol, dim::Symbol)
    if dim == :i
        bc_dict = (side == :left) ? grid.params.BCL : grid.params.BCR
    else
        throw(ArgumentError("Only :i dimension is supported for patching"))
    end
    for (key, val) in bc_dict
        if val isa Dict && haskey(val, "R3X")
            continue
        elseif val isa BoundaryConditions && bc_rank(val) == 3 && is_inhomogeneous(val)
            continue
        elseif val isa BoundaryConditions && bc_rank(val) == 3 && !is_inhomogeneous(val)
            # Homogeneous rank-3 (R3) — also acceptable since ahat zeros give R3 behavior
            continue
        elseif val isa Dict && haskey(val, "R3")
            # Legacy R3 dict — acceptable but ahat won't be used unless R3X
            continue
        else
            # Check if there's at least one R3X
        end
    end
    # Check that the "default" or all per-variable BCs are R3X
    has_r3x = false
    for (key, val) in bc_dict
        if val isa Dict && haskey(val, "R3X")
            has_r3x = true
        elseif val isa BoundaryConditions && bc_rank(val) == 3
            has_r3x = true
        end
    end
    if !has_r3x
        throw(ArgumentError(
            "Secondary patch must have R3X (rank-3) BC on the $side side of $dim dimension. " *
            "Got: $bc_dict"))
    end
end

function _check_r0_bc(grid::SpringsteelGrid, side::Symbol, dim::Symbol)
    if dim == :i
        bc_dict = (side == :left) ? grid.params.BCL : grid.params.BCR
    else
        throw(ArgumentError("Only :i dimension is supported for patching"))
    end
    for (key, val) in bc_dict
        if val isa Dict && (haskey(val, "R3X") || haskey(val, "R3") ||
                            haskey(val, "α1") || haskey(val, "α2"))
            throw(ArgumentError(
                "Primary patch must have R0 (free) BC on the $side side of $dim dimension. " *
                "Got constrained BC for variable '$key': $val"))
        elseif val isa BoundaryConditions && bc_rank(val) > 0
            throw(ArgumentError(
                "Primary patch must have R0 (free) BC on the $side side of $dim dimension. " *
                "Got rank-$(bc_rank(val)) BC for variable '$key'"))
        end
    end
end

function _compute_primary_node_index(grid::SpringsteelGrid, boundary_point::Float64, dim::Symbol)
    DX = _get_spline_DX(grid, dim)
    bounds = _get_domain_bounds(grid, dim)
    m = round(Int, (boundary_point - bounds[1]) / DX)
    array_idx = m + 2  # m=-1 → index 1, m=0 → index 2, etc.
    x_node = bounds[1] + m * DX
    if abs(x_node - boundary_point) > 1e-12 * DX
        throw(ArgumentError(
            "Secondary boundary at $boundary_point does not align with primary node at $x_node " *
            "(DX=$DX, offset=$(abs(x_node - boundary_point)))"))
    end
    bDim = _get_spline_bDim(grid, dim)
    if array_idx < 1 || array_idx > bDim
        throw(ArgumentError(
            "Primary node index $array_idx (m=$m) is out of bounds [1, $bDim]"))
    end
    return array_idx
end

"""
    PatchInterface(primary, secondary, primary_side, secondary_side, dimension;
                   is_stacked=false)

Construct a `PatchInterface` with full validation:
1. Both patches have `SplineBasisArray` on the connected dimension
2. Cell-width ratio is 2:1 (primary coarse, secondary fine)
3. Domain boundaries are aligned at the interface
4. Primary has R0 BC and secondary has R3X BC at the interface

For stacked (interior) nests, the primary node index at the interface is computed
automatically from domain alignment.
"""
function PatchInterface(primary::SpringsteelGrid, secondary::SpringsteelGrid,
                        primary_side::Symbol, secondary_side::Symbol,
                        dimension::Symbol; is_stacked::Bool=false)
    # Validate dimension
    if dimension != :i
        throw(ArgumentError("Only :i dimension is currently supported for patching"))
    end

    # Validate spline basis on both sides
    if !_has_spline_basis(primary, dimension)
        throw(ArgumentError("Primary patch must have SplineBasisArray on $dimension dimension"))
    end
    if !_has_spline_basis(secondary, dimension)
        throw(ArgumentError("Secondary patch must have SplineBasisArray on $dimension dimension"))
    end

    # Validate sides
    if !(primary_side in (:left, :right))
        throw(ArgumentError("primary_side must be :left or :right, got :$primary_side"))
    end
    if !(secondary_side in (:left, :right))
        throw(ArgumentError("secondary_side must be :left or :right, got :$secondary_side"))
    end

    # Validate cell-width ratio and build coupling matrix
    primary_DX = _get_spline_DX(primary, dimension)
    secondary_DX = _get_spline_DX(secondary, dimension)
    coupling_matrix = _build_coupling_matrix(primary_DX, secondary_DX)

    # Validate BCs
    if !is_stacked
        _check_r0_bc(primary, primary_side, dimension)
    end
    _check_r3x_bc(secondary, secondary_side, dimension)

    # Validate domain alignment and compute primary node indices
    p_bounds = _get_domain_bounds(primary, dimension)
    s_bounds = _get_domain_bounds(secondary, dimension)
    p_bDim = _get_spline_bDim(primary, dimension)

    if is_stacked
        # Stacked nest: secondary is interior to primary
        node_idx = _compute_primary_node_index(primary,
            (secondary_side == :left) ? s_bounds[1] : s_bounds[2], dimension)
        # Extract in ascending index order: [A_{X-1}, A_X, A_{X+1}]
        primary_node_indices = (node_idx - 1, node_idx, node_idx + 1)
    else
        # Hollow nest: interface is at domain boundary
        if primary_side == :right && secondary_side == :left
            # Primary's right boundary matches secondary's left boundary
            tol = 1e-12 * max(abs(p_bounds[2]), abs(s_bounds[1]), 1.0)
            if abs(p_bounds[2] - s_bounds[1]) > tol
                throw(ArgumentError(
                    "Domain mismatch: primary right boundary $(p_bounds[2]) != " *
                    "secondary left boundary $(s_bounds[1])"))
            end
            # Extract from primary right in ascending order: [A_{L-1}, A_L, A_{L+1}]
            primary_node_indices = (p_bDim - 2, p_bDim - 1, p_bDim)
        elseif primary_side == :left && secondary_side == :right
            # Primary's left boundary matches secondary's right boundary
            tol = 1e-12 * max(abs(p_bounds[1]), abs(s_bounds[2]), 1.0)
            if abs(p_bounds[1] - s_bounds[2]) > tol
                throw(ArgumentError(
                    "Domain mismatch: primary left boundary $(p_bounds[1]) != " *
                    "secondary right boundary $(s_bounds[2])"))
            end
            # Extract from primary left in ascending order: [A_{-1}, A_0, A_1]
            primary_node_indices = (1, 2, 3)
        else
            throw(ArgumentError(
                "For hollow nests, primary_side and secondary_side must be opposite " *
                "(right→left or left→right). Got primary=$primary_side, secondary=$secondary_side"))
        end
    end

    # Build metadata (carries all wire-relevant descriptors)
    p_scheme = _spline_coupling_scheme(primary)
    s_scheme = _spline_coupling_scheme(secondary)
    p_scheme === s_scheme || throw(ArgumentError(
        "Primary scheme :$p_scheme ≠ secondary scheme :$s_scheme"))

    nvars = length(secondary.params.vars)
    b_iDim_p = primary.params.b_iDim
    b_iDim_s = secondary.params.b_iDim

    if p_scheme === :per_mode
        # One i-spline per (j[,k]) spectral mode. ibasis.data is (b_jDim, nvars)
        # for RR and (b_jDim, b_kDim, nvars) for RRR; the mode count is the
        # product of every axis except the trailing variable axis. Using
        # size(.,1) here would silently drop the k-axis for RRR.
        n_modes = length(secondary.ibasis.data) ÷ nvars
        n_slots = n_modes
        kDim_couple = 0
        b_kDim = 0
        kDim_s = 0
    elseif p_scheme === :reused_2d
        n_modes = 1
        kDim_p = primary.params.iDim + primary.params.patchOffsetL
        kDim_s = secondary.params.iDim + secondary.params.patchOffsetL
        kDim_couple = min(kDim_p, kDim_s, _secondary_top_wavenumber(secondary, kDim_s))
        b_kDim = 0
        n_slots = 2 + 2 * kDim_s
    else  # :reused_3d
        n_modes = 1
        kDim_p = primary.params.iDim + primary.params.patchOffsetL
        kDim_s = secondary.params.iDim + secondary.params.patchOffsetL
        kDim_couple = min(kDim_p, kDim_s, _secondary_top_wavenumber(secondary, kDim_s))
        b_kDim = primary.params.b_kDim
        n_slots = b_kDim * (1 + 2 * kDim_s)
    end

    metadata = PatchInterfaceMetadata(
        primary_side, secondary_side, dimension,
        coupling_matrix, is_stacked, primary_node_indices,
        p_scheme, nvars, n_modes, kDim_couple, b_kDim,
        n_slots, b_iDim_p, b_iDim_s, kDim_s,
    )

    payload = _allocate_payload(metadata)

    return PatchInterface(metadata, primary, secondary,
                          zeros(Float64, 3), zeros(Float64, 3), payload)
end

# Top wavenumber any ring of the secondary carries: the coupling sends border data up to it and
# no further. Without a ring cap that is kDim_s = iDim + patchOffsetL (its outermost ring), so
# the range is the original min(kDim_p, kDim_s). With a cap (`max_ring_points`, per patch) the
# secondary's rings stop at N_cap/4 - 1: border data above it would sit in the registry for a
# wavenumber no ring holds, invisible on the rings but summed by every per-point evaluation
# (`evaluate_grid_points`, relocation). Wavenumbers the secondary carries and the primary does
# not still get the primary's (zero) border, as on the uncapped grids.
function _secondary_top_wavenumber(secondary::SpringsteelGrid, kDim_s::Int)
    gp = secondary.params
    gp.max_ring_points > 0 || return kDim_s
    return _cyl_ring_dims(gp.iDim + gp.patchOffsetL, gp)[2]
end

# ── Coefficient transfer ───────────────────────────────────────────────────

"""
    _extract_primary_coeffs(spline, indices) -> Vector{Float64}

Extract 3 spectral coefficients from a primary spline's `.a` vector.
"""
function _extract_primary_coeffs!(buf::Vector{Float64},
                                  spline::CubicBSpline.Spline1D,
                                  indices::Tuple{Int,Int,Int})
    @inbounds buf[1] = spline.a[indices[1]]
    @inbounds buf[2] = spline.a[indices[2]]
    @inbounds buf[3] = spline.a[indices[3]]
    return buf
end

"""
    _write_interface_ahat!(spline, coeffs, side)

Write 3 coupled border coefficients into the secondary spline's `.ahat` vector.
- `side == :left` → write to `ahat[1:3]`
- `side == :right` → write to `ahat[end-2:end]`
"""
function _write_interface_ahat!(spline::CubicBSpline.Spline1D,
                                coeffs::AbstractVector{<:Real}, side::Symbol)
    if side == :left
        @inbounds spline.ahat[1] = coeffs[1]
        @inbounds spline.ahat[2] = coeffs[2]
        @inbounds spline.ahat[3] = coeffs[3]
    elseif side == :right
        n = length(spline.ahat)
        @inbounds spline.ahat[n - 2] = coeffs[1]
        @inbounds spline.ahat[n - 1] = coeffs[2]
        @inbounds spline.ahat[n]     = coeffs[3]
    else
        throw(ArgumentError("side must be :left or :right, got :$side"))
    end
end

# ────────────────────────────────────────────────────────────────────────────
# Distributed-friendly compute / apply split
# ────────────────────────────────────────────────────────────────────────────
#
# `compute_interface_payload[!]` reads only the primary grid and writes a
# self-contained `InterfacePayload`.  `apply_interface_payload!` reads only
# the secondary grid and the payload.  The payload is plain Float64 data —
# it can be sent across a process boundary via `Serialization.serialize`.
#
# `update_interface!(iface)` is now a thin wrapper that runs both halves
# in-process using the preallocated payload buffer on `iface`, preserving
# the legacy zero-allocation invariant.

# ── Compute kernels (write into payload.border) ────────────────────────────

function _fill_payload_per_mode!(border::Array{Float64,3},
                                 meta::PatchInterfaceMetadata,
                                 primary::SpringsteelGrid,
                                 sx::Vector{Float64},
                                 sb::Vector{Float64})
    nvars   = meta.nvars
    n_modes = meta.n_modes
    # Flatten the (j[,k]) mode axes so RR (2-D data) and RRR (3-D data) share
    # one index. Column-major order makes pdata[l, v] == data[l, z, v] with
    # l = (z-1)*b_jDim + j; reshape is a view, no copy.
    pdata   = reshape(primary.ibasis.data, :, nvars)
    @inbounds for v in 1:nvars
        for l in 1:n_modes
            primary_spline = pdata[l, v]
            _extract_primary_coeffs!(sx, primary_spline, meta.primary_node_indices)
            mul!(sb, meta.coupling_matrix, sx)
            border[1, l, v] = sb[1]
            border[2, l, v] = sb[2]
            border[3, l, v] = sb[3]
        end
    end
    return nothing
end

function _fill_payload_reused_2d!(border::Array{Float64,3},
                                  meta::PatchInterfaceMetadata,
                                  primary::SpringsteelGrid,
                                  sx::Vector{Float64},
                                  sb::Vector{Float64})
    nvars       = meta.nvars
    b_iDim_p    = meta.b_iDim_p
    kDim_couple = meta.kDim_couple
    spec_stride = size(primary.spectral, 1)

    @inbounds for v in 1:nvars
        spec_col_off = (v - 1) * spec_stride
        # The primary's own coupled borders (it is an R3X child itself when it is
        # the middle of a chain): solve each slot with its registry ahat, as
        # gridTransform does, not with whatever slot was solved last on the
        # shared spline. `nothing` when the primary has no registry entry.
        M = _wavenumber_ahat_matrix(primary, v)

        # k=0 → registry slot 0 → payload column 1
        spline_k0 = primary.ibasis.data[1, v]
        copyto!(spline_k0.b, 1, primary.spectral, spec_col_off + 1, b_iDim_p)
        _load_slot_ahat!(spline_k0, M, 0)
        CubicBSpline.SAtransform!(spline_k0)
        _extract_primary_coeffs!(sx, spline_k0, meta.primary_node_indices)
        mul!(sb, meta.coupling_matrix, sx)
        border[1, 1, v] = sb[1]
        border[2, 1, v] = sb[2]
        border[3, 1, v] = sb[3]

        # k=1..kDim_couple, RL convention p = k*2
        for k in 1:kDim_couple
            p = k * 2

            # Real
            p1_r = (p - 1) * b_iDim_p + 1
            spline_real = _wn_spline(primary.ibasis, 2, v, k)
            copyto!(spline_real.b, 1, primary.spectral, spec_col_off + p1_r, b_iDim_p)
            _load_slot_ahat!(spline_real, M, p)
            CubicBSpline.SAtransform!(spline_real)
            _extract_primary_coeffs!(sx, spline_real, meta.primary_node_indices)
            mul!(sb, meta.coupling_matrix, sx)
            border[1, p + 1, v] = sb[1]
            border[2, p + 1, v] = sb[2]
            border[3, p + 1, v] = sb[3]

            # Imag
            p1_i = p * b_iDim_p + 1
            spline_imag = _wn_spline(primary.ibasis, 3, v, k)
            copyto!(spline_imag.b, 1, primary.spectral, spec_col_off + p1_i, b_iDim_p)
            _load_slot_ahat!(spline_imag, M, p + 1)
            CubicBSpline.SAtransform!(spline_imag)
            _extract_primary_coeffs!(sx, spline_imag, meta.primary_node_indices)
            mul!(sb, meta.coupling_matrix, sx)
            border[1, p + 2, v] = sb[1]
            border[2, p + 2, v] = sb[2]
            border[3, p + 2, v] = sb[3]
        end
    end
    return nothing
end

function _fill_payload_reused_3d!(border::Array{Float64,3},
                                  meta::PatchInterfaceMetadata,
                                  primary::SpringsteelGrid,
                                  sx::Vector{Float64},
                                  sb::Vector{Float64})
    nvars       = meta.nvars
    b_iDim_p    = meta.b_iDim_p
    b_kDim      = meta.b_kDim
    kDim_couple = meta.kDim_couple
    kDim_s      = meta.kDim_s
    slots_per_z = 1 + 2 * kDim_s
    kDim_p      = primary.params.iDim + primary.params.patchOffsetL
    spec_stride = size(primary.spectral, 1)
    # The primary's OWN registry is laid out with its own wavenumber count
    # (it was written as the secondary of its parent with kDim_s = kDim_p).
    slots_per_z_p = 1 + 2 * kDim_p

    @inbounds for v in 1:nvars
        spec_col_off = (v - 1) * spec_stride
        # Restore each slot's registry ahat before its solve (see the 2-D kernel):
        # the shared splines otherwise carry the last level/wavenumber solved.
        M = _wavenumber_ahat_matrix(primary, v)
        for z_b in 1:b_kDim
            base_p      = (z_b - 1) * b_iDim_p * (1 + kDim_p * 2)
            z_slot_base = (z_b - 1) * slots_per_z
            z_slot_p    = (z_b - 1) * slots_per_z_p

            # k=0 → registry slot z_slot_base → payload column z_slot_base+1
            r1 = base_p + 1
            spline_k0 = primary.ibasis.data[1, v]
            copyto!(spline_k0.b, 1, primary.spectral, spec_col_off + r1, b_iDim_p)
            _load_slot_ahat!(spline_k0, M, z_slot_p)
            CubicBSpline.SAtransform!(spline_k0)
            _extract_primary_coeffs!(sx, spline_k0, meta.primary_node_indices)
            mul!(sb, meta.coupling_matrix, sx)
            border[1, z_slot_base + 1, v] = sb[1]
            border[2, z_slot_base + 1, v] = sb[2]
            border[3, z_slot_base + 1, v] = sb[3]

            # k=1..kDim_couple, RLZ convention p = (k-1)*2 (TRAP-1)
            r2 = base_p + b_iDim_p
            for k in 1:kDim_couple
                p = (k - 1) * 2

                # Real
                p1_r = r2 + 1 + p * b_iDim_p
                spline_real = _wn_spline(primary.ibasis, 2, v, k)
                copyto!(spline_real.b, 1, primary.spectral, spec_col_off + p1_r, b_iDim_p)
                _load_slot_ahat!(spline_real, M, z_slot_p + 1 + p)
                CubicBSpline.SAtransform!(spline_real)
                _extract_primary_coeffs!(sx, spline_real, meta.primary_node_indices)
                mul!(sb, meta.coupling_matrix, sx)
                slot_real = z_slot_base + 1 + p
                border[1, slot_real + 1, v] = sb[1]
                border[2, slot_real + 1, v] = sb[2]
                border[3, slot_real + 1, v] = sb[3]

                # Imag
                p1_i = p1_r + b_iDim_p
                spline_imag = _wn_spline(primary.ibasis, 3, v, k)
                copyto!(spline_imag.b, 1, primary.spectral, spec_col_off + p1_i, b_iDim_p)
                _load_slot_ahat!(spline_imag, M, z_slot_p + 2 + p)
                CubicBSpline.SAtransform!(spline_imag)
                _extract_primary_coeffs!(sx, spline_imag, meta.primary_node_indices)
                mul!(sb, meta.coupling_matrix, sx)
                slot_imag = slot_real + 1
                border[1, slot_imag + 1, v] = sb[1]
                border[2, slot_imag + 1, v] = sb[2]
                border[3, slot_imag + 1, v] = sb[3]
            end
        end
    end
    return nothing
end

"""
    compute_interface_payload!(payload, meta, primary;
                               _a_extract, _a_border) -> InterfacePayload

In-place variant of [`compute_interface_payload`](@ref).  Zeroes `payload.border`
and writes coupled border coefficients from `primary` into it.  Used by
`update_interface!(iface)` to keep the single-process path zero-alloc.

On the reused-spline grids (RL, RLZ, RLR, SL, SLZ, SLR) the payload is solved from
`primary.spectral` with each slot's registry `ahat` restored first (when `primary` is
itself an R3X child), so it does not depend on what was last solved on the shared
splines. The per-mode grids read each mode's own spline `.a`, as left by
`gridTransform!`.
"""
function compute_interface_payload!(payload::InterfacePayload,
                                    meta::PatchInterfaceMetadata,
                                    primary::SpringsteelGrid;
                                    _a_extract::Vector{Float64} = zeros(Float64, 3),
                                    _a_border::Vector{Float64}  = zeros(Float64, 3))
    payload.scheme === meta.scheme || throw(ArgumentError(
        "Payload scheme :$(payload.scheme) ≠ metadata scheme :$(meta.scheme)"))
    payload.n_slots == meta.n_slots || throw(ArgumentError(
        "Payload n_slots $(payload.n_slots) ≠ metadata n_slots $(meta.n_slots)"))
    fill!(payload.border, 0.0)
    if meta.scheme === :per_mode
        _fill_payload_per_mode!(payload.border, meta, primary, _a_extract, _a_border)
    elseif meta.scheme === :reused_2d
        _fill_payload_reused_2d!(payload.border, meta, primary, _a_extract, _a_border)
    else  # :reused_3d
        _fill_payload_reused_3d!(payload.border, meta, primary, _a_extract, _a_border)
    end
    return payload
end

"""
    compute_interface_payload(meta, primary; _a_extract, _a_border) -> InterfacePayload

Read coupled border coefficients from `primary` and return an
[`InterfacePayload`](@ref) that can be serialized and shipped to the process
that owns the secondary patch.  No secondary grid is required.

The returned payload is consumed by [`apply_interface_payload!`](@ref).
"""
function compute_interface_payload(meta::PatchInterfaceMetadata,
                                   primary::SpringsteelGrid;
                                   _a_extract::Vector{Float64} = zeros(Float64, 3),
                                   _a_border::Vector{Float64}  = zeros(Float64, 3))
    payload = _allocate_payload(meta)
    compute_interface_payload!(payload, meta, primary;
                               _a_extract=_a_extract, _a_border=_a_border)
    return payload
end

# ── Free-fit border payload (the secondary's own fit at the interface) ──────
#
# The mirror of `compute_interface_payload` for the other end of an interface. For every
# slot the primary's payload fills, the border trio of the secondary's own fit of that slot's
# B-vector with the rank-3 (R3X) constraint of the freed side(s) removed: the fit an R0 spline
# with every other parameter of the secondary's (cells, quadrature, filter `l_q`, weight,
# point constraints, the other side's BC and border data) would make.
#
# It is formed on the secondary's own spline, without building a free one. The R3X solve is
# the minimiser of J(a) = ½ aᵀ(P+Q)a − bᵀa over a = Γᵀc + â (Γ the interior selector, the
# border trio of â fixed). Freeing the trio t adds the stationarity condition
# Eᵀ((P+Q)a − b) = 0 on the border rows E, and a(t) = a₀ + A₁t is affine in t, so
#     t = S⁻¹ Eᵀ(b − (P+Q)a₀),   S = Eᵀ(P+Q)A₁   (the border Schur complement, SPD),
# with a₀ the R3X fit with a zero trio and A₁ the R3X fits of the unit trios from b = 0. This
# is the free fit exactly (both are the same minimiser over the same space), as long as the
# two sides' constraints act on disjoint coefficients, which the R3X border and every BC a
# multipatch secondary can carry satisfy.

# Is `side` of `spline` a rank-3 border (R3X, or the homogeneous R3) that a payload sets?
_rank3_side(spline::CubicBSpline.Spline1D, side::Symbol) = begin
    bc = side === :left ? spline.params.BCL : spline.params.BCR
    bc == CubicBSpline.R3 || haskey(bc, "R3X")
end

_border_positions(side::Symbol, n::Int) = side === :left ? (1:3) : ((n - 2):n)

# The R3X-form fit a = Γᵀ(PQ \ Γ(b − pq·â)) + â, functional (allocates; reads the spline's
# matrices only, never its buffers).
function _free_fit_solve(spline::CubicBSpline.Spline1D, b::Vector{Float64}, ahat::Vector{Float64})
    γ = spline.gammaBC
    btilde = γ * (b .- spline.pq * ahat)
    return (γ' * (spline.pqFactor \ btilde)) .+ ahat
end

# The border Schur complement of `spline` for the coefficient positions `idx`.
function _free_border_schur(spline::CubicBSpline.Spline1D, idx::Vector{Int})
    n = length(spline.a)
    m = length(idx)
    A1 = zeros(Float64, n, m)
    z = zeros(Float64, n)
    e = zeros(Float64, n)
    for (j, i) in enumerate(idx)
        fill!(e, 0.0); e[i] = 1.0
        A1[:, j] .= _free_fit_solve(spline, z, e)
    end
    S = (spline.pq * A1)[idx, :]
    return lu((S .+ S') ./ 2)
end

# One slot: the border trio on `side` of the free fit of `b`, into border[:, col, v].
# `ahat_src` is the slot's border data as the transform would load it (registry or spline).
function _free_border_slot!(border::Array{Float64,3}, col::Int, v::Int,
                            spline::CubicBSpline.Spline1D, spectral::AbstractMatrix{Float64},
                            r1::Int, ahat_src::AbstractVector{Float64}, side::Symbol,
                            sides::Tuple, cache::IdDict{CubicBSpline.Spline1D,Any})
    n = length(spline.a)
    b = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        b[i] = spectral[r1 + i - 1, v]
    end
    # The SA solve reads ahat only on splines with an inhomogeneous BC; mirror that.
    ahat = CubicBSpline._has_ahat(spline) ? Vector{Float64}(ahat_src) : zeros(Float64, n)
    pos = _border_positions(side, n)
    if !_rank3_side(spline, side)
        # No rank-3 border on this side for this variable: the payload is inert for it and its
        # own fit is already unconstrained there; return that fit's trio.
        a = _free_fit_solve(spline, b, ahat)
        @inbounds for j in 1:3
            border[j, col, v] = a[pos[j]]
        end
        return nothing
    end
    entry = get!(cache, spline) do
        freed = Symbol[s for s in sides if _rank3_side(spline, s)]
        idx = Int[]
        for s in freed
            append!(idx, _border_positions(s, n))
        end
        (idx, _free_border_schur(spline, idx))
    end
    idx, S = entry::Tuple{Vector{Int},Any}
    @inbounds for i in idx
        ahat[i] = 0.0
    end
    a0 = _free_fit_solve(spline, b, ahat)
    r = (b .- spline.pq * a0)[idx]
    t = S \ r
    o = findfirst(==(pos[1]), idx)
    @inbounds for j in 1:3
        border[j, col, v] = t[o + j - 1]
    end
    return nothing
end

# The slot's border data as `gridTransform!` loads it: registry column, else the spline's own.
@inline _slot_ahat(spline::CubicBSpline.Spline1D, M::Matrix{Float64}, slot::Int) = view(M, :, slot + 1)
@inline _slot_ahat(spline::CubicBSpline.Spline1D, ::Nothing, ::Int) = spline.ahat

function _validate_free_border_call(payload::InterfacePayload, meta::PatchInterfaceMetadata,
                                    secondary::SpringsteelGrid, spectral::AbstractMatrix,
                                    free_sides)
    payload.side    === meta.secondary_side || throw(ArgumentError(
        "Payload side :$(payload.side) ≠ metadata secondary_side :$(meta.secondary_side)"))
    payload.scheme  === meta.scheme || throw(ArgumentError(
        "Payload scheme :$(payload.scheme) ≠ metadata scheme :$(meta.scheme)"))
    payload.nvars   == meta.nvars || throw(ArgumentError(
        "Payload nvars $(payload.nvars) ≠ metadata nvars $(meta.nvars)"))
    (payload.n_slots == meta.n_slots && size(payload.border) == (3, meta.n_slots, meta.nvars)) ||
        throw(ArgumentError("Payload n_slots $(payload.n_slots) / border $(size(payload.border)) " *
                            "≠ metadata (3, $(meta.n_slots), $(meta.nvars))"))
    _has_spline_basis(secondary, :i) || throw(ArgumentError(
        "secondary has no spline i-basis; it cannot be the secondary of this interface"))
    s_scheme = _spline_coupling_scheme(secondary)
    s_scheme === meta.scheme || throw(ArgumentError(
        "secondary's coupling scheme :$s_scheme ≠ metadata scheme :$(meta.scheme)"))
    gp = secondary.params
    length(gp.vars) == meta.nvars || throw(ArgumentError(
        "secondary has $(length(gp.vars)) variables, metadata $(meta.nvars)"))
    gp.b_iDim == meta.b_iDim_s || throw(ArgumentError(
        "secondary b_iDim $(gp.b_iDim) ≠ metadata b_iDim_s $(meta.b_iDim_s): not this interface's secondary"))
    if meta.scheme === :per_mode
        length(secondary.ibasis.data) ÷ meta.nvars == meta.n_modes || throw(ArgumentError(
            "secondary has $(length(secondary.ibasis.data) ÷ meta.nvars) modes, metadata $(meta.n_modes)"))
    else
        gp.iDim + gp.patchOffsetL == meta.kDim_s || throw(ArgumentError(
            "secondary wavenumber count $(gp.iDim + gp.patchOffsetL) ≠ metadata kDim_s " *
            "$(meta.kDim_s): not this interface's secondary"))
        (meta.scheme === :reused_2d || gp.b_kDim == meta.b_kDim) || throw(ArgumentError(
            "secondary b_kDim $(gp.b_kDim) ≠ metadata b_kDim $(meta.b_kDim)"))
    end
    size(spectral) == size(secondary.spectral) || throw(ArgumentError(
        "spectral array $(size(spectral)) ≠ the secondary's $(size(secondary.spectral))"))
    sides = Tuple(free_sides)
    all(s -> s in (:left, :right), sides) || throw(ArgumentError(
        "free_sides must hold :left and/or :right, got $(free_sides)"))
    allunique(sides) || throw(ArgumentError("free_sides has a repeated side: $(free_sides)"))
    meta.secondary_side in sides || throw(ArgumentError(
        "free_sides $(free_sides) must include this interface's side :$(meta.secondary_side)"))
    return sides
end

"""
    compute_free_border_payload!(payload, meta, secondary[, spectral];
                                 free_sides = (meta.secondary_side,)) -> InterfacePayload

In-place variant of [`compute_free_border_payload`](@ref): zeroes `payload.border` and writes
the secondary's free-fit border trios into it. `payload` must have `meta`'s layout (as from
`compute_interface_payload(meta, primary)` or a previous call).
"""
function compute_free_border_payload!(payload::InterfacePayload,
                                      meta::PatchInterfaceMetadata,
                                      secondary::SpringsteelGrid,
                                      spectral::AbstractMatrix{Float64} = secondary.spectral;
                                      free_sides = (meta.secondary_side,))
    sides = _validate_free_border_call(payload, meta, secondary, spectral, free_sides)
    border = payload.border
    fill!(border, 0.0)
    side = meta.secondary_side
    nvars = meta.nvars
    b_iDim = meta.b_iDim_s
    cache = IdDict{CubicBSpline.Spline1D,Any}()
    if meta.scheme === :per_mode
        sdata = reshape(secondary.ibasis.data, :, nvars)
        for v in 1:nvars, l in 1:meta.n_modes
            sp = sdata[l, v]
            _free_border_slot!(border, l, v, sp, spectral, (l - 1) * b_iDim + 1,
                               sp.ahat, side, sides, cache)
        end
    elseif meta.scheme === :reused_2d
        # payload column = registry slot + 1; k = 0 → slot 0, k → slots 2k (cos), 2k+1 (sin)
        for v in 1:nvars
            M = _wavenumber_ahat_matrix(secondary, v)
            sp0 = secondary.ibasis.data[1, v]
            _free_border_slot!(border, 1, v, sp0, spectral, 1, _slot_ahat(sp0, M, 0),
                               side, sides, cache)
            for k in 1:meta.kDim_couple
                p = k * 2
                spR = _wn_spline(secondary.ibasis, 2, v, k)
                _free_border_slot!(border, p + 1, v, spR, spectral, (p - 1) * b_iDim + 1,
                                   _slot_ahat(spR, M, p), side, sides, cache)
                spI = _wn_spline(secondary.ibasis, 3, v, k)
                _free_border_slot!(border, p + 2, v, spI, spectral, p * b_iDim + 1,
                                   _slot_ahat(spI, M, p + 1), side, sides, cache)
            end
        end
    else  # :reused_3d — per vertical level z_b: k = 0, then (cos, sin) of k = 1..kDim_couple
        slots_per_z = 1 + 2 * meta.kDim_s
        for v in 1:nvars
            M = _wavenumber_ahat_matrix(secondary, v)
            for z_b in 1:meta.b_kDim
                base = (z_b - 1) * b_iDim * slots_per_z
                zs = (z_b - 1) * slots_per_z
                sp0 = secondary.ibasis.data[1, v]
                _free_border_slot!(border, zs + 1, v, sp0, spectral, base + 1,
                                   _slot_ahat(sp0, M, zs), side, sides, cache)
                for k in 1:meta.kDim_couple
                    p = (k - 1) * 2
                    spR = _wn_spline(secondary.ibasis, 2, v, k)
                    _free_border_slot!(border, zs + 2 + p, v, spR, spectral,
                                       base + b_iDim + p * b_iDim + 1,
                                       _slot_ahat(spR, M, zs + 1 + p), side, sides, cache)
                    spI = _wn_spline(secondary.ibasis, 3, v, k)
                    _free_border_slot!(border, zs + 3 + p, v, spI, spectral,
                                       base + b_iDim + (p + 1) * b_iDim + 1,
                                       _slot_ahat(spI, M, zs + 2 + p), side, sides, cache)
                end
            end
        end
    end
    return payload
end

"""
    compute_free_border_payload(meta, secondary[, spectral];
                                free_sides = (meta.secondary_side,)) -> InterfacePayload

The secondary's own **free-fit** border coefficients at the interface `meta`, in exactly the
layout, slot order and normalisation of the parent's
[`compute_interface_payload`](@ref)`(meta, primary)`: for every slot that payload fills, the
three border coefficients (secondary basis, the values `apply_interface_payload!` writes into
the R3X `ahat`) that the secondary's fit of its own B-vector would have if the R3X constraint
on the interface side were removed. Slots the parent's payload leaves at zero (wavenumbers
above `meta.kDim_couple` on the Fourier-azimuth grids) are zero here too.

The free fit is the secondary's own spline of that slot (cells, quadrature, filter `l_q`,
radial weight, per-wavenumber axis BC and ring-zero constraints, the BC and border data of
the side that is not freed) with the freed side's BC replaced by R0; it is computed on the
secondary's spline without building a new one. Only `secondary.spectral` (or `spectral`),
the secondary's border data (the per-wavenumber registry, or each spline's `ahat` on the
per-mode grids) and the splines' matrices are read: neither patch is modified.

Because the R3X fit is affine in the border data, a payload blended elementwise,
`(1 - a) .* P.border .+ a .* F.border` with `P` the parent's payload, gives on
[`apply_interface_payload!`](@ref) the same blend of the pinned and the free fits; `a = 1`
(feeding `F` back) reproduces the free fit.

# Arguments
- `meta::PatchInterfaceMetadata`: the interface (`iface.metadata`)
- `secondary::SpringsteelGrid`: the interface's secondary patch (the whole patch grid, not a
  tile)
- `spectral`: the B-coefficients to fit, `secondary.spectral`'s shape; default
  `secondary.spectral`. Pass the patch's B explicitly where `secondary.spectral` does not
  hold it, e.g. after the three-argument tile `splineTransform!(shared, patch, tile)`, which
  overwrites the patch's `spectral` with A-coefficients
- `free_sides`: the sides whose R3X constraint is removed; must include
  `meta.secondary_side`. Default: that side only, so a secondary with two interfaces keeps
  the other side's current border data. Pass `(:left, :right)` to free both (then call once
  per interface, with the same `free_sides`, for the two payloads of the joint free fit)

Per variable: a spline whose interface side is not rank-3 (the payload does not constrain it)
gets the border trio of its own fit. The positivity bound of `SAtransform_bounded!` is not
applied (the free fit is the linear solve). Allocates; supported for every scheme of
[`compute_interface_payload`](@ref) (`:per_mode`: R, RZ, RR, RiRk, RRR; `:reused_2d`: RL,
SL; `:reused_3d`: RLZ, RLR, SLZ, SLR).

# Example
```julia
itf = mg.mpg.interfaces[1]
P = compute_interface_payload(itf.metadata, itf.primary)
F = compute_free_border_payload(itf.metadata, itf.secondary)
P.border .= (1 - a) .* P.border .+ a .* F.border      # relaxed border
apply_interface_payload!(itf.metadata, itf.secondary, P)
gridTransform!(itf.secondary)
```

See also: [`compute_free_border_payload!`](@ref), [`compute_interface_payload`](@ref),
[`apply_interface_payload!`](@ref), [`lerp_payload!`](@ref)
"""
function compute_free_border_payload(meta::PatchInterfaceMetadata,
                                     secondary::SpringsteelGrid,
                                     spectral::AbstractMatrix{Float64} = secondary.spectral;
                                     free_sides = (meta.secondary_side,))
    payload = _allocate_payload(meta)
    compute_free_border_payload!(payload, meta, secondary, spectral; free_sides = free_sides)
    return payload
end

# ── Apply kernels (read payload.border, write secondary) ───────────────────
#
# Apply mirrors the legacy kernels exactly.  In particular, `spline.ahat` is
# *not* zero-filled before writing the 3 border floats: non-border positions
# are zero on first allocation and are the caller's invariant elsewhere.
# Embedded both-sides interfaces rely on this so that a left-side write
# followed by a right-side write deposits *both* sides' borders into the
# registry's per-wavenumber `ahat` buffer.
#
# On the reused-spline grids one spline serves many registry slots, so the
# spline's `ahat` is first loaded from the slot being written (once the grid
# has a registry entry): the slot then keeps the OTHER side's trio. Without
# the load, the second side's apply copied the first side's trio of the LAST
# slot into every slot. On a grid's first apply (no entry yet) the spline is
# used as is, so a single-side registry is built exactly as before.

function _apply_payload_per_mode!(meta::PatchInterfaceMetadata,
                                  secondary::SpringsteelGrid,
                                  payload::InterfacePayload)
    side  = meta.secondary_side
    sdata = reshape(secondary.ibasis.data, :, meta.nvars)   # unify RR/RRR (see fill kernel)
    @inbounds for v in 1:meta.nvars
        for l in 1:meta.n_modes
            sec_spline = sdata[l, v]
            _write_interface_ahat!(sec_spline, view(payload.border, :, l, v), side)
        end
    end
    return nothing
end

function _apply_payload_reused_2d!(meta::PatchInterfaceMetadata,
                                   secondary::SpringsteelGrid,
                                   payload::InterfacePayload)
    side        = meta.secondary_side
    nvars       = meta.nvars
    kDim_couple = meta.kDim_couple
    n_slots_reg = meta.n_slots                 # 2 + 2*kDim_s
    @inbounds for v in 1:nvars
        M = _wavenumber_ahat_matrix(secondary, v)
        sec_spline_k0 = secondary.ibasis.data[1, v]
        _load_slot_ahat!(sec_spline_k0, M, 0)
        _write_interface_ahat!(sec_spline_k0, view(payload.border, :, 1, v), side)
        _set_wavenumber_ahat!(secondary, v, 0, sec_spline_k0.ahat, n_slots_reg)

        for k in 1:kDim_couple
            p = k * 2

            sec_spline_real = secondary.ibasis.data[2, v]
            _load_slot_ahat!(sec_spline_real, M, p)
            _write_interface_ahat!(sec_spline_real,
                                   view(payload.border, :, p + 1, v), side)
            _set_wavenumber_ahat!(secondary, v, p,
                                  sec_spline_real.ahat, n_slots_reg)

            sec_spline_imag = secondary.ibasis.data[3, v]
            _load_slot_ahat!(sec_spline_imag, M, p + 1)
            _write_interface_ahat!(sec_spline_imag,
                                   view(payload.border, :, p + 2, v), side)
            _set_wavenumber_ahat!(secondary, v, p + 1,
                                  sec_spline_imag.ahat, n_slots_reg)
        end
    end
    return nothing
end

function _apply_payload_reused_3d!(meta::PatchInterfaceMetadata,
                                   secondary::SpringsteelGrid,
                                   payload::InterfacePayload)
    side        = meta.secondary_side
    nvars       = meta.nvars
    b_kDim      = meta.b_kDim
    kDim_couple = meta.kDim_couple
    kDim_s      = meta.kDim_s
    slots_per_z = 1 + 2 * kDim_s
    n_slots_reg = meta.n_slots                 # b_kDim * slots_per_z
    @inbounds for v in 1:nvars
        M = _wavenumber_ahat_matrix(secondary, v)
        for z_b in 1:b_kDim
            z_slot_base = (z_b - 1) * slots_per_z

            sec_spline_k0 = secondary.ibasis.data[1, v]
            _load_slot_ahat!(sec_spline_k0, M, z_slot_base)
            _write_interface_ahat!(sec_spline_k0,
                                   view(payload.border, :, z_slot_base + 1, v), side)
            _set_wavenumber_ahat!(secondary, v, z_slot_base + 0,
                                  sec_spline_k0.ahat, n_slots_reg)

            for k in 1:kDim_couple
                p = (k - 1) * 2
                slot_real = z_slot_base + 1 + p

                sec_spline_real = secondary.ibasis.data[2, v]
                _load_slot_ahat!(sec_spline_real, M, slot_real)
                _write_interface_ahat!(sec_spline_real,
                                       view(payload.border, :, slot_real + 1, v), side)
                _set_wavenumber_ahat!(secondary, v, slot_real,
                                      sec_spline_real.ahat, n_slots_reg)

                slot_imag = slot_real + 1
                sec_spline_imag = secondary.ibasis.data[3, v]
                _load_slot_ahat!(sec_spline_imag, M, slot_imag)
                _write_interface_ahat!(sec_spline_imag,
                                       view(payload.border, :, slot_imag + 1, v), side)
                _set_wavenumber_ahat!(secondary, v, slot_imag,
                                      sec_spline_imag.ahat, n_slots_reg)
            end
        end
    end
    return nothing
end

"""
    apply_interface_payload!(meta, secondary, payload)

Apply a coupled-border `payload` to `secondary`.  Mirrors the writes that
[`update_interface!`](@ref) used to perform — `spline.ahat` borders for
per-mode grids, plus the per-wavenumber registry for reused-spline grids.

The payload's scheme/side/nvars/n_slots must match `meta`.
"""
function apply_interface_payload!(meta::PatchInterfaceMetadata,
                                  secondary::SpringsteelGrid,
                                  payload::InterfacePayload)
    payload.side    === meta.secondary_side || throw(ArgumentError(
        "Payload side :$(payload.side) ≠ metadata secondary_side :$(meta.secondary_side)"))
    payload.scheme  === meta.scheme || throw(ArgumentError(
        "Payload scheme :$(payload.scheme) ≠ metadata scheme :$(meta.scheme)"))
    payload.nvars   == meta.nvars || throw(ArgumentError(
        "Payload nvars $(payload.nvars) ≠ metadata nvars $(meta.nvars)"))
    payload.n_slots == meta.n_slots || throw(ArgumentError(
        "Payload n_slots $(payload.n_slots) ≠ metadata n_slots $(meta.n_slots)"))
    if meta.scheme === :per_mode
        _apply_payload_per_mode!(meta, secondary, payload)
    elseif meta.scheme === :reused_2d
        _apply_payload_reused_2d!(meta, secondary, payload)
    else  # :reused_3d
        _apply_payload_reused_3d!(meta, secondary, payload)
    end
    return nothing
end

"""
    update_interface!(iface::PatchInterface)

Transfer spectral coefficients from the primary patch to the secondary patch
at the interface.

Equivalent to `compute_interface_payload!` followed by `apply_interface_payload!`,
using the preallocated payload buffer on `iface`.  Single-process callers
should keep using `update_interface!`; distributed drivers should split the
two halves and ship the [`InterfacePayload`](@ref) over the wire.

Must be called after `gridTransform!` on the primary and before
`gridTransform!` on the secondary.

# Example
```julia
gridTransform!(primary)
update_interface!(iface)
gridTransform!(secondary)
```

See also: [`compute_interface_payload`](@ref), [`apply_interface_payload!`](@ref),
[`PatchInterface`](@ref), [`multiGridTransform!`](@ref)
"""
function update_interface!(iface::PatchInterface)
    meta = iface.metadata
    compute_interface_payload!(iface._payload_buf, meta, iface.primary;
                               _a_extract=iface._a_extract,
                               _a_border=iface._a_border)
    apply_interface_payload!(meta, iface.secondary, iface._payload_buf)
    return nothing
end

# ────────────────────────────────────────────────────────────────────────────
# MultiPatchGrid
# ────────────────────────────────────────────────────────────────────────────

"""
    MultiPatchGrid

Container for a set of connected patches and their interfaces.  Stores a
topologically sorted transform order so that primary patches are always
transformed before their dependents.

# Fields
- `patches::Vector{<:SpringsteelGrid}` — all patches in the multi-patch system
- `interfaces::Vector{PatchInterface}` — all inter-patch connections
- `transform_order::Vector{Vector{Int}}` — topological layers of patch indices

See also: [`PatchInterface`](@ref), [`multiGridTransform!`](@ref),
[`PatchChain`](@ref), [`PatchEmbedded`](@ref)
"""
struct MultiPatchGrid
    patches::Vector{<:SpringsteelGrid}
    interfaces::Vector{<:PatchInterface}
    transform_order::Vector{Vector{Int}}
    # Precomputed objectid → patch index for use by multiGridTransform!.
    # Built once at construction; avoids per-call Dict allocation.
    _patch_idx_map::Dict{UInt, Int}
end

"""
    _patch_index(mpg, grid) -> Int

Find the index of `grid` in `mpg.patches` by identity (===).
"""
function _patch_index(mpg::MultiPatchGrid, grid::SpringsteelGrid)
    for (i, p) in enumerate(mpg.patches)
        if p === grid
            return i
        end
    end
    throw(ArgumentError("Grid not found in MultiPatchGrid"))
end

"""
    _topological_sort(patches, interfaces) -> Vector{Vector{Int}}

Compute a topological ordering of patches based on interface dependencies.
Returns layers: patches in each layer can be transformed in parallel;
later layers depend on earlier ones.

Throws an error if a cycle is detected (a patch cannot be both primary and
secondary in a way that creates circular dependencies).
"""
function _topological_sort(patches::Vector{<:SpringsteelGrid},
                           interfaces::Vector{<:PatchInterface})
    n = length(patches)

    # Build index lookup
    idx_map = Dict{UInt, Int}()
    for (i, p) in enumerate(patches)
        idx_map[objectid(p)] = i
    end

    # Build dependency graph: secondary depends on primary
    deps = [Set{Int}() for _ in 1:n]
    for iface in interfaces
        p_idx = get(idx_map, objectid(iface.primary), 0)
        s_idx = get(idx_map, objectid(iface.secondary), 0)
        if p_idx == 0
            throw(ArgumentError("Interface primary patch not found in patches list"))
        end
        if s_idx == 0
            throw(ArgumentError("Interface secondary patch not found in patches list"))
        end
        push!(deps[s_idx], p_idx)
    end

    # Kahn's algorithm
    in_degree = [length(d) for d in deps]
    layers = Vector{Vector{Int}}()
    remaining = Set(1:n)

    while !isempty(remaining)
        # Find all patches with no remaining dependencies
        layer = Int[]
        for i in remaining
            if in_degree[i] == 0
                push!(layer, i)
            end
        end

        if isempty(layer)
            throw(ArgumentError(
                "Cycle detected in patch dependencies — cannot determine transform order"))
        end

        sort!(layer)
        push!(layers, layer)

        for i in layer
            delete!(remaining, i)
            # Remove this node from all dependents
            for j in remaining
                if i in deps[j]
                    in_degree[j] -= 1
                end
            end
        end
    end

    return layers
end

"""
    MultiPatchGrid(patches, interfaces)

Construct a `MultiPatchGrid` with automatic topological ordering.

All patches referenced by interfaces must be in the `patches` vector.
Throws an error if circular dependencies are detected.
"""
function MultiPatchGrid(patches::Vector{<:SpringsteelGrid},
                        interfaces::Vector{<:PatchInterface})
    transform_order = _topological_sort(patches, interfaces)
    idx_map = Dict{UInt, Int}()
    for (i, p) in enumerate(patches)
        idx_map[objectid(p)] = i
    end
    return MultiPatchGrid(patches, interfaces, transform_order, idx_map)
end

"""
    multiGridTransform!(mpg::MultiPatchGrid)

Perform a coupled inverse transform across all patches in topological order.

For each layer:
1. Call `gridTransform!` on all patches in the layer (independent)
2. Transfer interface coefficients for interfaces whose primary is in this layer

This ensures that primary patches are fully transformed before their
coefficients are read by `update_interface!`.

# Example
```julia
# Forward transform on all patches first
spectralTransform!(mpg.patches[1])
spectralTransform!(mpg.patches[2])
spectralTransform!(mpg.patches[3])

# Coupled inverse transform
multiGridTransform!(mpg)
```

See also: [`MultiPatchGrid`](@ref), [`update_interface!`](@ref)
"""
function multiGridTransform!(mpg::MultiPatchGrid)
    idx_map = mpg._patch_idx_map
    for layer in mpg.transform_order
        # Transform all patches in this layer
        for idx in layer
            gridTransform!(mpg.patches[idx])
        end

        # Transfer interfaces where primary is in this layer
        for iface in mpg.interfaces
            p_idx = idx_map[objectid(iface.primary)]
            if p_idx in layer
                update_interface!(iface)
            end
        end
    end
    return nothing
end

# ────────────────────────────────────────────────────────────────────────────
# Topology constructors
# ────────────────────────────────────────────────────────────────────────────

"""
    PatchChain(grids; dimension=:i)

Create a `MultiPatchGrid` from a sequence of grids connected end-to-end.

Grids are provided in spatial order (e.g., left to right).  At each interface
between adjacent grids, the coarser grid is automatically selected as primary
(R0 BC side) and the finer grid as secondary (R3X BC side).  For 1:1 ratio
(same resolution), the left grid is primary by convention.

Supports asymmetric refinement chains like `8-4-2-1-2-4-8` DX, where the
primary/secondary direction flips at the finest grid.

# Arguments
- `grids::Vector{<:SpringsteelGrid}`: Two or more grids in spatial order.
- `dimension::Symbol=:i`: Connected dimension (`:i` only for now).

# BC requirements
- At each interface: the primary side must have R0, the secondary side R3X.
- End grids may have any user-chosen BCs on their outer (non-interface) edges.

# Example
```julia
# 3-grid chain: coarse — fine — coarse
mpg = PatchChain([left_grid, center_grid, right_grid])
multiGridTransform!(mpg)

# 7-grid chain: 8-4-2-1-2-4-8 DX
mpg = PatchChain([g8a, g4a, g2a, g1, g2b, g4b, g8b])
```

See also: [`PatchEmbedded`](@ref), [`PatchInterface`](@ref), [`MultiPatchGrid`](@ref)
"""
function PatchChain(grids::Vector{<:SpringsteelGrid}; dimension::Symbol=:i)
    n = length(grids)
    if n < 2
        throw(ArgumentError("PatchChain requires at least 2 grids, got $n"))
    end

    interfaces = PatchInterface[]
    for k in 1:(n-1)
        DX_left = _get_spline_DX(grids[k], dimension)
        DX_right = _get_spline_DX(grids[k+1], dimension)

        if DX_left >= DX_right
            # Left is coarser (or same resolution) → left is primary
            primary = grids[k]
            secondary = grids[k+1]
            primary_side = :right
            secondary_side = :left
        else
            # Right is coarser → right is primary
            primary = grids[k+1]
            secondary = grids[k]
            primary_side = :left
            secondary_side = :right
        end

        push!(interfaces, PatchInterface(primary, secondary,
                                         primary_side, secondary_side, dimension))
    end

    return MultiPatchGrid(grids, _narrow(interfaces))
end

_narrow(v::Vector{T}) where {T} = identity.(v)

"""
    PatchEmbedded(grids; dimension=:i)

Create a `MultiPatchGrid` from a sequence of grids nested inside each other.

Grids are provided from outermost to innermost.  Each inner grid is spatially
contained within its predecessor and receives R3X boundary data from it on
both sides.  The outermost grid keeps its user-specified BCs.

All inner grids must have strictly finer resolution than their parent
(1:1 ratio is not allowed for embedded patches).

# Arguments
- `grids::Vector{<:SpringsteelGrid}`: Two or more grids, outermost first.
- `dimension::Symbol=:i`: Connected dimension (`:i` only for now).

# BC requirements
- Inner grids must have R3X on both sides in the connected dimension.
- The outermost grid may have any user-chosen BCs.

# Example
```julia
# 2-level embedding
mpg = PatchEmbedded([coarse_grid, fine_grid])

# 3-level embedding
mpg = PatchEmbedded([coarse_grid, medium_grid, fine_grid])
multiGridTransform!(mpg)
```

See also: [`PatchChain`](@ref), [`PatchInterface`](@ref), [`MultiPatchGrid`](@ref)
"""
function PatchEmbedded(grids::Vector{<:SpringsteelGrid}; dimension::Symbol=:i)
    n = length(grids)
    if n < 2
        throw(ArgumentError("PatchEmbedded requires at least 2 grids, got $n"))
    end

    interfaces = PatchInterface[]
    for k in 1:(n-1)
        outer = grids[k]
        inner = grids[k+1]

        # Verify strict refinement (no 1:1)
        DX_outer = _get_spline_DX(outer, dimension)
        DX_inner = _get_spline_DX(inner, dimension)
        ratio = DX_outer / DX_inner
        tol = 1e-12 * max(DX_outer, DX_inner)
        if abs(ratio - 1.0) < tol
            throw(ArgumentError(
                "PatchEmbedded requires refinement at each level. " *
                "Grids $k and $(k+1) have the same resolution (DX=$DX_outer)"))
        end

        # Create left and right interfaces (both stacked)
        push!(interfaces, PatchInterface(outer, inner, :right, :left, dimension;
                                         is_stacked=true))
        push!(interfaces, PatchInterface(outer, inner, :left, :right, dimension;
                                         is_stacked=true))
    end

    return MultiPatchGrid(grids, _narrow(interfaces))
end

# ────────────────────────────────────────────────────────────────────────────
# SpringsteelMultiGrid and createMultiGrid factory
# ────────────────────────────────────────────────────────────────────────────

"""
    SpringsteelMultiGrid <: AbstractMultiGrid

High-level multi-patch grid container, analogous to `SpringsteelGrid` for single
grids.  Wraps a [`MultiPatchGrid`](@ref) (low-level typed internals) plus the
construction config Dict for serialization and query.

Created by [`createMultiGrid`](@ref).

# Fields
- `config::Dict{Symbol, Any}` — construction configuration
- `mpg::MultiPatchGrid` — patches, interfaces, and topological transform order
"""
struct SpringsteelMultiGrid <: AbstractMultiGrid
    config::Dict{Symbol, Any}
    mpg::MultiPatchGrid
end

function spectralTransform!(mg::SpringsteelMultiGrid)
    for p in mg.mpg.patches
        spectralTransform!(p)
    end
    return nothing
end

function multiGridTransform!(mg::SpringsteelMultiGrid)
    multiGridTransform!(mg.mpg)
    return nothing
end

# ── Config validation ─────────────────────────────────────────────────────

const _REQUIRED_KEYS = Set([:topology, :geometry, :cells, :vars, :BCL, :BCR])
const _CYLINDRICAL_GEOMETRIES = Set(["RL", "RLZ", "SL", "SLZ", "RLR", "SLR"])

# Geometries whose non-i axes are cubic B-splines the user must size. Only the
# i-direction is decomposed across patches, so these axes are shared by every
# patch and read once from `config`. They have no sensible default domain, so
# createMultiGrid requires them explicitly rather than falling back to the
# kwdef jMax=2π / Fourier-periodic defaults (which are meaningless on a spline).
_needs_spline_j(geom::String) = geom in ("RR", "RRR", "Spline2D")
_needs_spline_k(geom::String) = geom in ("RRR", "RiRk", "RLR", "SLR")

# Require a spline axis' domain bounds and a cell/gridpoint count in `config`.
function _require_spline_axis(config, minkey, maxkey, cellkey, dimkey, geometry, axis)
    (haskey(config, minkey) && haskey(config, maxkey)) || throw(ArgumentError(
        "Geometry \"$geometry\" has a cubic B-spline $axis-axis, which is shared across " *
        "all i-patches; createMultiGrid requires :$minkey and :$maxkey."))
    (haskey(config, cellkey) || haskey(config, dimkey)) || throw(ArgumentError(
        "Geometry \"$geometry\" has a cubic B-spline $axis-axis; createMultiGrid requires " *
        ":$cellkey (or :$dimkey)."))
end

# Copy the shared (non-i) axis kwargs into a patch's gp_kwargs. Spline j/k axes
# are required (validated up front) and default to natural BCs; a Chebyshev
# k-axis (RLZ/SLZ) keeps the legacy optional `kDim>0` behaviour.
function _fill_shared_axis_kwargs!(gp_kwargs, config, geometry, vars)
    if _needs_spline_j(geometry)
        gp_kwargs[:jMin] = Float64(config[:jMin])
        gp_kwargs[:jMax] = Float64(config[:jMax])
        haskey(config, :num_cells_j) && (gp_kwargs[:num_cells_j] = Int(config[:num_cells_j]))
        haskey(config, :jDim)        && (gp_kwargs[:jDim]        = Int(config[:jDim]))
        gp_kwargs[:BCU] = get(config, :BCU, Dict(k => NaturalBC() for k in keys(vars)))
        gp_kwargs[:BCD] = get(config, :BCD, Dict(k => NaturalBC() for k in keys(vars)))
    end
    if _needs_spline_k(geometry)
        gp_kwargs[:kMin] = Float64(config[:kMin])
        gp_kwargs[:kMax] = Float64(config[:kMax])
        haskey(config, :num_cells_k) && (gp_kwargs[:num_cells_k] = Int(config[:num_cells_k]))
        haskey(config, :kDim)        && (gp_kwargs[:kDim]        = Int(config[:kDim]))
        gp_kwargs[:BCB] = get(config, :BCB, Dict(k => NaturalBC() for k in keys(vars)))
        gp_kwargs[:BCT] = get(config, :BCT, Dict(k => NaturalBC() for k in keys(vars)))
    elseif get(config, :kDim, 0) > 0
        # Chebyshev k-axis (RLZ/SLZ): optional, gridpoint-sized.
        gp_kwargs[:kMin] = get(config, :kMin, 0.0)
        gp_kwargs[:kMax] = get(config, :kMax, 0.0)
        gp_kwargs[:kDim] = config[:kDim]
        BCB = get(config, :BCB, Dict{String,Any}())
        BCT = get(config, :BCT, Dict{String,Any}())
        isempty(BCB) || (gp_kwargs[:BCB] = BCB)
        isempty(BCT) || (gp_kwargs[:BCT] = BCT)
    end
    return gp_kwargs
end

function _validate_multigrid_config(config::Dict{Symbol, Any})
    for key in _REQUIRED_KEYS
        haskey(config, key) || throw(ArgumentError("Missing required config key: :$key"))
    end
    topology = config[:topology]
    topology in (:chain, :embedded) ||
        throw(ArgumentError("Unknown topology: $topology. Must be :chain or :embedded"))

    if topology == :chain
        haskey(config, :boundaries) ||
            throw(ArgumentError("Chain topology requires :boundaries key"))
        boundaries = config[:boundaries]
        length(boundaries) >= 3 ||
            throw(ArgumentError("Chain requires at least 3 boundaries (2 patches), got $(length(boundaries))"))
        issorted(boundaries; lt = <) ||
            throw(ArgumentError("Boundaries must be strictly increasing"))
    elseif topology == :embedded
        haskey(config, :domains) ||
            throw(ArgumentError("Embedded topology requires :domains key"))
        domains = config[:domains]
        length(domains) >= 2 ||
            throw(ArgumentError("Embedded requires at least 2 domains, got $(length(domains))"))
    end

    cells = config[:cells]
    if cells isa Integer
        cells > 0 || throw(ArgumentError("cells must be positive, got $cells"))
    elseif cells isa Vector
        all(c -> c > 0, cells) || throw(ArgumentError("All cell counts must be positive"))
    else
        throw(ArgumentError("cells must be Int or Vector{Int}, got $(typeof(cells))"))
    end

    # Cartesian spline j/k axes are shared across patches and must be sized.
    geometry = config[:geometry]::String
    _needs_spline_j(geometry) &&
        _require_spline_axis(config, :jMin, :jMax, :num_cells_j, :jDim, geometry, "j")
    _needs_spline_k(geometry) &&
        _require_spline_axis(config, :kMin, :kMax, :num_cells_k, :kDim, geometry, "k")

    npatches = topology == :chain ? length(config[:boundaries]) - 1 : length(config[:domains])
    _validate_ring_cap_config(config, npatches)
end

# ── patchOffsetL computation ──────────────────────────────────────────────

function _compute_patch_offsets(geometry::String, boundaries::Vector{Float64},
                                cells_vec::Vector{Int}, mubar::Int)
    N = length(cells_vec)
    offsets = zeros(Int, N)
    if geometry in _CYLINDRICAL_GEOMETRIES
        cumulative = 0
        if boundaries[1] > 0
            DX_first = (boundaries[2] - boundaries[1]) / cells_vec[1]
            cumulative = round(Int, boundaries[1] / DX_first) * mubar
        end
        for k in 1:N
            offsets[k] = cumulative
            cumulative += cells_vec[k] * mubar
        end
    end
    return offsets
end

# ── Chain factory ─────────────────────────────────────────────────────────

function _create_chain(config::Dict{Symbol, Any})
    geometry = config[:geometry]::String
    boundaries = Float64.(config[:boundaries])
    N = length(boundaries) - 1
    cells_input = config[:cells]
    cells_vec = cells_input isa Integer ? fill(cells_input, N) : Int.(cells_input)
    length(cells_vec) == N ||
        throw(ArgumentError("cells vector length $(length(cells_vec)) != $N patches"))

    vars = config[:vars]::Dict
    BCL_outer = config[:BCL]::Dict
    BCR_outer = config[:BCR]::Dict
    mubar = get(config, :mubar, 3)::Int
    l_q = get(config, :l_q, Dict("default" => 2.0))

    # Compute DX per patch and validate ratios
    DX = [(boundaries[k+1] - boundaries[k]) / cells_vec[k] for k in 1:N]
    for k in 1:(N-1)
        ratio = max(DX[k], DX[k+1]) / min(DX[k], DX[k+1])
        tol = 1e-10 * max(DX[k], DX[k+1])
        (abs(ratio - 1.0) < tol || abs(ratio - 2.0) < tol) ||
            throw(ArgumentError(
                "Adjacent DX ratio between patches $k and $(k+1) is $(round(ratio, digits=4)):1, " *
                "must be 1:1 or 2:1. DX[$k]=$(DX[k]), DX[$(k+1)]=$(DX[k+1])"))
    end

    # Determine primary/secondary at each interface → assign BCs
    bc_left  = Vector{Dict}(undef, N)
    bc_right = Vector{Dict}(undef, N)
    for k in 1:N
        bc_left[k]  = Dict(key => NaturalBC() for key in keys(vars))
        bc_right[k] = Dict(key => NaturalBC() for key in keys(vars))
    end
    for k in 1:(N-1)
        if DX[k] >= DX[k+1]
            bc_left[k+1] = Dict(key => FixedBC() for key in keys(vars))
        else
            bc_right[k] = Dict(key => FixedBC() for key in keys(vars))
        end
    end

    # Override outer BCs with user-specified values
    bc_left[1]  = BCL_outer
    bc_right[N] = BCR_outer

    # Compute patchOffsetL for cylindrical/spherical geometries
    offsets = _compute_patch_offsets(geometry, boundaries, cells_vec, mubar)

    # Optional shared params
    quadrature = get(config, :quadrature, :gauss)
    fourier_filter = get(config, :fourier_filter, Dict{String,Any}())
    chebyshev_filter = get(config, :chebyshev_filter, Dict{String,Any}())
    spline_filter = get(config, :spline_filter, Dict{String,Any}())
    positivity = get(config, :positivity, Dict{String,Any}())
    max_wavenumber = get(config, :max_wavenumber, Dict("default" => -1))

    grids = SpringsteelGrid[]
    for k in 1:N
        gp_kwargs = Dict{Symbol, Any}(
            :geometry       => geometry,
            :iMin           => boundaries[k],
            :iMax           => boundaries[k+1],
            :num_cells      => cells_vec[k],
            :mubar          => mubar,
            :quadrature     => quadrature,
            :l_q            => l_q,
            :BCL            => bc_left[k],
            :BCR            => bc_right[k],
            :vars           => vars,
            :max_wavenumber => max_wavenumber,
            :fourier_filter => fourier_filter,
            :chebyshev_filter => chebyshev_filter,
            :spline_filter  => spline_filter,
            :positivity     => positivity,
        )
        if offsets[k] > 0
            gp_kwargs[:patchOffsetL] = offsets[k]
        end
        k == 1 && _fill_axis_wavenumber_kwargs!(gp_kwargs, config)
        _fill_ring_cap_kwargs!(gp_kwargs, config, k)
        _fill_shared_axis_kwargs!(gp_kwargs, config, geometry, vars)
        gp = SpringsteelGridParameters(; gp_kwargs...)
        push!(grids, createGrid(gp))
    end

    return PatchChain(grids)
end

# The axis treatment of the Fourier-azimuth cylinders (`wavenumber_cut`, `BCL_wavenumber`,
# `axis_regularity`) goes to the FIRST patch only: it is the one whose left edge carries the
# user's BCL (the axis, when the chain or nest starts at r = 0). Every other patch's left edge
# is an interface with an inhomogeneous R3X BC, which those keys refuse; their wavenumber fits
# stay ordinary.
function _fill_axis_wavenumber_kwargs!(gp_kwargs::Dict{Symbol,Any}, config::Dict{Symbol,Any})
    for key in (:wavenumber_cut, :BCL_wavenumber, :axis_regularity)
        haskey(config, key) && (gp_kwargs[key] = config[key])
    end
    return gp_kwargs
end

# The ring cap (`max_ring_points`, `capped_ring_layout`): one value for every patch (a scalar), or
# one value per patch (a vector or tuple, in patch order). Each patch applies its value to its own
# global ring index (patchOffsetL). The scalar path is the original one, unchanged.
_per_patch_value(x) = x isa Union{AbstractVector, Tuple}

function _fill_ring_cap_kwargs!(gp_kwargs::Dict{Symbol,Any}, config::Dict{Symbol,Any}, k::Int)
    if haskey(config, :max_ring_points)
        cap = config[:max_ring_points]
        gp_kwargs[:max_ring_points] = _per_patch_value(cap) ? Int(cap[k]) : Int(cap)
    end
    if haskey(config, :capped_ring_layout)
        lay = config[:capped_ring_layout]
        gp_kwargs[:capped_ring_layout] = _per_patch_value(lay) ? Symbol(lay[k]) : Symbol(lay)
    end
    return gp_kwargs
end

# Per-patch ring caps: one entry per patch, each a valid cap (0, or a multiple of 4 that is at
# least 8) or a known layout. Scalars are left to the per-patch validation, as before.
function _validate_ring_cap_config(config::Dict{Symbol,Any}, npatches::Int)
    if haskey(config, :max_ring_points) && _per_patch_value(config[:max_ring_points])
        caps = config[:max_ring_points]
        length(caps) == npatches || throw(ArgumentError(
            ":max_ring_points has $(length(caps)) entries for $npatches patches: give one value " *
            "for the whole multigrid, or one value per patch (in patch order)."))
        for (k, cap) in enumerate(caps)
            ok = cap isa Integer && (cap == 0 || (cap >= 8 && cap % 4 == 0))
            ok || throw(ArgumentError(
                ":max_ring_points for patch $k is $(repr(cap)): each entry must be 0 (no cap) or " *
                "an integer multiple of 4 that is at least 8."))
        end
    end
    if haskey(config, :capped_ring_layout) && _per_patch_value(config[:capped_ring_layout])
        lays = config[:capped_ring_layout]
        length(lays) == npatches || throw(ArgumentError(
            ":capped_ring_layout has $(length(lays)) entries for $npatches patches: give one value " *
            "for the whole multigrid, or one value per patch (in patch order)."))
        for (k, lay) in enumerate(lays)
            ok = lay isa Union{Symbol, AbstractString} && Symbol(lay) in _CAPPED_RING_LAYOUTS
            ok || throw(ArgumentError(
                ":capped_ring_layout for patch $k is $(repr(lay)): use one of $(_CAPPED_RING_LAYOUTS)."))
        end
    end
    return nothing
end

# ── Embedded factory ──────────────────────────────────────────────────────

function _create_embedded(config::Dict{Symbol, Any})
    geometry = config[:geometry]::String
    domains = config[:domains]
    N = length(domains)
    cells_input = config[:cells]
    cells_vec = cells_input isa Integer ? fill(cells_input, N) : Int.(cells_input)
    length(cells_vec) == N ||
        throw(ArgumentError("cells vector length $(length(cells_vec)) != $N domains"))

    vars = config[:vars]::Dict
    BCL_outer = config[:BCL]::Dict
    BCR_outer = config[:BCR]::Dict
    mubar = get(config, :mubar, 3)::Int
    l_q = get(config, :l_q, Dict("default" => 2.0))

    # Validate containment
    for k in 2:N
        p_min, p_max = Float64(domains[k-1][1]), Float64(domains[k-1][2])
        c_min, c_max = Float64(domains[k][1]), Float64(domains[k][2])
        (c_min >= p_min && c_max <= p_max) ||
            throw(ArgumentError(
                "Domain $k ($c_min, $c_max) not contained in domain $(k-1) ($p_min, $p_max)"))
    end

    # Validate strict refinement
    DX = [(Float64(domains[k][2]) - Float64(domains[k][1])) / cells_vec[k] for k in 1:N]
    for k in 2:N
        ratio = DX[k-1] / DX[k]
        tol = 1e-10 * max(DX[k-1], DX[k])
        abs(ratio - 1.0) < tol &&
            throw(ArgumentError(
                "Embedded requires strict refinement. Domains $(k-1) and $k have same DX=$(DX[k])"))
    end

    # Assign BCs
    bc_left  = Vector{Dict}(undef, N)
    bc_right = Vector{Dict}(undef, N)
    bc_left[1]  = BCL_outer
    bc_right[1] = BCR_outer
    for k in 2:N
        bc_left[k]  = Dict(key => FixedBC() for key in keys(vars))
        bc_right[k] = Dict(key => FixedBC() for key in keys(vars))
    end

    # patchOffsetL — use outermost domain start as reference
    boundaries_flat = Float64[Float64(domains[k][1]) for k in 1:N]
    push!(boundaries_flat, Float64(domains[N][2]))
    offsets = _compute_patch_offsets(geometry, boundaries_flat, cells_vec, mubar)

    # Optional shared params
    quadrature = get(config, :quadrature, :gauss)
    fourier_filter = get(config, :fourier_filter, Dict{String,Any}())
    chebyshev_filter = get(config, :chebyshev_filter, Dict{String,Any}())
    spline_filter = get(config, :spline_filter, Dict{String,Any}())
    positivity = get(config, :positivity, Dict{String,Any}())
    max_wavenumber = get(config, :max_wavenumber, Dict("default" => -1))

    grids = SpringsteelGrid[]
    for k in 1:N
        gp_kwargs = Dict{Symbol, Any}(
            :geometry       => geometry,
            :iMin           => Float64(domains[k][1]),
            :iMax           => Float64(domains[k][2]),
            :num_cells      => cells_vec[k],
            :mubar          => mubar,
            :quadrature     => quadrature,
            :l_q            => l_q,
            :BCL            => bc_left[k],
            :BCR            => bc_right[k],
            :vars           => vars,
            :max_wavenumber => max_wavenumber,
            :fourier_filter => fourier_filter,
            :chebyshev_filter => chebyshev_filter,
            :spline_filter  => spline_filter,
            :positivity     => positivity,
        )
        if offsets[k] > 0
            gp_kwargs[:patchOffsetL] = offsets[k]
        end
        k == 1 && _fill_axis_wavenumber_kwargs!(gp_kwargs, config)
        _fill_ring_cap_kwargs!(gp_kwargs, config, k)
        _fill_shared_axis_kwargs!(gp_kwargs, config, geometry, vars)
        gp = SpringsteelGridParameters(; gp_kwargs...)
        push!(grids, createGrid(gp))
    end

    return PatchEmbedded(grids)
end

# ── Public factory ────────────────────────────────────────────────────────

"""
    createMultiGrid(config::Dict{Symbol, Any}) -> SpringsteelMultiGrid

Construct a multi-patch grid from a configuration dictionary.

Auto-computes interface BCs (NaturalBC for primary sides, FixedBC for secondary),
patchOffsetL for cylindrical/spherical geometries, and validates DX ratios.

Only the **i-direction** is decomposed across patches. Geometries with additional
cubic B-spline axes (`"RR"`, `"RRR"`) share those axes across every patch, and because a
spline axis has no sensible default domain it must be sized explicitly (see below).
2-D/3-D patch decomposition is not supported.

# Required keys
- `:topology` — `:chain` or `:embedded`
- `:geometry` — `"R"`, `"RL"`, `"RLZ"`, `"RLR"`, `"SL"`, `"SLZ"`, `"RR"`, `"RRR"`, `"RiRk"`
- `:cells` — `Int` (all equal) or `Vector{Int}` (per-patch)
- `:vars` — variable map
- `:BCL`, `:BCR` — outer i-BCs (per-variable Dict, required)

# Optional keys (forwarded to `SpringsteelGridParameters`)
- `:mubar` (default 3), `:l_q`, `:quadrature`, `:max_wavenumber`, `:fourier_filter`,
  `:chebyshev_filter`, `:spline_filter`, `:positivity` — every patch
- `:max_ring_points`, `:capped_ring_layout` — the azimuthal ring cap of the Fourier-azimuth
  cylinders (RL, RLZ, RLR). A scalar applies to every patch; a vector (or tuple) gives one
  value per patch, in patch order (`0` = no cap for that patch). Each patch applies its own
  value to its own global ring index (`patchOffsetL`). An interface couples the wavenumbers
  the secondary's rings carry: the ones above them are not sent, and the ones the secondary
  carries but the primary does not are held at zero at the interface (the primary's value).
  See "Per-patch ring caps" in the multipatch docs.
- `:wavenumber_cut`, `:BCL_wavenumber`, `:axis_regularity` — the axis treatment of the
  Fourier-azimuth cylinders; the first patch only (the one whose left edge carries `:BCL`)

# Required for spline-j geometries (`"RR"`, `"RRR"`)
- `:jMin`, `:jMax` and either `:num_cells_j` or `:jDim` — the shared spline j-axis
- `:BCU`, `:BCD` — j-BCs (optional; default `NaturalBC`)

# Required for spline-k geometries (`"RRR"`, `"RiRk"`)
- `:kMin`, `:kMax` and either `:num_cells_k` or `:kDim` — the shared spline k-axis
- `:BCB`, `:BCT` — k-BCs (optional; default `NaturalBC`)

# Chain: `:boundaries => [x₁, x₂, ..., xₙ₊₁]` (N+1 values → N patches)
# Embedded: `:domains => [(min₁,max₁), ..., (minₙ,maxₙ)]` (outermost first)

# Example (chain of RL patches)
```julia
mg = createMultiGrid(Dict(
    :topology   => :chain,
    :geometry   => "RL",
    :boundaries => [0.0, 50.0, 75.0],
    :cells      => 10,
    :vars       => Dict("u" => 1),
    :BCL        => Dict("u" => NaturalBC()),
    :BCR        => Dict("u" => NaturalBC())))
spectralTransform!(mg)
multiGridTransform!(mg)
```

# Example (stepped RL annuli: a constant ring count per patch, doubling outward)
```julia
mg = createMultiGrid(Dict(
    :topology        => :chain,
    :geometry        => "RL",
    :boundaries      => [8.0, 16.0, 32.0, 64.0],   # DX 1, 2, 4
    :cells           => 8,
    :max_ring_points => [16, 32, 64],              # every ring of patch k has caps[k] points
    :vars            => Dict("u" => 1),
    :BCL             => Dict("u" => NaturalBC()),
    :BCR             => Dict("u" => NaturalBC())))
```

# Example (chain of RR patches — i decomposed, j shared)
```julia
mg = createMultiGrid(Dict(
    :topology    => :chain,
    :geometry    => "RR",
    :boundaries  => [0.0, 50.0, 100.0],
    :cells       => 8,
    :jMin        => 0.0, :jMax => 40.0, :num_cells_j => 8,
    :vars        => Dict("u" => 1),
    :BCL         => Dict("u" => NaturalBC()),
    :BCR         => Dict("u" => NaturalBC())))
```

See also: [`SpringsteelMultiGrid`](@ref), [`PatchChain`](@ref), [`PatchEmbedded`](@ref)
"""
function createMultiGrid(config::Dict{Symbol, Any};
                         embedded_in::Union{Nothing, SpringsteelGrid} = nothing)
    _validate_multigrid_config(config)
    topology = config[:topology]
    if topology == :chain
        mpg = _create_chain(config)
    elseif topology == :embedded
        mpg = _create_embedded(config)
    else
        throw(ArgumentError("Unknown topology: $topology"))
    end
    cfg = copy(config)
    if embedded_in !== nothing
        cfg[:embedded_in] = embedded_in
    end
    return SpringsteelMultiGrid(cfg, mpg)
end

# ────────────────────────────────────────────────────────────────────────────
# Temporal nesting support: payload time-interpolation + collar evaluation
# ────────────────────────────────────────────────────────────────────────────
#
# Two-way nesting à la DeMaria et al. (1992, MWR) / Ooyama (2001, JAS):
#
# - Coarse→fine: the fine patch's R3X border trio comes from the coarse
#   amplitudes at the interface node (COUPLING_MATRIX_2X).  When the fine
#   patch subcycles with a smaller timestep, the coarse trio is linearly
#   interpolated in time between the bracketing coarse steps
#   (`lerp_payload!`).
# - Fine→coarse: NOT a boundary condition.  The coarse patch extends one
#   coarse cell past the interface into the fine domain (the "collar"); its
#   Galerkin load integrals there are evaluated from the fine-mesh
#   representation.  `evaluate_grid_ipoints` provides those fine-mesh values
#   (and derivative slices, matching the `physical` array layout) at the
#   coarse patch's collar quadrature points.
#
# A collar interface is constructed with the existing
# `PatchInterface(...; is_stacked=true)` path: the primary (coarse) domain
# extends one cell past the secondary (fine) boundary, so the extraction trio
# sits at interior, freely-fitted primary nodes.

"""
    lerp_payload!(dest, p0, p1, θ) -> InterfacePayload

Linearly interpolate two [`InterfacePayload`](@ref)s in time:
`dest.border = (1-θ)·p0.border + θ·p1.border`.

Used by subcycling drivers: the primary computes payloads at its step
endpoints `t_n` (`p0`) and `t_{n+1}` (`p1`); each secondary substep at
fraction `θ ∈ [0,1]` of the primary step applies the interpolated payload.
`θ == 0.0` and `θ == 1.0` reproduce `p0`/`p1` bitwise.

All three payloads must agree in scheme, side, nvars, and n_slots.
"""
function lerp_payload!(dest::InterfacePayload, p0::InterfacePayload,
                       p1::InterfacePayload, θ::Float64)
    for p in (p0, p1)
        p.scheme === dest.scheme || throw(ArgumentError(
            "Payload scheme :$(p.scheme) ≠ dest scheme :$(dest.scheme)"))
        p.side === dest.side || throw(ArgumentError(
            "Payload side :$(p.side) ≠ dest side :$(dest.side)"))
        p.nvars == dest.nvars || throw(ArgumentError(
            "Payload nvars $(p.nvars) ≠ dest nvars $(dest.nvars)"))
        p.n_slots == dest.n_slots || throw(ArgumentError(
            "Payload n_slots $(p.n_slots) ≠ dest n_slots $(dest.n_slots)"))
    end
    (0.0 <= θ <= 1.0) || throw(ArgumentError("θ must be in [0,1], got $θ"))
    if θ == 0.0
        copyto!(dest.border, p0.border)
    elseif θ == 1.0
        copyto!(dest.border, p1.border)
    else
        @. dest.border = (1.0 - θ) * p0.border + θ * p1.border
    end
    return dest
end

"""
    evaluate_grid_ipoints(grid, xq) -> Array{Float64,3}

Evaluate `grid`'s spectral representation at arbitrary i-direction points
`xq` (which must lie inside the grid's i-domain), returning an array with the
same variable and derivative-slice layout as `grid.physical`, but with the
i-mish points replaced by `xq`.

- 1-D spline grid (`R`): output is `(length(xq), nvars, 3)` with slices
  1=value, 2=∂i, 3=∂²i.
- 2-D spline×spline grid (`RiRk`): output is `(length(xq)·kDim, nvars, 5)`
  with rows ordered `(q-1)·kDim + z` (i-outer, k-inner, matching `physical`)
  and slices 1=value, 2=∂i, 3=∂²i, 4=∂k, 5=∂²k.  The k-direction is
  evaluated at the grid's own vertical mish points.

This is the fine→coarse feedback primitive for two-way nesting: the coarse
patch's collar quadrature points are evaluated on the fine grid, and the
result overwrites the coarse `physical` rows there before the coarse
tendency computation (DeMaria et al. 1992, eq. 2.22 discussion).

Reads `grid.spectral`; mutates the grid's basis spline scratch (`.b`, `.a`)
exactly as `gridTransform!` does, so it must not run concurrently with other
transforms on the same grid.
"""
function evaluate_grid_ipoints(grid::_1DCartesianGrid, xq::AbstractVector{Float64})
    nvars = size(grid.spectral, 2)
    out = zeros(Float64, length(xq), nvars, 3)
    return evaluate_grid_ipoints!(out, grid, xq)
end

function evaluate_grid_ipoints!(out::AbstractArray{Float64,3},
                                grid::_1DCartesianGrid,
                                xq::AbstractVector{Float64})
    nvars = size(grid.spectral, 2)
    size(out) == (length(xq), nvars, 3) || throw(DimensionMismatch(
        "out must be ($(length(xq)), $nvars, 3), got $(size(out))"))
    _check_ipoints_in_domain(grid, xq)
    for v in 1:nvars
        spline = grid.ibasis.data[1, v]
        spline.b .= view(grid.spectral, :, v)
        CubicBSpline.SAtransform!(spline)
        for dr in 0:2
            CubicBSpline.SItransform(spline.params, spline.a, xq,
                                     view(out, :, v, dr + 1), dr)
        end
    end
    return out
end

function evaluate_grid_ipoints(grid::_2DCartesianRiRk, xq::AbstractVector{Float64})
    kDim  = grid.params.kDim
    nvars = size(grid.spectral, 2)
    out = zeros(Float64, length(xq) * kDim, nvars, 5)
    return evaluate_grid_ipoints!(out, grid, xq)
end

function evaluate_grid_ipoints!(out::AbstractArray{Float64,3},
                                grid::_2DCartesianRiRk,
                                xq::AbstractVector{Float64})
    nq     = length(xq)
    kDim   = grid.params.kDim
    b_iDim = grid.params.b_iDim
    b_kDim = grid.params.b_kDim
    nvars  = size(grid.spectral, 2)
    size(out) == (nq * kDim, nvars, 5) || throw(DimensionMismatch(
        "out must be ($(nq * kDim), $nvars, 5), got $(size(out))"))
    _check_ipoints_in_domain(grid, xq)

    buf = Matrix{Float64}(undef, nq, b_kDim)   # i-evaluated k-mode coefficients
    kscratch = Vector{Float64}(undef, kDim)
    # R1T1X wall data interpolated to xq (nothing when no variable has any)
    stencil = _rirk_wall_stencil_if_needed(grid, xq)

    for v in 1:nvars
        kcol = grid.kbasis.data[v]
        xL, xR = _rirk_wall_flags(grid, v)
        for dr in 0:2
            # i-direction: evaluate each k-spectral mode's i-spline at xq
            for z in 1:b_kDim
                r1 = (z - 1) * b_iDim + 1
                isp = grid.ibasis.data[z, v]
                copyto!(isp.b, 1, grid.spectral, r1 + (v - 1) * size(grid.spectral, 1), b_iDim)
                # Bounded fits exactly where `gridTransform` bounds them: the i-leg on
                # every pass, the k-leg on the value pass (bitwise SAtransform! unbounded).
                CubicBSpline.SAtransform_bounded!(isp)
                CubicBSpline.SItransform(isp.params, isp.a, xq,
                                         view(buf, :, z), dr)
            end
            # k-direction: inverse transform per evaluation point
            for q in 1:nq
                @inbounds for z in 1:b_kDim
                    kcol.b[z] = buf[q, z]
                end
                # R1T1X: the wall derivative at xq[q], as `gridTransform` installs it per column
                (xL || xR) && _rirk_install_wall!(kcol, grid, stencil, q, v, dr, xL, xR)
                dr == 0 ? CubicBSpline.SAtransform_bounded!(kcol) :
                          CubicBSpline.SAtransform!(kcol)
                z1 = (q - 1) * kDim + 1
                z2 = z1 + kDim - 1
                if dr == 0
                    CubicBSpline.SItransform!(kcol)
                    copyto!(view(out, z1:z2, v, 1), kcol.uMish)
                    CubicBSpline.SIxtransform(kcol, kscratch)
                    copyto!(view(out, z1:z2, v, 4), kscratch)
                    CubicBSpline.SIxxtransform(kcol, kscratch)
                    copyto!(view(out, z1:z2, v, 5), kscratch)
                elseif dr == 1
                    CubicBSpline.SItransform!(kcol)
                    copyto!(view(out, z1:z2, v, 2), kcol.uMish)
                else
                    CubicBSpline.SItransform!(kcol)
                    copyto!(view(out, z1:z2, v, 3), kcol.uMish)
                end
            end
        end
    end
    return out
end

function _check_ipoints_in_domain(grid::SpringsteelGrid, xq::AbstractVector{Float64})
    lo, hi = _get_domain_bounds(grid, :i)
    tol = 1e-9 * max(abs(lo), abs(hi), 1.0)
    for x in xq
        (lo - tol <= x <= hi + tol) || throw(ArgumentError(
            "Evaluation point $x outside grid i-domain [$lo, $hi]"))
    end
    return nothing
end

"""
    evaluate_grid_points(grid::RL_Grid, pts; kmax=nothing) -> Array{Float64,3}

Evaluate an RL (spline-radius × Fourier-azimuth) grid's spectral
representation at arbitrary `(r, λ)` points — `pts` is `(N, 2)` with radius in
column 1 and azimuth in column 2 — returning `(N, nvars, 5)` with the RL
`physical` slice layout: 1=value, 2=∂r, 3=∂²r, 4=∂λ, 5=∂²λ.

`kmax` (optional, `Vector{Int}` of length N) truncates the wavenumber sum per
point. RL rings only support wavenumbers up to their global ring index, so a
consumer injecting these values into another RL grid's rings should pass the
TARGET ring's supported maximum — the azimuthal analogue of the radial
transmissibility truncation (higher-k content would alias on the target
ring's coarser azimuth points).

This is the fine→coarse collar-feedback primitive for radially-nested RL
models: the coarse annulus's collar ring points are evaluated on the fine
patch and injected into the coarse Galerkin loads. Reads `grid.spectral` (b)
and honors the per-wavenumber coupled border registry via
`_get_ahat_cache_rl`. The λ-derivatives are analytic (FFTW halfcomplex
convention: "imag" slots are negative sine sums).
"""
function evaluate_grid_points(grid::_RLGrid, pts::AbstractMatrix{Float64};
                              kmax::Union{Nothing, Vector{Int}} = nothing)
    gp = grid.params
    b_iDim = gp.b_iDim
    kDim = gp.iDim + gp.patchOffsetL
    npts = size(pts, 1)
    kmax === nothing || length(kmax) == npts || throw(ArgumentError(
        "kmax must have one entry per point ($(npts)), got $(length(kmax))"))
    size(pts, 2) == 2 || throw(ArgumentError("pts must be (N, 2) [r λ], got $(size(pts))"))
    n_kslots = 1 + 2 * kDim
    nvars = length(gp.vars)

    lo, hi = gp.iMin, gp.iMax
    tol = 1e-9 * max(abs(lo), abs(hi), 1.0)
    for n in 1:npts
        (lo - tol <= pts[n, 1] <= hi + tol) || throw(ArgumentError(
            "Evaluation radius $(pts[n, 1]) outside grid domain [$lo, $hi]"))
    end

    out = zeros(Float64, npts, nvars, 5)

    for v in 1:nvars
        a_cache = _get_ahat_cache_rl(grid, v)
        spp = grid.ibasis.data[1, v].params
        @inbounds for n in 1:npts
            # The radial B-spline weights (value, ∂r, ∂²r) depend on the radius only:
            # computed once per point and applied to every slot, the same terms in the same
            # order as one scalar SItransform per slot (bitwise).
            r = pts[n, 1]
            W0 = _si_weights(spp, r, 0)
            W1 = _si_weights(spp, r, 1)
            W2 = _si_weights(spp, r, 2)
            λ = pts[n, 2]
            f   = _si_apply(a_cache, 1, W0)
            fr  = _si_apply(a_cache, 1, W1)
            frr = _si_apply(a_cache, 1, W2)
            fl  = 0.0
            fll = 0.0
            # FFTW halfcomplex convention: the "imag" slot holds the NEGATIVE
            # sine sum, so synthesis is a0 + Σ 2(aR cos kλ − aI sin kλ)
            # (matching the HC2R inverse used by FItransform!).
            kn = kmax === nothing ? kDim : min(kDim, kmax[n])
            for k in 1:kn
                ck = cos(k * λ)
                sk = sin(k * λ)
                aR0 = _si_apply(a_cache, 2k, W0); aI0 = _si_apply(a_cache, 2k + 1, W0)
                f   += 2.0 * (aR0 * ck - aI0 * sk)
                fr  += 2.0 * (_si_apply(a_cache, 2k, W1) * ck - _si_apply(a_cache, 2k + 1, W1) * sk)
                frr += 2.0 * (_si_apply(a_cache, 2k, W2) * ck - _si_apply(a_cache, 2k + 1, W2) * sk)
                fl  += 2.0 * k * (-aR0 * sk - aI0 * ck)
                fll -= 2.0 * k * k * (aR0 * ck - aI0 * sk)
            end
            out[n, v, 1] = f
            out[n, v, 2] = fr
            out[n, v, 3] = frr
            out[n, v, 4] = fl
            out[n, v, 5] = fll
        end
    end
    return out
end

"""
    evaluate_grid_points(grid::_RLRGrid, pts, zq; kmax=nothing) -> (N*nz, nvars, 7)

Evaluate an RLR (spline-radius × Fourier-azimuth × spline-z) grid's spectral
representation on a set of vertical COLUMNS: `pts` is `(N, 2)` `[r λ]` column
locations and `zq` the vertical evaluation points shared by every column
(arbitrary z, not restricted to the mish). Returns `(N*nz, nvars, 7)` with the
RLR `physical` slice layout (1=value, 2=∂r, 3=∂²r, 4=∂λ, 5=∂²λ, 6=∂z, 7=∂²z),
z-fastest within each column — the same row ordering as `physical`.

`kmax` (optional, length N) is the per-COLUMN azimuthal transmissibility
truncation of the RL `evaluate_grid_points` method. This is the
fine→coarse collar-feedback primitive for radially-nested RLR models. Honors
the per-wavenumber coupled-border registry via `_get_ahat_cache_rlz`.

The column API exists for cost: radial spline evaluations are done once per
DISTINCT radius (collar columns share their ring radii) and each column pays
one z-spline solve per horizontal-derivative family instead of per point.
"""
function evaluate_grid_points(grid::_RLRGrid, pts::AbstractMatrix{Float64},
                              zq::AbstractVector{Float64};
                              kmax::Union{Nothing, Vector{Int}} = nothing)
    gp = grid.params
    b_iDim = gp.b_iDim
    b_kDim = gp.b_kDim
    kDim_wn = gp.iDim + gp.patchOffsetL
    ncol = size(pts, 1)
    nz = length(zq)
    kmax === nothing || length(kmax) == ncol || throw(ArgumentError(
        "kmax must have one entry per column ($(ncol)), got $(length(kmax))"))
    size(pts, 2) == 2 || throw(ArgumentError("pts must be (N, 2) [r λ], got $(size(pts))"))
    n_kslots = 1 + 2 * kDim_wn
    nvars = length(gp.vars)

    lo, hi = gp.iMin, gp.iMax
    tol = 1e-9 * max(abs(lo), abs(hi), 1.0)
    for n in 1:ncol
        (lo - tol <= pts[n, 1] <= hi + tol) || throw(ArgumentError(
            "Evaluation radius $(pts[n, 1]) outside grid domain [$lo, $hi]"))
    end
    ztol = 1e-9 * max(abs(gp.kMin), abs(gp.kMax), 1.0)
    for z in zq
        (gp.kMin - ztol <= z <= gp.kMax + ztol) || throw(ArgumentError(
            "Evaluation height $(z) outside grid domain [$(gp.kMin), $(gp.kMax)]"))
    end

    # Radial evaluations once per distinct radius (collar columns share rings)
    uradii = unique(view(pts, :, 1))
    ur_of = Dict(r => u for (u, r) in enumerate(uradii))
    col_ur = [ur_of[pts[n, 1]] for n in 1:ncol]
    nur = length(uradii)

    out = zeros(Float64, ncol * nz, nvars, 7)
    rk0 = Array{Float64,3}(undef, nur, n_kslots, b_kDim)   # radial value
    rk1 = Array{Float64,3}(undef, nur, n_kslots, b_kDim)   # ∂r
    rk2 = Array{Float64,3}(undef, nur, n_kslots, b_kDim)   # ∂²r
    B = Matrix{Float64}(undef, b_kDim, 5)                  # f, ∂r, ∂²r, ∂λ, ∂²λ
    cs = Vector{Float64}(undef, kDim_wn)                   # cos kλ, sin kλ of a column
    sn = Vector{Float64}(undef, kDim_wn)
    nA = b_kDim + 2                                        # cubic B-spline a size
    A = Matrix{Float64}(undef, 0, 5)                       # sized after kspl below

    for v in 1:nvars
        a_cache = _get_ahat_cache_rlz(grid, v)
        sp0 = grid.ibasis.data[1, v]
        for z_b in 1:b_kDim
            stripe = (z_b - 1) * n_kslots
            for slot in 1:n_kslots
                a_slice = view(a_cache, :, stripe + slot)
                CubicBSpline.SItransform(sp0.params, a_slice, uradii,
                                         view(rk0, :, slot, z_b), 0)
                CubicBSpline.SItransform(sp0.params, a_slice, uradii,
                                         view(rk1, :, slot, z_b), 1)
                CubicBSpline.SItransform(sp0.params, a_slice, uradii,
                                         view(rk2, :, slot, z_b), 2)
            end
        end

        kspl = grid.kbasis.data[v]
        if size(A, 1) != length(kspl.a)
            A = Matrix{Float64}(undef, length(kspl.a), 5)
        end
        @inbounds for n in 1:ncol
            λ = pts[n, 2]
            u = col_ur[n]
            kn = kmax === nothing ? kDim_wn : min(kDim_wn, kmax[n])
            # cos kλ, sin kλ once per column, not once per vertical stripe (same values)
            for k in 1:kn
                cs[k] = cos(k * λ)
                sn[k] = sin(k * λ)
            end
            for z_b in 1:b_kDim
                f   = rk0[u, 1, z_b]
                fr  = rk1[u, 1, z_b]
                frr = rk2[u, 1, z_b]
                fl  = 0.0
                fll = 0.0
                # FFTW halfcomplex convention: the "imag" slot holds the
                # NEGATIVE sine sum (see evaluate_grid_points(::_RLGrid)).
                for k in 1:kn
                    ck = cs[k]
                    sk = sn[k]
                    aR0 = rk0[u, 2k, z_b]; aI0 = rk0[u, 2k + 1, z_b]
                    f   += 2.0 * (aR0 * ck - aI0 * sk)
                    fr  += 2.0 * (rk1[u, 2k, z_b] * ck - rk1[u, 2k + 1, z_b] * sk)
                    frr += 2.0 * (rk2[u, 2k, z_b] * ck - rk2[u, 2k + 1, z_b] * sk)
                    fl  += 2.0 * k * (-aR0 * sk - aI0 * ck)
                    fll -= 2.0 * k * k * (aR0 * ck - aI0 * sk)
                end
                B[z_b, 1] = f
                B[z_b, 2] = fr
                B[z_b, 3] = frr
                B[z_b, 4] = fl
                B[z_b, 5] = fll
            end
            for fam in 1:5
                kspl.b .= view(B, :, fam)
                SAtransform!(kspl)
                A[:, fam] .= kspl.a
            end
            for (iz, z) in enumerate(zq)
                row = (n - 1) * nz + iz
                out[row, v, 1] = CubicBSpline.SItransform(kspl.params, view(A, :, 1), z, 0)
                out[row, v, 2] = CubicBSpline.SItransform(kspl.params, view(A, :, 2), z, 0)
                out[row, v, 3] = CubicBSpline.SItransform(kspl.params, view(A, :, 3), z, 0)
                out[row, v, 4] = CubicBSpline.SItransform(kspl.params, view(A, :, 4), z, 0)
                out[row, v, 5] = CubicBSpline.SItransform(kspl.params, view(A, :, 5), z, 0)
                out[row, v, 6] = CubicBSpline.SItransform(kspl.params, view(A, :, 1), z, 1)
                out[row, v, 7] = CubicBSpline.SItransform(kspl.params, view(A, :, 1), z, 2)
            end
        end
    end
    return out
end
