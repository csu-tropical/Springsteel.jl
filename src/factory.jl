# factory.jl — Grid factory for SpringsteelGrid{G,I,J,K}
#
# Provides:
#   • parse_geometry()         — geometry string → sentinel type tuple
#   • compute_derived_params() — fill in jDim/b_jDim/kDim/b_kDim
#   • createGrid(::SpringsteelGridParameters) — unified factory (all geometries)
#
# Must be included AFTER types.jl and basis_interface.jl.

# ────────────────────────────────────────────────────────────────────────────
# parse_geometry
# ────────────────────────────────────────────────────────────────────────────

"""
    parse_geometry(geometry::String) -> Tuple

    parse_geometry("R")             -> (CartesianGeometry(),   SplineBasisType(),    NoBasisType(),        NoBasisType())
    parse_geometry("Spline1D")      -> (CartesianGeometry(),   SplineBasisType(),    NoBasisType(),        NoBasisType())
    parse_geometry("RZ")            -> (CartesianGeometry(),   SplineBasisType(),    NoBasisType(),        ChebyshevBasisType())
    parse_geometry("RL")            -> (CylindricalGeometry(), SplineBasisType(),    FourierBasisType(),   NoBasisType())
    parse_geometry("Polar")         -> (CylindricalGeometry(), SplineBasisType(),    FourierBasisType(),   NoBasisType())  # alias for RL
    parse_geometry("RR")            -> (CartesianGeometry(),   SplineBasisType(),    SplineBasisType(),    NoBasisType())
    parse_geometry("Spline2D")      -> (CartesianGeometry(),   SplineBasisType(),    SplineBasisType(),    NoBasisType())
    parse_geometry("RLZ")           -> (CylindricalGeometry(), SplineBasisType(),    FourierBasisType(),   ChebyshevBasisType())
    parse_geometry("Cylindrical")   -> (CylindricalGeometry(), SplineBasisType(),    FourierBasisType(),   ChebyshevBasisType())  # alias for RLZ
    parse_geometry("RRR")           -> (CartesianGeometry(),   SplineBasisType(),    SplineBasisType(),    SplineBasisType())
    parse_geometry("Spline3D")      -> (CartesianGeometry(),   SplineBasisType(),    SplineBasisType(),    SplineBasisType())  # alias for RRR
    parse_geometry("Samurai")       -> (CartesianGeometry(),   SplineBasisType(),    SplineBasisType(),    SplineBasisType())  # alias for RRR
    parse_geometry("SL")            -> (SphericalGeometry(),   SplineBasisType(),    FourierBasisType(),   NoBasisType())
    parse_geometry("SphericalShell")-> (SphericalGeometry(),   SplineBasisType(),    FourierBasisType(),   NoBasisType())  # alias for SL
    parse_geometry("SLZ")           -> (SphericalGeometry(),   SplineBasisType(),    FourierBasisType(),   ChebyshevBasisType())
    parse_geometry("Sphere")        -> (SphericalGeometry(),   SplineBasisType(),    FourierBasisType(),   ChebyshevBasisType())  # alias for SLZ
    parse_geometry("L")             -> (CartesianGeometry(),   FourierBasisType(),   NoBasisType(),        NoBasisType())
    parse_geometry("Ring1D")        -> (CartesianGeometry(),   FourierBasisType(),   NoBasisType(),        NoBasisType())  # alias for L
    parse_geometry("LL")            -> (CartesianGeometry(),   FourierBasisType(),   FourierBasisType(),   NoBasisType())
    parse_geometry("Ring2D")        -> (CartesianGeometry(),   FourierBasisType(),   FourierBasisType(),   NoBasisType())  # alias for LL
    parse_geometry("LLZ")           -> (CartesianGeometry(),   FourierBasisType(),   FourierBasisType(),   ChebyshevBasisType())
    parse_geometry("DoublyPeriodic")-> (CartesianGeometry(),   FourierBasisType(),   FourierBasisType(),   ChebyshevBasisType())  # alias for LLZ
    parse_geometry("Z")             -> (CartesianGeometry(),   ChebyshevBasisType(), NoBasisType(),        NoBasisType())
    parse_geometry("Column1D")      -> (CartesianGeometry(),   ChebyshevBasisType(), NoBasisType(),        NoBasisType())  # alias for Z
    parse_geometry("ZZ")            -> (CartesianGeometry(),   ChebyshevBasisType(), ChebyshevBasisType(), NoBasisType())
    parse_geometry("Column2D")      -> (CartesianGeometry(),   ChebyshevBasisType(), ChebyshevBasisType(), NoBasisType())  # alias for ZZ
    parse_geometry("ZZZ")           -> (CartesianGeometry(),   ChebyshevBasisType(), ChebyshevBasisType(), ChebyshevBasisType())
    parse_geometry("Column3D")      -> (CartesianGeometry(),   ChebyshevBasisType(), ChebyshevBasisType(), ChebyshevBasisType())  # alias for ZZZ

Map a geometry string to a 4-tuple of sentinel type instances `(G, It, Jt, Kt)` used as
type parameters of [`SpringsteelGrid`](@ref):
- `G`  — geometry sentinel (`CartesianGeometry`, `CylindricalGeometry`, `SphericalGeometry`)
- `It` — i-dimension basis sentinel (always `SplineBasisType`)
- `Jt` — j-dimension basis sentinel or `NoBasisType`
- `Kt` — k-dimension basis sentinel or `NoBasisType`

# Arguments
- `geometry::String`: Canonical geometry identifiers: `"R"`, `"Spline1D"`, `"RZ"`, `"RL"`,
  `"RR"`, `"Spline2D"`, `"RLZ"`, `"RRR"`, `"SL"`, `"SLZ"`,
  `"L"`, `"LL"`, `"LLZ"`, `"Z"`, `"ZZ"`, `"ZZZ"`.
  Descriptive aliases: `"Polar"`, `"Cylindrical"`, `"Spline3D"`, `"Samurai"`,
  `"SphericalShell"`, `"Sphere"`, `"Ring1D"`, `"Ring2D"`, `"DoublyPeriodic"`,
  `"Column1D"`, `"Column2D"`, `"Column3D"`.

# Returns
A `Tuple{AbstractGeometry, AbstractBasisType, AbstractBasisType, AbstractBasisType}` of
singleton sentinel instances ready for use with `typeof()` in `SpringsteelGrid{G,I,J,K}`.

# Throws
- `DomainError` if `geometry` is not a recognised string.

# Example
```julia
G, It, Jt, Kt = parse_geometry("RL")
G isa CylindricalGeometry   # true
Jt isa FourierBasisType      # true
```

See also: [`SpringsteelGrid`](@ref), [`createGrid`](@ref)
"""
function parse_geometry(geometry::String)
    mapping = Dict(
        # ── Spline-based (original) ──────────────────────────────────────────────
        "R"            => (CartesianGeometry(),   SplineBasisType(),    NoBasisType(),        NoBasisType()),
        "Spline1D"     => (CartesianGeometry(),   SplineBasisType(),    NoBasisType(),        NoBasisType()),
        "RZ"           => (CartesianGeometry(),   SplineBasisType(),    NoBasisType(),        ChebyshevBasisType()),
        "RL"           => (CylindricalGeometry(), SplineBasisType(),    FourierBasisType(),   NoBasisType()),
        "Polar"        => (CylindricalGeometry(), SplineBasisType(),    FourierBasisType(),   NoBasisType()),
        "RR"           => (CartesianGeometry(),   SplineBasisType(),    SplineBasisType(),    NoBasisType()),
        "RiRj"         => (CartesianGeometry(),   SplineBasisType(),    SplineBasisType(),    NoBasisType()),  # explicit-dimension alias for RR
        "Spline2D"     => (CartesianGeometry(),   SplineBasisType(),    SplineBasisType(),    NoBasisType()),
        "RiRk"         => (CartesianGeometry(),   SplineBasisType(),    NoBasisType(),        SplineBasisType()),  # spline-i × spline-k (B-spline vertical)
        "RLZ"          => (CylindricalGeometry(), SplineBasisType(),    FourierBasisType(),   ChebyshevBasisType()),
        "Cylindrical"  => (CylindricalGeometry(), SplineBasisType(),    FourierBasisType(),   ChebyshevBasisType()),
        "RRR"          => (CartesianGeometry(),   SplineBasisType(),    SplineBasisType(),    SplineBasisType()),
        "Spline3D"     => (CartesianGeometry(),   SplineBasisType(),    SplineBasisType(),    SplineBasisType()),
        "Samurai"      => (CartesianGeometry(),   SplineBasisType(),    SplineBasisType(),    SplineBasisType()),
        "SL"           => (SphericalGeometry(),   SplineBasisType(),    FourierBasisType(),   NoBasisType()),
        "SphericalShell" => (SphericalGeometry(), SplineBasisType(),    FourierBasisType(),   NoBasisType()),
        "SLZ"          => (SphericalGeometry(),   SplineBasisType(),    FourierBasisType(),   ChebyshevBasisType()),
        "Sphere"       => (SphericalGeometry(),   SplineBasisType(),    FourierBasisType(),   ChebyshevBasisType()),
        "RLR"          => (CylindricalGeometry(), SplineBasisType(),    FourierBasisType(),   SplineBasisType()),
        "SLR"          => (SphericalGeometry(),   SplineBasisType(),    FourierBasisType(),   SplineBasisType()),
        # ── Fourier-based ────────────────────────────────────────────────────────
        "L"            => (CartesianGeometry(),   FourierBasisType(),   NoBasisType(),        NoBasisType()),
        "Ring1D"       => (CartesianGeometry(),   FourierBasisType(),   NoBasisType(),        NoBasisType()),
        "Fourier1D"    => (CartesianGeometry(),   FourierBasisType(),   NoBasisType(),        NoBasisType()),
        "LL"           => (CartesianGeometry(),   FourierBasisType(),   FourierBasisType(),   NoBasisType()),
        "Ring2D"       => (CartesianGeometry(),   FourierBasisType(),   FourierBasisType(),   NoBasisType()),
        "Fourier2D"    => (CartesianGeometry(),   FourierBasisType(),   FourierBasisType(),   NoBasisType()),
        "LLZ"          => (CartesianGeometry(),   FourierBasisType(),   FourierBasisType(),   ChebyshevBasisType()),
        "DoublyPeriodic" => (CartesianGeometry(), FourierBasisType(),   FourierBasisType(),   ChebyshevBasisType()),
        # ── Chebyshev-based ──────────────────────────────────────────────────────
        "Z"            => (CartesianGeometry(),   ChebyshevBasisType(), NoBasisType(),        NoBasisType()),
        "Column1D"     => (CartesianGeometry(),   ChebyshevBasisType(), NoBasisType(),        NoBasisType()),
        "Chebyshev1D"  => (CartesianGeometry(),   ChebyshevBasisType(), NoBasisType(),        NoBasisType()),
        "ZZ"           => (CartesianGeometry(),   ChebyshevBasisType(), ChebyshevBasisType(), NoBasisType()),
        "Column2D"     => (CartesianGeometry(),   ChebyshevBasisType(), ChebyshevBasisType(), NoBasisType()),
        "Chebyshev2D"  => (CartesianGeometry(),   ChebyshevBasisType(), ChebyshevBasisType(), NoBasisType()),
        "ZZZ"          => (CartesianGeometry(),   ChebyshevBasisType(), ChebyshevBasisType(), ChebyshevBasisType()),
        "Column3D"     => (CartesianGeometry(),   ChebyshevBasisType(), ChebyshevBasisType(), ChebyshevBasisType()),
        "Chebyshev3D"  => (CartesianGeometry(),   ChebyshevBasisType(), ChebyshevBasisType(), ChebyshevBasisType()),
    )
    haskey(mapping, geometry) ||
        throw(DomainError(geometry, "Unknown geometry for SpringsteelGrid: $geometry"))
    return mapping[geometry]
end

# ────────────────────────────────────────────────────────────────────────────
# Geometry alias normalisation
# ────────────────────────────────────────────────────────────────────────────

# Maps alias strings to their canonical geometry name used in createGrid
# and compute_derived_params dispatch.
const _GEOMETRY_ALIASES = Dict{String,String}(
    # ── Spline grid: descriptive name → canonical code ────────────────────────
    "Polar"          => "RL",
    "Cylindrical"    => "RLZ",
    "RiRj"           => "RR",
    "Spline3D"       => "RRR",
    "Samurai"        => "RRR",
    "SphericalShell" => "SL",
    "Sphere"         => "SLZ",
    # ── Fourier grid: descriptive name → canonical code ──────────────────────
    "Ring1D"         => "L",
    "Ring2D"         => "LL",
    "DoublyPeriodic" => "LLZ",
    # ── Chebyshev grid: descriptive name → canonical code ────────────────────
    "Column1D"       => "Z",
    "Column2D"       => "ZZ",
    "Column3D"       => "ZZZ",
)

"""Return the canonical geometry name, resolving any alias."""
_normalize_geometry(g::String) = get(_GEOMETRY_ALIASES, g, g)

# ────────────────────────────────────────────────────────────────────────────
# Internal dimension helpers
# ────────────────────────────────────────────────────────────────────────────

# Cylindrical Fourier ring dimensions at radial index ri: the present (uncapped) rule
@inline function _cyl_ring_dims(ri::Int)
    lpoints = 4 + 4 * ri
    return lpoints, ri       # (lpoints, kmax_ring)
end

# Ring rule of the grid gp at GLOBAL ring index ri = r + patchOffsetL: (lpoints, kmax_ring),
# with kmax_ring = lpoints/4 - 1 the ring's capacity (before max_wavenumber). Without a cap
# (max_ring_points = 0, the default) this is _cyl_ring_dims(ri) exactly; with a cap N_cap the
# rings beyond 4 + 4 ri = N_cap keep N_cap points and N_cap/4 - 1 wavenumbers.
@inline function _cyl_ring_dims(ri::Int, gp::SpringsteelGridParameters)
    cap = gp.max_ring_points
    (cap <= 0 || 4 + 4 * ri <= cap) && return _cyl_ring_dims(ri)
    return cap, cap ÷ 4 - 1
end

# Offset index n of ring ri's first point, in half ring spacings: ymin = 0.5 * (2π/N) * n.
# Uncapped rings: n = ri - 1 (the present rule). Capped rings (N = N_cap, ri > ric where
# ric = N_cap/4 - 1 is the first ring with N_cap points): see `capped_ring_layout`.
@inline function _cyl_ring_offset_index(ri::Int, gp::SpringsteelGridParameters)
    cap = gp.max_ring_points
    (cap <= 0 || 4 + 4 * ri <= cap) && return ri - 1
    ric = cap ÷ 4 - 1
    layout = gp.capped_ring_layout
    layout === :ring_stagger && return ri - 1
    layout === :aligned && return ric - 1
    # :cell_stagger — global spline cell of ring ri (patchOffsetL counts whole cells)
    return (ric - 1) + ((ri - 1) ÷ gp.mubar - (ric - 1) ÷ gp.mubar)
end

# Largest ring point count of a cylindrical grid (scratch sizing): the outermost ring.
_cyl_max_ring_points(gp::SpringsteelGridParameters) =
    _cyl_ring_dims(gp.iDim + gp.patchOffsetL, gp)[1]

const _CAPPED_RING_LAYOUTS = (:cell_stagger, :aligned, :ring_stagger)
const _RING_CAP_GEOMETRIES = ("RL", "RLZ", "RLR")

function _validate_ring_cap(gp::SpringsteelGridParameters, geom::String)
    gp.capped_ring_layout in _CAPPED_RING_LAYOUTS || throw(ArgumentError(
        "Unknown capped_ring_layout $(repr(gp.capped_ring_layout)). Use one of $(_CAPPED_RING_LAYOUTS)."))
    cap = gp.max_ring_points
    cap == 0 && return nothing
    geom in _RING_CAP_GEOMETRIES || throw(ArgumentError(
        "max_ring_points is supported on the $(join(_RING_CAP_GEOMETRIES, ", ")) grids only " *
        "(a Fourier azimuth with N = 4 + 4i points on ring i); got geometry $(repr(gp.geometry))."))
    (cap >= 8 && cap % 4 == 0) || throw(ArgumentError(
        "max_ring_points = $cap: must be 0 (no cap) or a multiple of 4 that is at least 8 " *
        "(ring 1 has 8 points), so that a capped ring keeps k_max = N/4 - 1."))
    return nothing
end

# Spherical Fourier ring dimensions at latitude theta
@inline function _sph_ring_dims(theta::Float64, max_ri::Int)
    kmax_ring = max(1, round(Int, sin(theta) * max_ri))
    lpoints   = 4 * kmax_ring
    return lpoints, kmax_ring
end

# jDim, b_jDim for cylindrical Fourier (RL, RLZ)
function _fourier_j_dims_cyl(gp::SpringsteelGridParameters)
    jDim, b_jDim = 0, 0
    for r in 1:gp.iDim
        ri = r + gp.patchOffsetL
        lp, km = _cyl_ring_dims(ri, gp)
        jDim   += lp
        b_jDim += 1 + 2 * km
    end
    return jDim, b_jDim
end

# mishPoints for the i-direction, using first variable's BCs
function _i_mishpoints(gp::SpringsteelGridParameters)
    first_key = first(keys(gp.vars))
    tmp = Spline1D(SplineParameters(
        xmin     = gp.iMin,
        xmax     = gp.iMax,
        num_cells = gp.num_cells,
        mubar    = gp.mubar,
        quadrature = gp.quadrature,
        l_q      = 2.0,
        BCL      = _get_spline_bc(gp.BCL, first_key),
        BCR      = _get_spline_bc(gp.BCR, first_key)))
    return tmp.mishPoints
end

# jDim, b_jDim for spherical Fourier (SL, SLZ)
function _fourier_j_dims_sph(gp::SpringsteelGridParameters)
    theta  = _i_mishpoints(gp)
    max_ri = gp.iDim + gp.patchOffsetL
    jDim, b_jDim = 0, 0
    for t in theta
        lp, km = _sph_ring_dims(t, max_ri)
        jDim   += lp
        b_jDim += 1 + 2 * km
    end
    return jDim, b_jDim
end

# ── Cubic B-spline axis sizing ──────────────────────────────────────────────
#
# A spline axis with n cells has Dim = n*mubar physical gridpoints and
# bDim = n + 3 spectral coefficients. The cell count is therefore the primary
# quantity; a gridpoint count that is not an exact multiple of mubar cannot
# describe a spline axis at all. These helpers own that invariant so no caller
# has to re-derive `n` (and so nobody re-introduces a bare `Int64(dim/mubar)`,
# which throws an InexactError naming neither field).

# Geometries whose i-direction is a cubic B-spline. "Spline1D"/"Spline2D" are
# accepted geometry names that are not in _GEOMETRY_ALIASES.
const _SPLINE_I_GEOMETRIES = ("R", "Spline1D", "RZ", "RR", "Spline2D", "RRR", "RiRk",
                              "RL", "RLZ", "RLR", "SL", "SLZ", "SLR")

@inline _is_spline_i(geom::String) = geom in _SPLINE_I_GEOMETRIES

# Back-derive a spline cell count from a physical gridpoint count.
function _cells_from_dim(dim::Int, mubar::Int, dim_name::String, cells_name::String)
    if dim % mubar != 0
        lo = fld(dim, mubar)
        hi = lo + 1
        throw(ArgumentError(
            "$dim_name=$dim is not divisible by mubar=$mubar. A cubic B-spline " *
            "direction has $dim_name = $cells_name * mubar. Use " *
            "$cells_name=$lo ($dim_name=$(lo * mubar)) or " *
            "$cells_name=$hi ($dim_name=$(hi * mubar))."))
    end
    return dim ÷ mubar
end

# Number of cells that matches this axis' cell width to the i-direction cell
# width, rounded up. Expressed as a ratio so it is invariant under i-tiling.
# Warns when the rounding actually distorts the spacing.
function _aspect_ratio_cells(cMin::Real, cMax::Real, gp::SpringsteelGridParameters,
                             axis::Symbol, cells_name::String)
    span = cMax - cMin
    dx   = gp.iMax - gp.iMin
    ratio = gp.num_cells * (span / dx)
    nc = Int64(ceil(ratio))
    if abs(ratio - round(ratio)) > 1e-9 * max(1.0, abs(ratio))
        DX_i = dx / gp.num_cells
        @warn "$(gp.geometry) $axis-direction: the $axis-domain length ($span) is not an " *
              "integer multiple of the i-cell width DX_i=$DX_i. Rounding up to " *
              "$cells_name=$nc gives DX_$axis=$(span / nc) != DX_i, so the $axis-nodes " *
              "will not align with the i-nodes. Set `$cells_name` explicitly to control " *
              "the $axis-resolution and silence this warning." maxlog=1
    end
    return nc
end

# Resolve one Cartesian spline j/k axis to its cell count.
#   cells > 0, dim == 0            -> cells
#   cells > 0, dim == cells*mubar  -> cells
#   cells > 0, dim != cells*mubar  -> conflict
#   cells == 0, dim > 0            -> dim ÷ mubar (divisibility enforced)
#   cells == 0, dim == 0           -> aspect-ratio default
function _resolve_spline_axis(gp::SpringsteelGridParameters, cells::Int, dim::Int,
                              cMin::Real, cMax::Real, axis::Symbol,
                              cells_name::String, dim_name::String)
    mubar = gp.mubar
    if cells > 0
        if dim != 0 && dim != cells * mubar
            throw(ArgumentError(
                "$cells_name=$cells and $dim_name=$dim disagree ($cells_name=$cells " *
                "implies $dim_name=$(cells * mubar)); pass only one."))
        end
        return cells
    elseif dim > 0
        return _cells_from_dim(dim, mubar, dim_name, cells_name)
    else
        return _aspect_ratio_cells(cMin, cMax, gp, axis, cells_name)
    end
end

# (jDim, b_jDim, num_cells_j) for Cartesian Spline j (RR, RRR, Spline2D)
function _cartesian_j_dims(gp::SpringsteelGridParameters)
    nc_j = _resolve_spline_axis(gp, gp.num_cells_j, gp.jDim, gp.jMin, gp.jMax,
                                :j, "num_cells_j", "jDim")
    return nc_j * gp.mubar, nc_j + 3, nc_j
end

# (kDim, b_kDim, num_cells_k) for Cartesian Spline k (RRR) — also RiRk / RLR / SLR
function _spline_k_dims(gp::SpringsteelGridParameters)
    nc_k = _resolve_spline_axis(gp, gp.num_cells_k, gp.kDim, gp.kMin, gp.kMax,
                                :k, "num_cells_k", "kDim")
    return nc_k * gp.mubar, nc_k + 3, nc_k
end

# Backward-compat alias
const _cartesian_k_dims = _spline_k_dims

# Reconcile {num_cells, num_cells_i, iDim} for spline-i geometries and rebuild
# the i-direction fields the @kwdef defaults derived from num_cells. Must run
# before _compute_derived_dims: _i_mishpoints reads gp.num_cells and
# _fourier_j_dims_cyl loops over 1:gp.iDim.
#
# Non-spline-i geometries (L/LL/LLZ, Z/ZZ/ZZZ) take iDim/b_iDim directly from
# the user and are passed through untouched.
function _resolve_cell_counts(gp::SpringsteelGridParameters)
    _is_spline_i(_normalize_geometry(gp.geometry)) || return gp

    n, m, d = gp.num_cells, gp.num_cells_i, gp.iDim
    if n > 0 && m > 0 && n != m
        throw(ArgumentError(
            "num_cells=$n and num_cells_i=$m disagree; pass only one, or matching values."))
    end
    nc = max(n, m)

    if nc > 0
        # iDim's @kwdef default is num_cells*mubar, so a mismatch here can only
        # come from an explicit user override.
        if d != 0 && d != nc * gp.mubar
            cn = n > 0 ? "num_cells" : "num_cells_i"
            throw(ArgumentError(
                "$cn=$nc and iDim=$d disagree ($cn=$nc implies iDim=$(nc * gp.mubar)); " *
                "pass only one."))
        end
    elseif d > 0
        # Reverse mode: only iDim was given.
        nc = _cells_from_dim(d, gp.mubar, "iDim", "num_cells")
    else
        return gp   # degenerate; nothing to resolve
    end

    # With the i cell count previously unset, @kwdef deterministically produced
    # b_iDim == 3 and spectralIndexR == spectralIndexL + 2 (and iDim == 0 in the
    # num_cells_i-only case). Nothing there is worth preserving, so recompute.
    b_iDim = nc + 3
    iDim   = nc * gp.mubar
    return _update_gp(gp;
        num_cells      = nc,
        num_cells_i    = nc,
        iDim           = iDim,
        b_iDim         = b_iDim,
        spectralIndexR = gp.spectralIndexL + b_iDim - 1,
        patchOffsetR   = gp.patchOffsetL + iDim)
end

# Reconstruct SpringsteelGridParameters with updated cell counts, i/j/k dims,
# and/or regular output sizing. Every other field — including the user's
# i/j/k_regular_out — must pass through verbatim: this reconstruction used to
# omit the *_regular_out fields, silently resetting explicitly set output sizes
# back to the @kwdef defaults for every geometry that re-derives dimensions
# (issue #6). The same hazard applies to the num_cells_* fields, so any new
# field added to SpringsteelGridParameters must be threaded through here too.
function _update_gp(gp::SpringsteelGridParameters;
        num_cells   = gp.num_cells,   num_cells_i = gp.num_cells_i,
        iDim        = gp.iDim,        b_iDim      = gp.b_iDim,
        num_cells_j = gp.num_cells_j,
        jDim        = gp.jDim,        b_jDim      = gp.b_jDim,
        num_cells_k = gp.num_cells_k,
        kDim        = gp.kDim,        b_kDim      = gp.b_kDim,
        spectralIndexR = gp.spectralIndexR,
        patchOffsetR   = gp.patchOffsetR,
        i_regular_out = gp.i_regular_out,
        j_regular_out = gp.j_regular_out,
        k_regular_out = gp.k_regular_out,
        max_ring_points = gp.max_ring_points,
        capped_ring_layout = gp.capped_ring_layout)
    return SpringsteelGridParameters(
        geometry       = gp.geometry,
        iMin           = gp.iMin,
        iMax           = gp.iMax,
        num_cells      = num_cells,
        num_cells_i    = num_cells_i,
        mubar          = gp.mubar,
        quadrature     = gp.quadrature,
        iDim           = iDim,
        b_iDim         = b_iDim,
        l_q            = gp.l_q,
        BCL            = gp.BCL,
        BCR            = gp.BCR,
        jMin           = gp.jMin,
        jMax           = gp.jMax,
        max_wavenumber = gp.max_wavenumber,
        num_cells_j    = num_cells_j,
        jDim           = jDim,
        b_jDim         = b_jDim,
        BCU            = gp.BCU,
        BCD            = gp.BCD,
        kMin           = gp.kMin,
        kMax           = gp.kMax,
        num_cells_k    = num_cells_k,
        kDim           = kDim,
        b_kDim         = b_kDim,
        BCB            = gp.BCB,
        BCT            = gp.BCT,
        vars           = gp.vars,
        fourier_filter = gp.fourier_filter,
        chebyshev_filter = gp.chebyshev_filter,
        spline_filter  = gp.spline_filter,
        positivity     = gp.positivity,
        spectralIndexL = gp.spectralIndexL,
        spectralIndexR = spectralIndexR,
        patchOffsetL   = gp.patchOffsetL,
        patchOffsetR   = patchOffsetR,
        tile_num       = gp.tile_num,
        i_regular_out  = i_regular_out,
        j_regular_out  = j_regular_out,
        k_regular_out  = k_regular_out,
        i_weight       = gp.i_weight,
        wavenumber_cut = gp.wavenumber_cut,
        BCL_wavenumber = gp.BCL_wavenumber,
        axis_regularity = gp.axis_regularity,
        max_ring_points = max_ring_points,
        capped_ring_layout = capped_ring_layout)
end

# Resolve the regular-output sizing sentinels (0 = auto) to geometry-aware
# counts. Spline axes resample onto cell-boundary nodes (cells + 1); the
# cylindrical/spherical Fourier azimuth keeps the outermost-ring rule
# (iDim*2 + 1); Fourier/Chebyshev axes use their gridpoint count + 1.
# Nonzero (user-supplied) values pass through untouched. Must run AFTER the
# dimension derivation so jDim/kDim are final.
function _resolve_regular_out(gp::SpringsteelGridParameters)
    geom = _normalize_geometry(gp.geometry)
    iout = gp.i_regular_out
    if iout == 0
        iout = _is_spline_i(geom) ? gp.num_cells + 1 : gp.iDim + 1
    end
    jout = gp.j_regular_out
    if jout == 0
        jout = if geom in ("RR", "Spline2D", "RRR")
            gp.num_cells_j + 1                  # Cartesian spline j: cells + 1
        elseif geom in ("RL", "RLZ", "RLR", "SL", "SLZ", "SLR")
            (gp.iDim * 2) + 1                   # outermost-ring azimuth rule
        else
            gp.jDim + 1                         # Fourier/Chebyshev j (1 when absent)
        end
    end
    kout = gp.k_regular_out
    if kout == 0
        kout = geom in ("RRR", "RLR", "SLR", "RiRk") ?
            gp.num_cells_k + 1 :                # spline k: cells + 1
            gp.kDim + 1                         # Chebyshev k (1 when absent)
    end
    if iout == gp.i_regular_out && jout == gp.j_regular_out &&
       kout == gp.k_regular_out
        return gp
    end
    return _update_gp(gp; i_regular_out = iout, j_regular_out = jout,
                          k_regular_out = kout)
end

# ────────────────────────────────────────────────────────────────────────────
# compute_derived_params
# ────────────────────────────────────────────────────────────────────────────

"""
    compute_derived_params(gp::SpringsteelGridParameters) -> SpringsteelGridParameters

Compute derived dimension fields (`jDim`, `b_jDim`, `kDim`, `b_kDim`) and return a new,
fully-populated `SpringsteelGridParameters`.  For most geometries the i-dimension fields
are already set by the `@kwdef` defaults; only geometries that have variable or
domain-aspect-ratio-dependent j/k dimensions require recomputation.

First the i-direction cell count is reconciled across `num_cells`, `num_cells_i`, and
`iDim` (see [`SpringsteelGridParameters`](@ref)); for a spline-i geometry the returned
parameters always satisfy `num_cells == num_cells_i`, `iDim == num_cells * mubar`, and
`b_iDim == num_cells + 3`, whichever of the three the caller supplied.

Then the j/k dimensions are derived:

| Geometry | What is derived |
|:-------- |:--------------- |
| `"R"`, `"Spline1D"`, `"RZ"` | Nothing — `jDim`/`kDim` stay at user-provided values |
| `"RL"`, `"RLZ"` | `jDim`, `b_jDim` from cylindrical ring formula `∑(4+4rᵢ)` |
| `"SL"`, `"SLZ"` | `jDim`, `b_jDim` from spherical sin(θ) ring formula |
| `"RR"`, `"RiRj"`, `"Spline2D"` | `num_cells_j`, `jDim`, `b_jDim` |
| `"RRR"` | `num_cells_j`, `jDim`, `b_jDim` AND `num_cells_k`, `kDim`, `b_kDim` |
| `"RiRk"` | `num_cells_k`, `kDim`, `b_kDim` (`j` absent) |

A spline j/k axis takes its cell count from `num_cells_j`/`num_cells_k` if given, else
back-derives it from `jDim`/`kDim`, else defaults to uniform nodal spacing with the
i-direction. `num_cells_j`/`num_cells_k` stay `0` for Fourier/Chebyshev axes.

After the dimension derivation, the regular-output sizing sentinels
(`i/j/k_regular_out == 0`) are resolved to geometry-aware counts (spline axes
→ cells + 1; cylindrical/spherical Fourier j → `iDim*2 + 1`; otherwise
dim + 1). Explicitly set (nonzero) values are preserved.

See also: [`parse_geometry`](@ref), [`createGrid`](@ref)
"""
function compute_derived_params(gp::SpringsteelGridParameters)
    return _resolve_regular_out(_compute_derived_dims(_resolve_cell_counts(gp)))
end

function _compute_derived_dims(gp::SpringsteelGridParameters)
    geom = _normalize_geometry(gp.geometry)

    if geom in ("R", "Spline1D", "RZ")
        return gp   # nothing to derive

    elseif geom in ("RL", "RLZ")
        jDim, b_jDim = _fourier_j_dims_cyl(gp)
        return _update_gp(gp; jDim=jDim, b_jDim=b_jDim)

    elseif geom in ("SL", "SLZ")
        jDim, b_jDim = _fourier_j_dims_sph(gp)
        return _update_gp(gp; jDim=jDim, b_jDim=b_jDim)

    elseif geom in ("RR", "Spline2D")
        jDim, b_jDim, nc_j = _cartesian_j_dims(gp)
        return _update_gp(gp; jDim=jDim, b_jDim=b_jDim, num_cells_j=nc_j)

    elseif geom == "RRR"
        jDim, b_jDim, nc_j = _cartesian_j_dims(gp)
        kDim, b_kDim, nc_k = _spline_k_dims(gp)
        return _update_gp(gp; jDim=jDim, b_jDim=b_jDim, num_cells_j=nc_j,
                              kDim=kDim, b_kDim=b_kDim, num_cells_k=nc_k)

    elseif geom == "RiRk"
        # spline-i × (none) × spline-k: derive only the vertical spline dims
        kDim, b_kDim, nc_k = _spline_k_dims(gp)
        return _update_gp(gp; kDim=kDim, b_kDim=b_kDim, num_cells_k=nc_k)

    elseif geom == "RLR"
        jDim, b_jDim = _fourier_j_dims_cyl(gp)
        kDim, b_kDim, nc_k = _spline_k_dims(gp)
        return _update_gp(gp; jDim=jDim, b_jDim=b_jDim,
                              kDim=kDim, b_kDim=b_kDim, num_cells_k=nc_k)

    elseif geom == "SLR"
        jDim, b_jDim = _fourier_j_dims_sph(gp)
        kDim, b_kDim, nc_k = _spline_k_dims(gp)
        return _update_gp(gp; jDim=jDim, b_jDim=b_jDim,
                              kDim=kDim, b_kDim=b_kDim, num_cells_k=nc_k)

    # Fourier-based (user supplies iDim/b_iDim/jDim/b_jDim/kDim/b_kDim directly)
    elseif geom in ("L", "LL", "LLZ")
        return gp

    # Chebyshev-based (user supplies iDim/b_iDim/jDim/b_jDim/kDim/b_kDim directly)
    elseif geom in ("Z", "ZZ", "ZZZ")
        return gp

    else
        return gp
    end
end

# ────────────────────────────────────────────────────────────────────────────
# BC lookup helper: per-variable key with "default" fallback
# ────────────────────────────────────────────────────────────────────────────
@inline function _get_bc(bc_dict::Dict, key)
    haskey(bc_dict, key) && return bc_dict[key]
    return bc_dict["default"]
end

# Typed BC helpers: look up the per-variable BC and convert to internal Dict
@inline _get_spline_bc(bc_dict::Dict, key) = _convert_bc(_get_bc(bc_dict, key), :spline)
@inline _get_chebyshev_bc(bc_dict::Dict, key) = _convert_bc(_get_bc(bc_dict, key), :chebyshev)

# ────────────────────────────────────────────────────────────────────────────
# BoundaryConditions → internal Dict conversion layer
# ────────────────────────────────────────────────────────────────────────────

"""Convert a `BoundaryConditions` to the CubicBSpline internal Dict."""
function _bc_to_spline_dict(bc::BoundaryConditions)
    bc.periodic && return CubicBSpline.PERIODIC

    r = bc_rank(bc)
    if r == 0
        return CubicBSpline.R0
    elseif r == 1
        if bc.u !== nothing
            return Dict("α1" => -4.0, "β1" => -1.0)       # Dirichlet (R1T0)
        elseif bc.du !== nothing
            return Dict("α1" => 0.0, "β1" => 1.0)          # Neumann (R1T1)
        elseif bc.d2u !== nothing
            return Dict("α1" => 2.0, "β1" => -1.0)         # 2nd deriv (R1T2)
        elseif bc.robin !== nothing
            α, β, _ = bc.robin
            λ = -β / α                                      # Ooyama λ parameter
            return Dict("α1" => -4.0/(3λ + 1),
                        "β1" => (3λ - 1)/(3λ + 1))         # Robin (R1T10(λ))
        end
    elseif r == 2
        if bc.u !== nothing && bc.du !== nothing
            return Dict("α2" => 1.0, "β2" => -0.5)         # R2T10
        elseif bc.u !== nothing && bc.d2u !== nothing
            return Dict("α2" => -1.0, "β2" => 0.0)         # R2T20
        else
            throw(ArgumentError(
                "Unsupported rank-2 BC combination for CubicBSpline: " *
                "du + d2u without u is not defined"))
        end
    elseif r == 3
        return is_inhomogeneous(bc) ? Dict("R3X" => 0) : Dict("R3" => 0)
    end
end

"""Convert a `BoundaryConditions` to the Chebyshev internal Dict."""
function _bc_to_chebyshev_dict(bc::BoundaryConditions)
    bc.periodic && throw(ArgumentError("PeriodicBC is not supported for Chebyshev basis"))
    bc.robin !== nothing && throw(ArgumentError("RobinBC is not supported for Chebyshev basis"))

    r = bc_rank(bc)
    if r == 0
        return Chebyshev.R0
    elseif r == 1
        if bc.u !== nothing
            return Dict("α0" => bc.u)           # R1T0 (Dirichlet)
        elseif bc.du !== nothing
            return Dict("α1" => bc.du)           # R1T1 (Neumann)
        elseif bc.d2u !== nothing
            return Dict("α2" => bc.d2u)          # R1T2 (2nd derivative)
        end
    else
        throw(ArgumentError("Rank-$r BCs are not yet implemented for Chebyshev basis"))
    end
end

"""Validate that a `BoundaryConditions` is periodic (the only valid Fourier BC)."""
function _validate_fourier_bc(bc::BoundaryConditions)
    if !bc.periodic
        throw(ArgumentError("Fourier basis requires PeriodicBC"))
    end
    return Fourier.PERIODIC
end

"""
    _convert_bc(bc, basis_type::Symbol)

Convert a boundary condition to the internal Dict representation for the given
basis type (`:spline`, `:chebyshev`, or `:fourier`).  Legacy Dict BCs are
passed through unchanged.
"""
function _convert_bc(bc::BoundaryConditions, basis_type::Symbol)
    if basis_type === :spline
        return _bc_to_spline_dict(bc)
    elseif basis_type === :chebyshev
        return _bc_to_chebyshev_dict(bc)
    elseif basis_type === :fourier
        return _validate_fourier_bc(bc)
    else
        throw(ArgumentError("Unknown basis type: $basis_type"))
    end
end

# Pass-through for legacy Dict BCs
_convert_bc(bc::Dict, ::Symbol) = bc

# ────────────────────────────────────────────────────────────────────────────
# Per-geometry internal creation functions
# ────────────────────────────────────────────────────────────────────────────

# 1D Cartesian (R, Spline1D)
function _create_cartesian_1d(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    splines = Array{Spline1D}(undef, 1, nvars)
    ibasis  = SplineBasisArray(splines)
    jbasis  = NoBasisArray()
    kbasis  = NoBasisArray()
    spectral = zeros(Float64, gp.b_iDim, nvars)
    physical = zeros(Float64, gp.iDim, nvars, 3)

    grid = SpringsteelGrid{CartesianGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    for key in keys(gp.vars)
        var_l_q = get(gp.l_q, key, get(gp.l_q, "default", 2.0))
        grid.ibasis.data[1, gp.vars[key]] = Spline1D(SplineParameters(
            xmin      = gp.iMin,
            xmax      = gp.iMax,
            num_cells = gp.num_cells,
            mubar     = gp.mubar,
            quadrature = gp.quadrature,
            l_q       = var_l_q,
            BCL       = _get_spline_bc(gp.BCL, key),
            BCR       = _get_spline_bc(gp.BCR, key),
            weight    = gp.i_weight))
    end
    return grid
end

# 2D Cartesian Spline×Chebyshev (RZ)
function _create_cartesian_2d_rz(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    # ibasis: b_kDim splines per variable (one per Chebyshev mode)
    splines  = Array{Spline1D}(undef, gp.b_kDim, nvars)
    columns  = Array{Chebyshev1D}(undef, nvars)
    ibasis   = SplineBasisArray(splines)
    jbasis   = NoBasisArray()
    kbasis   = ChebyshevBasisArray(columns)

    spec_dim = gp.b_kDim * gp.b_iDim
    phys_dim = gp.iDim * gp.kDim
    spectral = zeros(Float64, spec_dim, nvars)
    physical = zeros(Float64, phys_dim, nvars, 5)

    grid = SpringsteelGrid{CartesianGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    for key in keys(gp.vars)
        v = gp.vars[key]
        var_l_q = get(gp.l_q, key, get(gp.l_q, "default", 2.0))
        # One spline per Chebyshev mode
        for z in 1:gp.b_kDim
            grid.ibasis.data[z, v] = Spline1D(SplineParameters(
                xmin      = gp.iMin,
                xmax      = gp.iMax,
                num_cells = gp.num_cells,
                mubar     = gp.mubar,
                quadrature = gp.quadrature,
                l_q       = var_l_q,
                BCL       = _get_spline_bc(gp.BCL, key),
                BCR       = _get_spline_bc(gp.BCR, key),
                weight    = gp.i_weight))
        end
        grid.kbasis.data[v] = Chebyshev1D(ChebyshevParameters(
            zmin = gp.kMin,
            zmax = gp.kMax,
            zDim = gp.kDim,
            bDim = gp.b_kDim,
            BCB  = _get_chebyshev_bc(gp.BCB, key),
            BCT  = _get_chebyshev_bc(gp.BCT, key)))
    end
    return grid
end

# 2D Cartesian Spline×Spline with the vertical in k (RiRk): spline-i × spline-k.
# Identical structure to RZ except the kbasis is a cubic B-spline instead of
# Chebyshev, so the vertical stays in the k-slot (one column per variable).
function _create_cartesian_2d_rirk(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    # ibasis: b_kDim splines per variable (one per vertical spline mode)
    splines  = Array{Spline1D}(undef, gp.b_kDim, nvars)
    columns  = Array{Spline1D}(undef, nvars)
    ibasis   = SplineBasisArray(splines)
    jbasis   = NoBasisArray()
    # Per-column R1T1X wall derivatives (see `SplineBasisArray.wall_du`). Always
    # allocated — iDim x nvars x 2 doubles is negligible — and only consulted for
    # variables whose k-BC actually declares X1, so nothing else pays for it.
    kbasis   = SplineBasisArray(columns, zeros(Float64, gp.iDim, nvars, 2, 3))

    spec_dim = gp.b_kDim * gp.b_iDim
    phys_dim = gp.iDim * gp.kDim
    spectral = zeros(Float64, spec_dim, nvars)
    physical = zeros(Float64, phys_dim, nvars, 5)

    grid = SpringsteelGrid{CartesianGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    nc_k = gp.num_cells_k
    for key in keys(gp.vars)
        v = gp.vars[key]
        var_l_q   = get(gp.l_q, key, get(gp.l_q, "default", 2.0))
        var_l_q_k = get(gp.l_q, string(key, "_k"), var_l_q)
        # One horizontal spline per vertical spline mode. NOTE what an i-leg coefficient
        # bound constrains here: this leg fits the k-direction B-coefficients ⟨φ_z, u⟩ as
        # functions of x, not the field itself. A bound of 0 carries through unchanged (the
        # basis is non-negative, so u ≥ 0 ⟹ ⟨φ_z, u⟩ ≥ 0); a NONZERO bound would have to be
        # scaled by the k-direction basis integral, so it is rejected rather than silently
        # applied as the wrong constraint. See the MULTI-DIMENSIONAL DESIGN note in
        # CubicBSpline.jl.
        i_lower = _positivity_bound(gp, key, :i, gp.num_cells + 3)
        (i_lower === nothing || all(iszero, i_lower)) || error(
            "positivity[\"$key\"][:i] must be 0.0 on a RiRk grid: the i-leg fits the " *
            "k-direction B-coefficients, so a nonzero physical bound does not carry " *
            "through unscaled. Bound the k-leg instead.")
        for z in 1:gp.b_kDim
            grid.ibasis.data[z, v] = Spline1D(SplineParameters(
                    xmin      = gp.iMin,
                    xmax      = gp.iMax,
                    num_cells = gp.num_cells,
                    mubar     = gp.mubar,
                    quadrature = gp.quadrature,
                    l_q       = var_l_q,
                    BCL       = _get_spline_bc(gp.BCL, key),
                    BCR       = _get_spline_bc(gp.BCR, key),
                    weight    = gp.i_weight);
                lower = i_lower)
        end
        grid.kbasis.data[v] = Spline1D(SplineParameters(
                xmin      = gp.kMin,
                xmax      = gp.kMax,
                num_cells = nc_k,
                mubar     = gp.mubar,
                quadrature = gp.quadrature,
                l_q       = var_l_q_k,
                BCL       = _get_spline_bc(gp.BCB, key),
                BCR       = _get_spline_bc(gp.BCT, key));
            lower = _positivity_bound(gp, key, :k, nc_k + 3))
    end
    return grid
end

"""
    _positivity_bound(gp, var_name, dir, bDim) -> Vector{Float64} or nothing

Resolve `gp.positivity` for one variable and direction into a coefficient-space lower bound.

A uniform physical bound `c` maps to the constant coefficient vector `fill(c, bDim)`: cubic
B-splines partition unity, so a constant field has every coefficient equal to it, and
`aᵢ ≥ c ∀i` gives `f(x) ≥ c` everywhere. Returns `nothing` when no rule matches, which leaves
the spline unconstrained and the transform bit-identical.
"""
function _positivity_bound(gp::SpringsteelGridParameters, var_name::String,
                           dir::Symbol, bDim::Int)
    bound = _resolve_spline_filter(gp.positivity, var_name, dir)
    bound === nothing && return nothing
    return fill(Float64(bound), bDim)
end

# 2D Cartesian Spline×Spline (RR, Spline2D)
function _create_cartesian_2d_rr(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    # ibasis: b_jDim splines per variable (one per j spectral mode)
    splines = Array{Spline1D}(undef, gp.b_jDim, nvars)
    rings   = Array{Spline1D}(undef, gp.iDim, nvars)
    ibasis  = SplineBasisArray(splines)
    jbasis  = SplineBasisArray(rings)
    kbasis  = NoBasisArray()

    spec_dim = gp.b_iDim * gp.b_jDim
    phys_dim = gp.iDim * gp.jDim
    spectral = zeros(Float64, spec_dim, nvars)
    physical = zeros(Float64, phys_dim, nvars, 5)

    grid = SpringsteelGrid{CartesianGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    nc_j = gp.num_cells_j
    for key in keys(gp.vars)
        v = gp.vars[key]
        var_l_q_i = get(gp.l_q, key, get(gp.l_q, "default", 2.0))
        var_l_q_j = get(gp.l_q, string(key, "_j"), var_l_q_i)
        for j in 1:gp.b_jDim
            grid.ibasis.data[j, v] = Spline1D(SplineParameters(
                xmin      = gp.iMin,
                xmax      = gp.iMax,
                num_cells = gp.num_cells,
                mubar     = gp.mubar,
                quadrature = gp.quadrature,
                l_q       = var_l_q_i,
                BCL       = _get_spline_bc(gp.BCL, key),
                BCR       = _get_spline_bc(gp.BCR, key)))
        end
        for r in 1:gp.iDim
            grid.jbasis.data[r, v] = Spline1D(SplineParameters(
                xmin      = gp.jMin,
                xmax      = gp.jMax,
                num_cells = nc_j,
                mubar     = gp.mubar,
                quadrature = gp.quadrature,
                l_q       = var_l_q_j,
                BCL       = _get_spline_bc(gp.BCD, key),
                BCR       = _get_spline_bc(gp.BCU, key)))
        end
    end
    return grid
end

# 3D Cartesian Spline×Spline×Spline (RRR)
function _create_cartesian_3d_rrr(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    splines  = Array{Spline1D}(undef, gp.b_jDim, gp.b_kDim, nvars)
    rings    = Array{Spline1D}(undef, gp.iDim, gp.b_kDim, nvars)
    columns  = Array{Spline1D}(undef, gp.iDim, gp.jDim, nvars)
    ibasis   = SplineBasisArray(splines)
    jbasis   = SplineBasisArray(rings)
    kbasis   = SplineBasisArray(columns)

    spec_dim = gp.b_iDim * gp.b_jDim * gp.b_kDim
    phys_dim = gp.iDim * gp.jDim * gp.kDim
    spectral = zeros(Float64, spec_dim, nvars)
    physical = zeros(Float64, phys_dim, nvars, 7)

    grid = SpringsteelGrid{CartesianGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    nc_j = gp.num_cells_j
    nc_k = gp.num_cells_k
    for key in keys(gp.vars)
        v = gp.vars[key]
        var_l_q_i = get(gp.l_q, key, get(gp.l_q, "default", 2.0))
        var_l_q_j = get(gp.l_q, string(key, "_j"), var_l_q_i)
        var_l_q_k = get(gp.l_q, string(key, "_k"), var_l_q_i)
        for j in 1:gp.b_jDim, z in 1:gp.b_kDim
            grid.ibasis.data[j, z, v] = Spline1D(SplineParameters(
                xmin      = gp.iMin, xmax = gp.iMax,
                num_cells = gp.num_cells, mubar = gp.mubar,
                quadrature = gp.quadrature, l_q = var_l_q_i,
                BCL       = _get_spline_bc(gp.BCL, key), BCR = _get_spline_bc(gp.BCR, key)))
        end
        for r in 1:gp.iDim, z in 1:gp.b_kDim
            grid.jbasis.data[r, z, v] = Spline1D(SplineParameters(
                xmin      = gp.jMin, xmax = gp.jMax,
                num_cells = nc_j, mubar = gp.mubar,
                quadrature = gp.quadrature, l_q = var_l_q_j,
                BCL       = _get_spline_bc(gp.BCD, key), BCR = _get_spline_bc(gp.BCU, key)))
        end
        for r in 1:gp.iDim, l in 1:gp.jDim
            grid.kbasis.data[r, l, v] = Spline1D(SplineParameters(
                xmin      = gp.kMin, xmax = gp.kMax,
                num_cells = nc_k, mubar = gp.mubar,
                quadrature = gp.quadrature, l_q = var_l_q_k,
                BCL       = _get_spline_bc(gp.BCB, key), BCR = _get_spline_bc(gp.BCT, key)))
        end
    end
    return grid
end

function _get_or_build_ring_shared(fp::FourierParameters)
    return Fourier.Fourier1D(fp)
end

# Internal helper: build cylindrical or spherical Fourier rings into pre-allocated array
function _fill_fourier_rings_cyl!(rings_arr, gp::SpringsteelGridParameters,
                                  var_kmax::Int, idx2::Int)
    iDim = gp.iDim
    for r in 1:iDim
        ri = r + gp.patchOffsetL
        lpoints, kcap_ring = _cyl_ring_dims(ri, gp)
        kmax_ring = var_kmax >= 0 ? min(var_kmax, kcap_ring) : kcap_ring
        dl     = 2π / lpoints
        offset = 0.5 * dl * _cyl_ring_offset_index(ri, gp)
        fp = FourierParameters(
            ymin  = offset,
            yDim  = lpoints,
            kmax  = kmax_ring,
            bDim  = kcap_ring * 2 + 1)
        rings_arr[r, idx2] = _get_or_build_ring_shared(fp)
    end
end

function _fill_fourier_rings_sph!(rings_arr, gp::SpringsteelGridParameters, mishpts,
                                  var_kmax::Int, idx2::Int)
    iDim   = gp.iDim
    max_ri = iDim + gp.patchOffsetL
    # The azimuthal offset counts the rings of the PATCH: a tile's first ring is not ring 1
    first  = (gp.spectralIndexL - 1) * gp.mubar
    for r in 1:iDim
        theta = mishpts[r]
        lpoints, kmax_ring = _sph_ring_dims(theta, max_ri)
        if var_kmax >= 0; kmax_ring = min(var_kmax, kmax_ring); end
        dl     = 2π / lpoints
        offset = 0.5 * dl * (r + first)
        fp = FourierParameters(
            ymin  = offset,
            yDim  = lpoints,
            kmax  = kmax_ring,
            bDim  = 1 + 2 * kmax_ring)
        rings_arr[r, idx2] = _get_or_build_ring_shared(fp)
    end
end

# ── Metric weight of the i-direction spline fit (`SpringsteelGridParameters.i_weight`) ──────
#
# A weight is a property of the i basis' METRIC, `SplineParameters.weight` (w(x) in the fit
# Σ W w (u − f)² + ε_q ∫ w (u‴)²), so a grid only decides whether its i coordinate IS that
# metric's coordinate. `:radial` (w = x) is the cylindrical radius: an axisymmetric cylinder read
# off a Cartesian spline-i grid (R, RZ, RiRk) and the Fourier-azimuth cylinders (RL, RLZ, RLR).
# On the latter EVERY radial spline takes it -- wavenumber 0 and the cosine and sine parts of every
# k: by ring Parseval (the ring coefficients are amplitudes, independent of the ring's point
# count) the least-squares fit in the cylindrical metric Σ W r (2π/N) (u − f)² decouples exactly
# into one radial fit per wavenumber and part, all with the weight r, so the refit is one
# projection self-adjoint in that metric. Only wavenumber 0 carries ∫ f r dr dλ. The spherical
# grids' i coordinate is a latitude, whose metric is a different weight (not implemented), and
# the Cartesian 2-D/3-D spline grids have no radius: both refuse every weight but `:none`.
# Adding a geometry or a weight is one entry here plus the weight's `_wq` in CubicBSpline.
const _I_WEIGHT_GEOMETRIES = Dict{Symbol,NTuple{7,String}}(
    :radial => ("R", "Spline1D", "RZ", "RiRk", "RL", "RLZ", "RLR"))

function _validate_i_weight(w::Symbol, geom::String, geometry)
    w === :none && return nothing
    haskey(_I_WEIGHT_GEOMETRIES, w) || throw(ArgumentError(
        "Unknown i_weight $(repr(w)). Use :none or one of $(sort(collect(keys(_I_WEIGHT_GEOMETRIES))))."))
    geom in _I_WEIGHT_GEOMETRIES[w] || throw(ArgumentError(
        "i_weight = $(repr(w)) is supported on the $(join(_I_WEIGHT_GEOMETRIES[w], ", ")) grids " *
        "only (their i coordinate is a cylindrical radius); got geometry $(repr(geometry))."))
    return nothing
end

# ── Axis treatment of the Fourier-azimuth cylinders (RL, RLZ, RLR) ───────────────────────────
#
# Ring i (global index i' = patchOffsetL + i) carries the wavenumbers k ≤ min(max_wavenumber,
# i'), and each wavenumber k has its own radial fit (cosine and sine part). By default all of
# them use the variable's two shared splines `ibasis.data[2:3, v]`, so every wavenumber has the
# variable's BCL, and wavenumber k's spline is fitted to its ring amplitudes with zeros on the
# rings that cannot carry it (the inverse discards its values there). Three opt-in keys give
# wavenumber k its OWN spline instead (`SplineBasisArray.wn`, read through `_wn_spline`):
#
#   wavenumber_cut = :ring_zeros   the spline is constrained to vanish at the rings that cannot
#                                  carry k (`SplineParameters.zero_mish_left`): those rings are
#                                  the first k - 1 - patchOffsetL mish points of this grid.
#   BCL_wavenumber / axis_regularity   a left (axis) BC per wavenumber.
#
# Only the SA solve depends on the spline (SB and SI do not), so the forward transform, the
# spectral layout, the B-vectors, halos and checkpoints are unchanged by all three.

const _WAVENUMBER_CUT_MODES = (:none, :ring_zeros)
const _AXIS_REGULARITY_KINDS = (:none, :scalar, :vector)
const _AXIS_KEY_GEOMETRIES = ("RL", "RLZ", "RLR")

# Regularity at r = 0 of wavenumber m: a scalar behaves as r^|m| (m = 0 zero slope, m = 1 zero
# value, |m| ≥ 2 zero value and slope); a polar vector component (u_r, u_λ) as r^(|m|-1)
# (m = 0 zero value, |m| = 1 zero slope with a free value: flow across the axis, |m| ≥ 2 zero
# value). The exact |m| = 1 vector condition also couples u_r and u_λ, which a per-variable BC
# cannot express. Each entry applies from its wavenumber up to the next one.
const _AXIS_REGULARITY_BCS = Dict{Symbol,Vector{Pair{Int,Dict}}}(
    :scalar => Pair{Int,Dict}[0 => CubicBSpline.R1T1, 1 => CubicBSpline.R1T0, 2 => CubicBSpline.R2T10],
    :vector => Pair{Int,Dict}[0 => CubicBSpline.R1T0, 1 => CubicBSpline.R1T1, 2 => CubicBSpline.R1T0])

_var_lookup(d::Dict, key, default) = get(d, key, get(d, "default", default))

_spline_bc_inhomogeneous(bc::Dict) = haskey(bc, "R3X") || haskey(bc, "X1")

# The per-wavenumber left-BC table of one variable, sorted by wavenumber, or `nothing`.
function _axis_bc_table(gp::SpringsteelGridParameters, key::String)
    tbl = _var_lookup(gp.BCL_wavenumber, key, nothing)
    reg = _var_lookup(gp.axis_regularity, key, :none)
    if tbl !== nothing && !isempty(tbl)
        reg === :none || throw(ArgumentError(
            "variable $(repr(key)) sets both BCL_wavenumber and axis_regularity; set one"))
        out = Pair{Int,Dict}[]
        for (m, bc) in tbl
            m >= 0 || throw(ArgumentError(
                "BCL_wavenumber[$(repr(key))] keys are wavenumbers ≥ 0, got $m"))
            bc isa BoundaryConditions && is_inhomogeneous(bc) && throw(ArgumentError(
                "BCL_wavenumber[$(repr(key))][$m] = $bc is inhomogeneous; only homogeneous BCs " *
                "can be set per wavenumber"))
            d = _convert_bc(bc, :spline)
            (d == CubicBSpline.PERIODIC || _spline_bc_inhomogeneous(d)) && throw(ArgumentError(
                "BCL_wavenumber[$(repr(key))][$m] = $d: PERIODIC and inhomogeneous (R3X, R1T1X) " *
                "BCs cannot be set per wavenumber"))
            push!(out, m => d)
        end
        return sort!(out; by = first)
    end
    reg === :none && return nothing
    return _AXIS_REGULARITY_BCS[reg]
end

function _bc_at(tbl::Vector{Pair{Int,Dict}}, k::Int, base::Dict)
    i = findlast(p -> first(p) <= k, tbl)
    return i === nothing ? base : last(tbl[i])
end

function _validate_wavenumber_keys(gp::SpringsteelGridParameters, geom::String)
    for (key, m) in gp.wavenumber_cut
        m in _WAVENUMBER_CUT_MODES || throw(ArgumentError(
            "Unknown wavenumber_cut $(repr(m)) for $(repr(key)). Use one of $(_WAVENUMBER_CUT_MODES)."))
    end
    for (key, a) in gp.axis_regularity
        a in _AXIS_REGULARITY_KINDS || throw(ArgumentError(
            "Unknown axis_regularity $(repr(a)) for $(repr(key)). Use one of $(_AXIS_REGULARITY_KINDS)."))
    end
    active = any(!=(:none), values(gp.wavenumber_cut)) || any(!=(:none), values(gp.axis_regularity)) ||
             any(!isempty, values(gp.BCL_wavenumber))
    active || return nothing
    geom in _AXIS_KEY_GEOMETRIES || throw(ArgumentError(
        "wavenumber_cut, BCL_wavenumber and axis_regularity are supported on the " *
        "$(join(_AXIS_KEY_GEOMETRIES, ", ")) grids only (a Fourier azimuth whose ring i carries " *
        "wavenumbers k ≤ i); got geometry $(repr(gp.geometry))."))
    for key in keys(gp.vars)
        tbl = _axis_bc_table(gp, key)
        cut = _var_lookup(gp.wavenumber_cut, key, :none) !== :none
        (tbl === nothing && !cut) && continue
        _spline_bc_inhomogeneous(_get_spline_bc(gp.BCL, key)) && throw(ArgumentError(
            "variable $(repr(key)) has the inhomogeneous BCL $(_get_spline_bc(gp.BCL, key)) " *
            "(an interface), which wavenumber_cut / BCL_wavenumber / axis_regularity refuse"))
    end
    return nothing
end

_with_spline_bcl(sp::CubicBSpline.SplineParameters, bcl::Dict) = CubicBSpline.SplineParameters(
    xmin = sp.xmin, xmax = sp.xmax, num_cells = sp.num_cells, mubar = sp.mubar,
    quadrature = sp.quadrature, l_q = sp.l_q, BCL = bcl, BCR = sp.BCR, weight = sp.weight,
    zero_mish_left = sp.zero_mish_left)

_with_zero_mish(sp::CubicBSpline.SplineParameters, n::Int) = CubicBSpline.SplineParameters(
    xmin = sp.xmin, xmax = sp.xmax, num_cells = sp.num_cells, mubar = sp.mubar,
    quadrature = sp.quadrature, l_q = sp.l_q, BCL = sp.BCL, BCR = sp.BCR, weight = sp.weight,
    zero_mish_left = n)

# Largest wavenumber any ring of variable v carries (max_wavenumber and the ring capacity).
# RL keeps one ring set per variable; RLZ / RLR share (iDim, b_kDim) rings across variables.
function _ring_kcap(grid::SpringsteelGrid, v::Int)
    rings = grid.jbasis.data
    col = _normalize_geometry(grid.params.geometry) == "RL" ? v : 1
    return maximum(rings[r, col].params.kmax for r in 1:size(rings, 1))
end

# Number of this grid's rings (its first mish points) that cannot carry wavenumber k, i.e. whose
# capacity N/4 - 1 is below k. The capacity is non-decreasing outward (= i' up to a ring cap,
# then constant), so for every k some ring carries (k ≤ the cap's capacity) the non-carrying
# rings are a LEADING set; above that capacity no ring carries k and the caller takes no
# constraint (see _install_wavenumber_splines). Without a cap this is clamp(k-1-patchOffsetL,0,iDim).
function _noncarrying_rings(gp::SpringsteelGridParameters, k::Int)
    n = 0
    for r in 1:gp.iDim
        _cyl_ring_dims(r + gp.patchOffsetL, gp)[2] < k || break
        n += 1
    end
    return n
end

# Give every wavenumber of an opted-in variable its own radial spline (see above). Returns the
# grid itself, untouched, when no variable opts in. Splines are shared wherever the parameters
# coincide: one pair (cos, sin) per distinct BC per variable owns the working buffers, and the
# point-constrained splines of `:ring_zeros` borrow them (`_Spline1D_sharing_buffers`), so each
# constrained wavenumber costs only its small factor. Above the rings' wavenumber cap every ring
# holds zeros and the fit is zero with any spline, so those wavenumbers take no constraint.
function _install_wavenumber_splines(grid::SpringsteelGrid)
    gp = grid.params
    tables = Dict(key => _axis_bc_table(gp, key) for key in keys(gp.vars))
    cuts = Dict(key => _var_lookup(gp.wavenumber_cut, key, :none) === :ring_zeros for key in keys(gp.vars))
    (any(!isnothing, values(tables)) || any(values(cuts))) || return grid
    data = grid.ibasis.data
    kDim_wn = gp.iDim + gp.patchOffsetL
    wn = Array{Spline1D,3}(undef, 2, kDim_wn, length(gp.vars))
    for key in keys(gp.vars)
        v = gp.vars[key]
        tbl = tables[key]
        base_bcl = data[2, v].params.BCL
        if tbl !== nothing
            bc0 = _bc_at(tbl, 0, base_bcl)
            bc0 == data[1, v].params.BCL || (data[1, v] = Spline1D(_with_spline_bcl(data[1, v].params, bc0)))
        end
        kcap = cuts[key] ? min(kDim_wn, _ring_kcap(grid, v)) : 0
        owners = Dict{Dict,NTuple{2,Spline1D}}()
        for k in 1:kDim_wn
            bck = tbl === nothing ? base_bcl : _bc_at(tbl, k, base_bcl)
            own = get!(owners, bck) do
                bck == base_bcl ? (data[2, v], data[3, v]) :
                    (Spline1D(_with_spline_bcl(data[2, v].params, bck)),
                     Spline1D(_with_spline_bcl(data[3, v].params, bck)))
            end
            nz = k <= kcap ? _noncarrying_rings(gp, k) : 0
            for part in 1:2
                o = own[part]
                wn[part, k, v] = nz == 0 ? o :
                    CubicBSpline._Spline1D_sharing_buffers(_with_zero_mish(o.params, nz), o)
            end
        end
    end
    ib = typeof(grid.ibasis)(data, grid.ibasis.wall_du, wn)
    return typeof(grid)(gp, ib, grid.jbasis, grid.kbasis, grid.spectral, grid.physical)
end

# 2D Cylindrical Spline×Fourier (RL)
function _create_cylindrical_2d_rl(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    splines = Array{Spline1D}(undef, 3, nvars)   # 3 splines per var (k=0, cos, sin)
    rings   = Array{Fourier1D}(undef, gp.iDim, nvars)
    ibasis  = SplineBasisArray(splines)
    jbasis  = FourierBasisArray(rings)
    kbasis  = NoBasisArray()

    # Spectral layout: wavenumber-interleaved uniform blocks of b_iDim coefficients.
    # Total rows = b_iDim * (1 + 2*kDim) where kDim = iDim + patchOffsetL.
    # (Using b_jDim — the triangular sum of per-ring Fourier modes — over-allocates
    # for patches and under-allocates for tiles, producing OOB writes in spectralTransform!.)
    kDim_fourier = gp.iDim + gp.patchOffsetL
    spec_dim     = gp.b_iDim * (1 + 2 * kDim_fourier)
    spectral = zeros(Float64, spec_dim, nvars)
    physical = zeros(Float64, gp.jDim, nvars, 5)

    grid = SpringsteelGrid{CylindricalGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)


    for key in keys(gp.vars)
        v = gp.vars[key]
        var_l_q = get(gp.l_q, key, get(gp.l_q, "default", 2.0))
        for i in 1:3
            grid.ibasis.data[i, v] = Spline1D(SplineParameters(
                xmin      = gp.iMin,
                xmax      = gp.iMax,
                num_cells = gp.num_cells,
                mubar     = gp.mubar,
                quadrature = gp.quadrature,
                l_q       = var_l_q,
                BCL       = _get_spline_bc(gp.BCL, key),
                BCR       = _get_spline_bc(gp.BCR, key),
                weight    = gp.i_weight))
        end
        var_kmax = get(gp.max_wavenumber, key, get(gp.max_wavenumber, "default", -1))
        _fill_fourier_rings_cyl!(grid.jbasis.data, gp, var_kmax, v)
    end
    return _install_wavenumber_splines(grid)
end

# 3D Cylindrical Spline×Fourier×Chebyshev (RLZ)
function _create_cylindrical_3d_rlz(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    # ibasis: b_kDim splines per var (one per Chebyshev mode)
    splines  = Array{Spline1D}(undef, gp.b_kDim, nvars)
    # jbasis: rings indexed (iDim, b_kDim) — shared across vars
    rings    = Array{Fourier1D}(undef, gp.iDim, gp.b_kDim)
    columns  = Array{Chebyshev1D}(undef, nvars)
    ibasis   = SplineBasisArray(splines)
    jbasis   = FourierBasisArray(rings)
    kbasis   = ChebyshevBasisArray(columns)

    kDim_fourier = gp.iDim + gp.patchOffsetL
    spec_dim     = gp.b_kDim * gp.b_iDim * (1 + 2 * kDim_fourier)
    phys_dim     = gp.kDim * gp.jDim
    spectral = zeros(Float64, spec_dim, nvars)
    physical = zeros(Float64, phys_dim, nvars, 7)

    grid = SpringsteelGrid{CylindricalGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    for key in keys(gp.vars)
        v = gp.vars[key]
        var_l_q = get(gp.l_q, key, get(gp.l_q, "default", 2.0))
        for z in 1:gp.b_kDim
            grid.ibasis.data[z, v] = Spline1D(SplineParameters(
                xmin      = gp.iMin,
                xmax      = gp.iMax,
                num_cells = gp.num_cells,
                mubar     = gp.mubar,
                quadrature = gp.quadrature,
                l_q       = var_l_q,
                BCL       = _get_spline_bc(gp.BCL, key),
                BCR       = _get_spline_bc(gp.BCR, key),
                weight    = gp.i_weight))
        end
        grid.kbasis.data[v] = Chebyshev1D(ChebyshevParameters(
            zmin = gp.kMin,
            zmax = gp.kMax,
            zDim = gp.kDim,
            bDim = gp.b_kDim,
            BCB  = _get_chebyshev_bc(gp.BCB, key),
            BCT  = _get_chebyshev_bc(gp.BCT, key)))
    end
    # Rings shared across vars: use default (or last) var_kmax
    var_kmax = get(gp.max_wavenumber, "default", -1)
    for key in keys(gp.vars)
        var_kmax = get(gp.max_wavenumber, key, var_kmax)
    end

    for b in 1:gp.b_kDim
        _fill_fourier_rings_cyl!(grid.jbasis.data, gp, var_kmax, b)
    end
    return _install_wavenumber_splines(grid)
end

# 2D Spherical Spline×Fourier (SL)
function _create_spherical_2d_sl(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    mishpts = _i_mishpoints(gp)
    splines = Array{Spline1D}(undef, 3, nvars)
    rings   = Array{Fourier1D}(undef, gp.iDim, nvars)
    ibasis  = SplineBasisArray(splines)
    jbasis  = FourierBasisArray(rings)
    kbasis  = NoBasisArray()

    # Spectral layout: wavenumber-interleaved uniform blocks of b_iDim coefficients.
    # Total rows = b_iDim * (1 + 2*kDim) where kDim = iDim + patchOffsetL.
    # (Using b_jDim — the sum of per-ring Fourier modes — would under-allocate for
    # tiles near the poles where b_jDim < b_iDim*(1+2*kDim).)
    kDim_fourier = gp.iDim + gp.patchOffsetL
    spec_dim     = gp.b_iDim * (1 + 2 * kDim_fourier)
    spectral = zeros(Float64, spec_dim, nvars)
    physical = zeros(Float64, gp.jDim, nvars, 5)

    grid = SpringsteelGrid{SphericalGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)


    for key in keys(gp.vars)
        v = gp.vars[key]
        var_l_q = get(gp.l_q, key, get(gp.l_q, "default", 2.0))
        for i in 1:3
            grid.ibasis.data[i, v] = Spline1D(SplineParameters(
                xmin      = gp.iMin,
                xmax      = gp.iMax,
                num_cells = gp.num_cells,
                mubar     = gp.mubar,
                quadrature = gp.quadrature,
                l_q       = var_l_q,
                BCL       = _get_spline_bc(gp.BCL, key),
                BCR       = _get_spline_bc(gp.BCR, key)))
        end
        var_kmax = get(gp.max_wavenumber, key, get(gp.max_wavenumber, "default", -1))
        _fill_fourier_rings_sph!(grid.jbasis.data, gp, mishpts, var_kmax, v)
    end
    return grid
end

# 3D Spherical Spline×Fourier×Chebyshev (SLZ)
function _create_spherical_3d_slz(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    mishpts = _i_mishpoints(gp)
    splines  = Array{Spline1D}(undef, gp.b_kDim, nvars)
    rings    = Array{Fourier1D}(undef, gp.iDim, gp.b_kDim)
    columns  = Array{Chebyshev1D}(undef, nvars)
    ibasis   = SplineBasisArray(splines)
    jbasis   = FourierBasisArray(rings)
    kbasis   = ChebyshevBasisArray(columns)

    max_ri       = gp.iDim + gp.patchOffsetL
    kDim_fourier = max_ri
    spec_dim     = gp.b_kDim * gp.b_iDim * (1 + 2 * kDim_fourier)
    phys_dim     = gp.kDim * gp.jDim
    spectral = zeros(Float64, spec_dim, nvars)
    physical = zeros(Float64, phys_dim, nvars, 7)

    grid = SpringsteelGrid{SphericalGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    for key in keys(gp.vars)
        v = gp.vars[key]
        var_l_q = get(gp.l_q, key, get(gp.l_q, "default", 2.0))
        for z in 1:gp.b_kDim
            grid.ibasis.data[z, v] = Spline1D(SplineParameters(
                xmin      = gp.iMin,
                xmax      = gp.iMax,
                num_cells = gp.num_cells,
                mubar     = gp.mubar,
                quadrature = gp.quadrature,
                l_q       = var_l_q,
                BCL       = _get_spline_bc(gp.BCL, key),
                BCR       = _get_spline_bc(gp.BCR, key)))
        end
        grid.kbasis.data[v] = Chebyshev1D(ChebyshevParameters(
            zmin = gp.kMin,
            zmax = gp.kMax,
            zDim = gp.kDim,
            bDim = gp.b_kDim,
            BCB  = _get_chebyshev_bc(gp.BCB, key),
            BCT  = _get_chebyshev_bc(gp.BCT, key)))
    end
    var_kmax = get(gp.max_wavenumber, "default", -1)
    for key in keys(gp.vars)
        var_kmax = get(gp.max_wavenumber, key, var_kmax)
    end

    for b in 1:gp.b_kDim
        _fill_fourier_rings_sph!(grid.jbasis.data, gp, mishpts, var_kmax, b)
    end
    return grid
end

# 3D Cylindrical Spline×Fourier×Spline (RLR)
# Drop-in replacement for RLZ where the k-direction uses CubicBSpline rather
# than Chebyshev — gains the full spline BC menu (R3X, Robin, Cauchy, …) at
# the cost of mish-vs-collocation point counts.
function _create_cylindrical_3d_rlr(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    splines = Array{Spline1D}(undef, gp.b_kDim, nvars)   # ibasis: per-z splines
    rings   = Array{Fourier1D}(undef, gp.iDim, gp.b_kDim)
    columns = Array{Spline1D}(undef, nvars)              # kbasis: per-var spline
    ibasis  = SplineBasisArray(splines)
    jbasis  = FourierBasisArray(rings)
    kbasis  = SplineBasisArray(columns)

    kDim_fourier = gp.iDim + gp.patchOffsetL
    spec_dim     = gp.b_kDim * gp.b_iDim * (1 + 2 * kDim_fourier)
    phys_dim     = gp.kDim * gp.jDim
    spectral = zeros(Float64, spec_dim, nvars)
    physical = zeros(Float64, phys_dim, nvars, 7)

    grid = SpringsteelGrid{CylindricalGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    nc_k = gp.b_kDim - 3
    for key in keys(gp.vars)
        v = gp.vars[key]
        var_l_q   = get(gp.l_q, key, get(gp.l_q, "default", 2.0))
        var_l_q_k = get(gp.l_q, string(key, "_k"), var_l_q)
        for z in 1:gp.b_kDim
            grid.ibasis.data[z, v] = Spline1D(SplineParameters(
                xmin      = gp.iMin,
                xmax      = gp.iMax,
                num_cells = gp.num_cells,
                mubar     = gp.mubar,
                quadrature = gp.quadrature,
                l_q       = var_l_q,
                BCL       = _get_spline_bc(gp.BCL, key),
                BCR       = _get_spline_bc(gp.BCR, key),
                weight    = gp.i_weight))
        end
        grid.kbasis.data[v] = Spline1D(SplineParameters(
            xmin      = gp.kMin,
            xmax      = gp.kMax,
            num_cells = nc_k,
            mubar     = gp.mubar,
            quadrature = gp.quadrature,
            l_q       = var_l_q_k,
            BCL       = _get_spline_bc(gp.BCB, key),
            BCR       = _get_spline_bc(gp.BCT, key)))
    end

    var_kmax = get(gp.max_wavenumber, "default", -1)
    for key in keys(gp.vars)
        var_kmax = get(gp.max_wavenumber, key, var_kmax)
    end
    for b in 1:gp.b_kDim
        _fill_fourier_rings_cyl!(grid.jbasis.data, gp, var_kmax, b)
    end
    return _install_wavenumber_splines(grid)
end

# 3D Spherical Spline×Fourier×Spline (SLR)
function _create_spherical_3d_slr(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    mishpts = _i_mishpoints(gp)
    splines  = Array{Spline1D}(undef, gp.b_kDim, nvars)
    rings    = Array{Fourier1D}(undef, gp.iDim, gp.b_kDim)
    columns  = Array{Spline1D}(undef, nvars)
    ibasis   = SplineBasisArray(splines)
    jbasis   = FourierBasisArray(rings)
    kbasis   = SplineBasisArray(columns)

    kDim_fourier = gp.iDim + gp.patchOffsetL
    spec_dim     = gp.b_kDim * gp.b_iDim * (1 + 2 * kDim_fourier)
    phys_dim     = gp.kDim * gp.jDim
    spectral = zeros(Float64, spec_dim, nvars)
    physical = zeros(Float64, phys_dim, nvars, 7)

    grid = SpringsteelGrid{SphericalGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    nc_k = gp.b_kDim - 3
    for key in keys(gp.vars)
        v = gp.vars[key]
        var_l_q   = get(gp.l_q, key, get(gp.l_q, "default", 2.0))
        var_l_q_k = get(gp.l_q, string(key, "_k"), var_l_q)
        for z in 1:gp.b_kDim
            grid.ibasis.data[z, v] = Spline1D(SplineParameters(
                xmin      = gp.iMin,
                xmax      = gp.iMax,
                num_cells = gp.num_cells,
                mubar     = gp.mubar,
                quadrature = gp.quadrature,
                l_q       = var_l_q,
                BCL       = _get_spline_bc(gp.BCL, key),
                BCR       = _get_spline_bc(gp.BCR, key)))
        end
        grid.kbasis.data[v] = Spline1D(SplineParameters(
            xmin      = gp.kMin,
            xmax      = gp.kMax,
            num_cells = nc_k,
            mubar     = gp.mubar,
            quadrature = gp.quadrature,
            l_q       = var_l_q_k,
            BCL       = _get_spline_bc(gp.BCB, key),
            BCR       = _get_spline_bc(gp.BCT, key)))
    end

    var_kmax = get(gp.max_wavenumber, "default", -1)
    for key in keys(gp.vars)
        var_kmax = get(gp.max_wavenumber, key, var_kmax)
    end
    for b in 1:gp.b_kDim
        _fill_fourier_rings_sph!(grid.jbasis.data, gp, mishpts, var_kmax, b)
    end
    return grid
end

# ────────────────────────────────────────────────────────────────────────────
# Fourier-based and Chebyshev-based creation functions
# ────────────────────────────────────────────────────────────────────────────

# Helper: kmax for Fourier i-dimension (use max_wavenumber or derive from b_iDim)
@inline function _fourier_kmax_i(gp::SpringsteelGridParameters, key)
    kmax = get(gp.max_wavenumber, key, get(gp.max_wavenumber, "default", -1))
    kmax < 0 && (kmax = (gp.b_iDim - 1) ÷ 2)
    return kmax
end

# Helper: kmax for Fourier j-dimension
@inline function _fourier_kmax_j(gp::SpringsteelGridParameters, key)
    kmax = get(gp.max_wavenumber, string(key, "_j"), get(gp.max_wavenumber, "default", -1))
    kmax < 0 && (kmax = (gp.b_jDim - 1) ÷ 2)
    return kmax
end

# 1D Cartesian Fourier (L; aliases: Ring1D)
function _create_cartesian_1d_fourier(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    rings   = Array{Fourier1D}(undef, nvars)
    ibasis  = FourierBasisArray(rings)
    jbasis  = NoBasisArray()
    kbasis  = NoBasisArray()
    spectral = zeros(Float64, gp.b_iDim, nvars)
    physical = zeros(Float64, gp.iDim, nvars, 3)

    grid = SpringsteelGrid{CartesianGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    for key in keys(gp.vars)
        v      = gp.vars[key]
        kmax_i = _fourier_kmax_i(gp, key)
        grid.ibasis.data[v] = Fourier1D(FourierParameters(
            ymin = gp.iMin,
            yDim = gp.iDim,
            kmax = kmax_i,
            bDim = 2 * kmax_i + 1))
    end
    return grid
end

# 2D Cartesian Fourier×Fourier (LL; aliases: Ring2D)
function _create_cartesian_2d_fourier2d(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    i_rings = Array{Fourier1D}(undef, nvars)
    j_rings = Array{Fourier1D}(undef, nvars)
    ibasis  = FourierBasisArray(i_rings)
    jbasis  = FourierBasisArray(j_rings)
    kbasis  = NoBasisArray()
    spectral = zeros(Float64, gp.b_iDim * gp.b_jDim, nvars)
    physical = zeros(Float64, gp.iDim * gp.jDim, nvars, 5)

    grid = SpringsteelGrid{CartesianGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    for key in keys(gp.vars)
        v      = gp.vars[key]
        kmax_i = _fourier_kmax_i(gp, key)
        kmax_j = _fourier_kmax_j(gp, key)
        grid.ibasis.data[v] = Fourier1D(FourierParameters(
            ymin = gp.iMin,
            yDim = gp.iDim,
            kmax = kmax_i,
            bDim = 2 * kmax_i + 1))
        grid.jbasis.data[v] = Fourier1D(FourierParameters(
            ymin = gp.jMin,
            yDim = gp.jDim,
            kmax = kmax_j,
            bDim = 2 * kmax_j + 1))
    end
    return grid
end

# 3D Cartesian Fourier×Fourier×Chebyshev (LLZ; aliases: DoublyPeriodic)
function _create_cartesian_3d_doublyperiodic(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    i_rings = Array{Fourier1D}(undef, nvars)
    j_rings = Array{Fourier1D}(undef, nvars)
    columns = Array{Chebyshev1D}(undef, nvars)
    ibasis  = FourierBasisArray(i_rings)
    jbasis  = FourierBasisArray(j_rings)
    kbasis  = ChebyshevBasisArray(columns)
    spectral = zeros(Float64, gp.b_iDim * gp.b_jDim * gp.b_kDim, nvars)
    physical = zeros(Float64, gp.iDim * gp.jDim * gp.kDim, nvars, 7)

    grid = SpringsteelGrid{CartesianGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    for key in keys(gp.vars)
        v      = gp.vars[key]
        kmax_i = _fourier_kmax_i(gp, key)
        kmax_j = _fourier_kmax_j(gp, key)
        grid.ibasis.data[v] = Fourier1D(FourierParameters(
            ymin = gp.iMin,
            yDim = gp.iDim,
            kmax = kmax_i,
            bDim = 2 * kmax_i + 1))
        grid.jbasis.data[v] = Fourier1D(FourierParameters(
            ymin = gp.jMin,
            yDim = gp.jDim,
            kmax = kmax_j,
            bDim = 2 * kmax_j + 1))
        grid.kbasis.data[v] = Chebyshev1D(ChebyshevParameters(
            zmin = gp.kMin,
            zmax = gp.kMax,
            zDim = gp.kDim,
            bDim = gp.b_kDim,
            BCB  = _get_chebyshev_bc(gp.BCB, key),
            BCT  = _get_chebyshev_bc(gp.BCT, key)))
    end
    return grid
end

# 1D Cartesian Chebyshev (Z; aliases: Column1D)
# BCL/BCR map to bottom/top (zmin/zmax) boundary conditions.
function _create_cartesian_1d_chebyshev(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    columns = Array{Chebyshev1D}(undef, nvars)
    ibasis  = ChebyshevBasisArray(columns)
    jbasis  = NoBasisArray()
    kbasis  = NoBasisArray()
    spectral = zeros(Float64, gp.b_iDim, nvars)
    physical = zeros(Float64, gp.iDim, nvars, 3)

    grid = SpringsteelGrid{CartesianGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    for key in keys(gp.vars)
        v = gp.vars[key]
        grid.ibasis.data[v] = Chebyshev1D(ChebyshevParameters(
            zmin = gp.iMin,
            zmax = gp.iMax,
            zDim = gp.iDim,
            bDim = gp.b_iDim,
            BCB  = _get_chebyshev_bc(gp.BCL, key),
            BCT  = _get_chebyshev_bc(gp.BCR, key)))
    end
    return grid
end

# 2D Cartesian Chebyshev×Chebyshev (ZZ; aliases: Column2D)
# i-dim BCs from BCL/BCR; j-dim BCs from BCU/BCD.
function _create_cartesian_2d_chebyshev2d(gp::SpringsteelGridParameters)
    nvars   = length(values(gp.vars))
    # b_jDim i-columns per j spectral mode
    i_cols  = Array{Chebyshev1D}(undef, gp.b_jDim, nvars)
    j_cols  = Array{Chebyshev1D}(undef, nvars)
    ibasis  = ChebyshevBasisArray(i_cols)
    jbasis  = ChebyshevBasisArray(j_cols)
    kbasis  = NoBasisArray()
    spectral = zeros(Float64, gp.b_iDim * gp.b_jDim, nvars)
    physical = zeros(Float64, gp.iDim * gp.jDim, nvars, 5)

    grid = SpringsteelGrid{CartesianGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    for key in keys(gp.vars)
        v = gp.vars[key]
        for j in 1:gp.b_jDim
            grid.ibasis.data[j, v] = Chebyshev1D(ChebyshevParameters(
                zmin = gp.iMin,
                zmax = gp.iMax,
                zDim = gp.iDim,
                bDim = gp.b_iDim,
                BCB  = _get_chebyshev_bc(gp.BCL, key),
                BCT  = _get_chebyshev_bc(gp.BCR, key)))
        end
        grid.jbasis.data[v] = Chebyshev1D(ChebyshevParameters(
            zmin = gp.jMin,
            zmax = gp.jMax,
            zDim = gp.jDim,
            bDim = gp.b_jDim,
            BCB  = _get_chebyshev_bc(gp.BCD, key),
            BCT  = _get_chebyshev_bc(gp.BCU, key)))
    end
    return grid
end

# 3D Cartesian Chebyshev×Chebyshev×Chebyshev (ZZZ; aliases: Column3D)
# i-dim BCs from BCL/BCR; j-dim from BCU/BCD; k-dim from BCB/BCT.
function _create_cartesian_3d_chebyshev3d(gp::SpringsteelGridParameters)
    nvars  = length(values(gp.vars))
    i_cols = Array{Chebyshev1D}(undef, gp.b_jDim, gp.b_kDim, nvars)
    j_cols = Array{Chebyshev1D}(undef, gp.b_kDim, nvars)
    k_cols = Array{Chebyshev1D}(undef, nvars)
    ibasis = ChebyshevBasisArray(i_cols)
    jbasis = ChebyshevBasisArray(j_cols)
    kbasis = ChebyshevBasisArray(k_cols)
    spectral = zeros(Float64, gp.b_iDim * gp.b_jDim * gp.b_kDim, nvars)
    physical = zeros(Float64, gp.iDim * gp.jDim * gp.kDim, nvars, 7)

    grid = SpringsteelGrid{CartesianGeometry, typeof(ibasis), typeof(jbasis), typeof(kbasis)}(
        gp, ibasis, jbasis, kbasis, spectral, physical)

    for key in keys(gp.vars)
        v = gp.vars[key]
        for j in 1:gp.b_jDim, z in 1:gp.b_kDim
            grid.ibasis.data[j, z, v] = Chebyshev1D(ChebyshevParameters(
                zmin = gp.iMin, zmax = gp.iMax,
                zDim = gp.iDim, bDim = gp.b_iDim,
                BCB  = _get_chebyshev_bc(gp.BCL, key), BCT = _get_chebyshev_bc(gp.BCR, key)))
        end
        for z in 1:gp.b_kDim
            grid.jbasis.data[z, v] = Chebyshev1D(ChebyshevParameters(
                zmin = gp.jMin, zmax = gp.jMax,
                zDim = gp.jDim, bDim = gp.b_jDim,
                BCB  = _get_chebyshev_bc(gp.BCD, key), BCT = _get_chebyshev_bc(gp.BCU, key)))
        end
        grid.kbasis.data[v] = Chebyshev1D(ChebyshevParameters(
            zmin = gp.kMin, zmax = gp.kMax,
            zDim = gp.kDim, bDim = gp.b_kDim,
            BCB  = _get_chebyshev_bc(gp.BCB, key), BCT = _get_chebyshev_bc(gp.BCT, key)))
    end
    return grid
end

# ────────────────────────────────────────────────────────────────────────────
# Unified public factory
# ────────────────────────────────────────────────────────────────────────────

"""
    createGrid(gp::SpringsteelGridParameters) -> SpringsteelGrid

Create a [`SpringsteelGrid`](@ref) from a [`SpringsteelGridParameters`](@ref) specification.
This overload handles all geometry types and replaces the separate `create_*_Grid` functions.

# Arguments
- `gp::SpringsteelGridParameters`: Fully or partially specified grid configuration.
  Derived dimensions (`jDim`, `b_jDim`, `kDim`, `b_kDim`) are computed automatically by
  [`compute_derived_params`](@ref) if not provided.

# Returns
A `SpringsteelGrid{G, I, J, K}` where the type parameters are determined by `gp.geometry`:

| `geometry` | Returned type |
|:---------- |:------------- |
| `"R"`, `"Spline1D"` | `SpringsteelGrid{CartesianGeometry, SplineBasisArray, NoBasisArray, NoBasisArray}` |
| `"RZ"` | `SpringsteelGrid{CartesianGeometry, SplineBasisArray, NoBasisArray, ChebyshevBasisArray}` |
| `"RL"` | `SpringsteelGrid{CylindricalGeometry, SplineBasisArray, FourierBasisArray, NoBasisArray}` |
| `"RR"`, `"Spline2D"` | `SpringsteelGrid{CartesianGeometry, SplineBasisArray, SplineBasisArray, NoBasisArray}` |
| `"RLZ"` | `SpringsteelGrid{CylindricalGeometry, SplineBasisArray, FourierBasisArray, ChebyshevBasisArray}` |
| `"RRR"` | `SpringsteelGrid{CartesianGeometry, SplineBasisArray, SplineBasisArray, SplineBasisArray}` |
| `"SL"` | `SpringsteelGrid{SphericalGeometry, SplineBasisArray, FourierBasisArray, NoBasisArray}` |
| `"SLZ"` | `SpringsteelGrid{SphericalGeometry, SplineBasisArray, FourierBasisArray, ChebyshevBasisArray}` |

# Example
```julia
gp = SpringsteelGridParameters(
    geometry = "RL",
    num_cells = 10,
    iMin = 0.0,
    iMax = 100.0,
    vars = Dict("u" => 1),
    BCL = Dict("u" => CubicBSpline.R0),
    BCR = Dict("u" => CubicBSpline.R0))

grid = createGrid(gp)
# typeof(grid) == RL_Grid (a type alias for SpringsteelGrid{CylindricalGeometry, SplineBasisArray, FourierBasisArray, NoBasisArray})
```

See also: [`SpringsteelGridParameters`](@ref), [`parse_geometry`](@ref),
[`compute_derived_params`](@ref), [`SpringsteelGrid`](@ref)
"""
function createGrid(gp::SpringsteelGridParameters)
    _validate_ring_cap(gp, _normalize_geometry(gp.geometry))
    gp_final = compute_derived_params(gp)
    geom     = _normalize_geometry(gp_final.geometry)
    _validate_spline_filter(gp_final.spline_filter, gp_final)
    _validate_i_weight(gp_final.i_weight, geom, gp_final.geometry)
    _validate_wavenumber_keys(gp_final, geom)

    # ── Spline-based ─────────────────────────────────────────────────────────────
    if geom in ("R", "Spline1D")
        return _create_cartesian_1d(gp_final)
    elseif geom == "RZ"
        return _create_cartesian_2d_rz(gp_final)
    elseif geom in ("RR", "Spline2D")
        return _create_cartesian_2d_rr(gp_final)
    elseif geom == "RiRk"
        return _create_cartesian_2d_rirk(gp_final)
    elseif geom == "RRR"
        return _create_cartesian_3d_rrr(gp_final)
    elseif geom == "RL"
        return _create_cylindrical_2d_rl(gp_final)
    elseif geom == "RLZ"
        return _create_cylindrical_3d_rlz(gp_final)
    elseif geom == "SL"
        return _create_spherical_2d_sl(gp_final)
    elseif geom == "SLZ"
        return _create_spherical_3d_slz(gp_final)
    elseif geom == "RLR"
        return _create_cylindrical_3d_rlr(gp_final)
    elseif geom == "SLR"
        return _create_spherical_3d_slr(gp_final)
    # ── Fourier-based (canonical: L, LL, LLZ) ───────────────────────────────────
    elseif geom == "L"
        return _create_cartesian_1d_fourier(gp_final)
    elseif geom == "LL"
        return _create_cartesian_2d_fourier2d(gp_final)
    elseif geom == "LLZ"
        return _create_cartesian_3d_doublyperiodic(gp_final)
    # ── Chebyshev-based (canonical: Z, ZZ, ZZZ) ─────────────────────────────────
    elseif geom == "Z"
        return _create_cartesian_1d_chebyshev(gp_final)
    elseif geom == "ZZ"
        return _create_cartesian_2d_chebyshev2d(gp_final)
    elseif geom == "ZZZ"
        return _create_cartesian_3d_chebyshev3d(gp_final)
    else
        throw(DomainError(gp.geometry,
            "Unknown geometry for SpringsteelGrid: $(gp.geometry)"))
    end
end

# ────────────────────────────────────────────────────────────────────────────
# _subgrid_for_solution — narrow a grid's params to a subset of variables
# ────────────────────────────────────────────────────────────────────────────

# Narrow a per-variable Dict (keyed by variable name, with optional "default"
# fallback) to just the entries for `var_names`. Missing keys fall back to
# the "default" value if present. The "default" key itself is preserved so
# downstream lookups still work for any variables added later.
function _narrow_var_dict(d::Dict, var_names::Vector{String})
    out = empty(d)
    for name in var_names
        if haskey(d, name)
            out[name] = d[name]
        elseif haskey(d, "default")
            out[name] = d["default"]
        end
    end
    haskey(d, "default") && (out["default"] = d["default"])
    return out
end

"""
    _subgrid_for_solution(grid, var_names::Vector{String}) -> SpringsteelGrid

Construct a new `SpringsteelGrid` that shares geometry and basis parameters
with `grid` but whose `physical` / `spectral` arrays hold only the variables
named in `var_names`. Each name is renumbered to a 1-based slot in the
returned grid.

Used by `solve` to package non-mutating solution results: the returned grid
is independent of `grid` (its `physical` / `spectral` arrays are fresh
allocations), so writing solution values into it never touches the input
grid. Basis template caching means construction is sub-millisecond for
typical grid sizes.
"""
function _subgrid_for_solution(grid::SpringsteelGrid, var_names::Vector{String})
    isempty(var_names) && throw(ArgumentError("var_names must not be empty"))
    p = grid.params
    for name in var_names
        haskey(p.vars, name) || throw(ArgumentError(
            "Variable `$name` not found in grid.params.vars"))
    end
    new_vars = Dict{String, Int}(name => i for (i, name) in enumerate(var_names))

    new_p = SpringsteelGridParameters(
        geometry       = p.geometry,
        iMin           = p.iMin,
        iMax           = p.iMax,
        num_cells      = p.num_cells,
        num_cells_i    = p.num_cells_i,
        mubar          = p.mubar,
        quadrature     = p.quadrature,
        iDim           = p.iDim,
        b_iDim         = p.b_iDim,
        l_q            = _narrow_var_dict(p.l_q, var_names),
        BCL            = _narrow_var_dict(p.BCL, var_names),
        BCR            = _narrow_var_dict(p.BCR, var_names),
        jMin           = p.jMin,
        jMax           = p.jMax,
        max_wavenumber = _narrow_var_dict(p.max_wavenumber, var_names),
        num_cells_j    = p.num_cells_j,
        jDim           = p.jDim,
        b_jDim         = p.b_jDim,
        BCU            = _narrow_var_dict(p.BCU, var_names),
        BCD            = _narrow_var_dict(p.BCD, var_names),
        kMin           = p.kMin,
        kMax           = p.kMax,
        num_cells_k    = p.num_cells_k,
        kDim           = p.kDim,
        b_kDim         = p.b_kDim,
        BCB            = _narrow_var_dict(p.BCB, var_names),
        BCT            = _narrow_var_dict(p.BCT, var_names),
        vars           = new_vars,
        fourier_filter = _narrow_var_dict(p.fourier_filter, var_names),
        chebyshev_filter = _narrow_var_dict(p.chebyshev_filter, var_names),
        spline_filter  = _narrow_var_dict(p.spline_filter, var_names),
        positivity     = _narrow_var_dict(p.positivity, var_names),
        spectralIndexL = p.spectralIndexL,
        spectralIndexR = p.spectralIndexR,
        patchOffsetL   = p.patchOffsetL,
        patchOffsetR   = p.patchOffsetR,
        tile_num       = p.tile_num,
        i_regular_out  = p.i_regular_out,
        j_regular_out  = p.j_regular_out,
        k_regular_out  = p.k_regular_out,
        i_weight       = p.i_weight,
        wavenumber_cut = _narrow_var_dict(p.wavenumber_cut, var_names),
        BCL_wavenumber = _narrow_var_dict(p.BCL_wavenumber, var_names),
        axis_regularity = _narrow_var_dict(p.axis_regularity, var_names),
        max_ring_points = p.max_ring_points,
        capped_ring_layout = p.capped_ring_layout,
    )

    return createGrid(new_p)
end
