module Springsteel

# Functions to define a spectral grid
abstract type AbstractGrid end
abstract type AbstractMultiGrid end

"""
    AbstractFilter

Abstract supertype for all spectral filter types. Subtypes define how
spectral coefficients are weighted (kept, zeroed, or tapered) after the
forward transform.

Declared here rather than in `filtering.jl` because `SpringsteelGridParameters`
names it as the value type of its filter fields, and that struct is defined
before `filtering.jl` is included.

See also: [`SpectralFilter`](@ref), [`GaussianFilter`](@ref), [`applyFilter!`](@ref)
"""
abstract type AbstractFilter end

using CSV
using Dates
using DataFrames
using JLD2
using NCDatasets
using SharedArrays
using SparseArrays

#Define some convenient aliases
const real = Float64
const int = Int64
const uint = UInt64

# ── Boundary condition type system ────────────────────────────────────────────
# A single struct encodes every supported BC.  Slots 1–3 constrain u, u', u'';
# slot 4 is a Robin (αu + βu' = γ) condition; the periodic flag is separate.
# `nothing` means "natural / unconstrained" in that slot.

"""
    BoundaryConditions

Basis-agnostic boundary condition specification.  Four semantic slots:

- `u`   : prescribed function value (Dirichlet) — `nothing` if unconstrained
- `du`  : prescribed first derivative (Neumann)  — `nothing` if unconstrained
- `d2u` : prescribed second derivative            — `nothing` if unconstrained
- `robin`: `(α, β, γ)` for the Robin condition `αu + βu' = γ` — `nothing` if unused
- `periodic`: `true` for periodic boundaries

Robin is mutually exclusive with slots 1–3; periodic is mutually exclusive with
all other slots.  Use the convenience constructors [`NaturalBC`](@ref),
[`DirichletBC`](@ref), [`NeumannBC`](@ref), [`SecondDerivativeBC`](@ref),
[`RobinBC`](@ref), [`PeriodicBC`](@ref), [`CauchyBC`](@ref),
[`ExponentialBC`](@ref), [`SymmetricBC`](@ref), [`AntisymmetricBC`](@ref).

The rank (number of constrained derivative orders) is computed automatically by
[`bc_rank`](@ref).
"""
struct BoundaryConditions
    u::Union{Nothing, Float64}
    du::Union{Nothing, Float64}
    d2u::Union{Nothing, Float64}
    robin::Union{Nothing, Tuple{Float64, Float64, Float64}}
    periodic::Bool

    function BoundaryConditions(u, du, d2u, robin, periodic::Bool=false)
        if robin !== nothing && any(!isnothing, (u, du, d2u))
            throw(ArgumentError(
                "Robin BC is mutually exclusive with u/du/d2u constraint slots"))
        end
        if periodic && any(!isnothing, (u, du, d2u, robin))
            throw(ArgumentError(
                "PeriodicBC must have all other slots as nothing"))
        end
        new(u, du, d2u, robin, periodic)
    end
end

# ── Convenience constructors ─────────────────────────────────────────────────

"""No boundary constraint (free). Equivalent to the legacy `R0`."""
NaturalBC() = BoundaryConditions(nothing, nothing, nothing, nothing)

"""Dirichlet BC: prescribe `u(x₀) = v`.  Default `v = 0`."""
DirichletBC(v::Real=0.0) = BoundaryConditions(Float64(v), nothing, nothing, nothing)

"""Neumann BC: prescribe `u'(x₀) = v`.  Default `v = 0`."""
NeumannBC(v::Real=0.0) = BoundaryConditions(nothing, Float64(v), nothing, nothing)

"""Prescribe the second derivative `u''(x₀) = v`.  Default `v = 0`."""
SecondDerivativeBC(v::Real=0.0) = BoundaryConditions(nothing, nothing, Float64(v), nothing)

"""Robin BC: `αu + βu' = γ`.  Default `γ = 0`."""
RobinBC(α::Real, β::Real, γ::Real=0.0) =
    BoundaryConditions(nothing, nothing, nothing,
                       (Float64(α), Float64(β), Float64(γ)))

"""Periodic boundary condition."""
PeriodicBC() = BoundaryConditions(nothing, nothing, nothing, nothing, true)

"""
    CauchyBC(u, du)

Cauchy (compound) BC constraining both value and first derivative.
Equivalent to the legacy `R2T10` when `u = du = 0`.
"""
CauchyBC(u::Real, du::Real) =
    BoundaryConditions(Float64(u), Float64(du), nothing, nothing)

"""
    ExponentialBC(λ)

Ooyama (2002) R1T10(λ): outward exponential decay `u = +λ u'`.
Implemented as `RobinBC(1, -λ, 0)`.
"""
ExponentialBC(λ::Real) = RobinBC(1.0, -Float64(λ), 0.0)

"""Symmetric (reflecting) BC: `u'(x₀) = 0`.  Alias for `NeumannBC(0)`."""
SymmetricBC() = NeumannBC(0.0)

"""
    AntisymmetricBC()

Antisymmetric BC: `u(x₀) = 0` and `u''(x₀) = 0`.
Equivalent to the legacy `R2T20`.
"""
AntisymmetricBC() = BoundaryConditions(0.0, nothing, 0.0, nothing)

"""
    ZerosBC()

Homogeneous rank-3 BC: `u(x₀) = u'(x₀) = u''(x₀) = 0`.
Equivalent to the legacy `R3`.  Permanently eliminates the 3 border degrees
of freedom — no `ahat` mechanism is used.
"""
ZerosBC() = BoundaryConditions(0.0, 0.0, 0.0, nothing)

"""
    FixedBC()
    FixedBC(u::Real, du::Real=0.0, d2u::Real=0.0)

Rank-3 BC constraining value, first derivative, and second derivative.

- `FixedBC()` — interface BC with values determined at runtime by
  `update_interface!`.  Uses NaN sentinels to ensure the R3X (inhomogeneous)
  code path is activated, so the `ahat` mechanism is available.
- `FixedBC(u, du, d2u)` — prescribe specific boundary values.
"""
FixedBC() = BoundaryConditions(NaN, NaN, NaN, nothing)
FixedBC(u::Real, du::Real=0.0, d2u::Real=0.0) =
    BoundaryConditions(Float64(u), Float64(du), Float64(d2u), nothing)

"""
    BCSpec

Anything accepted where a boundary condition is asked for: a `BoundaryConditions`
struct, a legacy Dict-valued BC constant (`CubicBSpline.R0`, `Chebyshev.R1T1`, …), or a
per-variable `Dict` mapping variable names to either of those.

This union exists because the two BC spellings have no common supertype but `Any` — the
legacy constants are themselves `Dict`s. It is the honest way to write "a BC" in a
signature until the two are unified; see `agent_files/project_bc_type_unification.md`.
"""
const BCSpec = Union{Dict, BoundaryConditions}

# ── Utility functions ────────────────────────────────────────────────────────

"""
    bc_rank(bc::BoundaryConditions) -> Int

Number of derivative orders constrained.  Robin counts as rank 1.
Periodic returns 0 (rank is handled internally by each basis).
"""
function bc_rank(bc::BoundaryConditions)
    bc.periodic && return 0
    bc.robin !== nothing && return 1
    return count(!isnothing, (bc.u, bc.du, bc.d2u))
end

"""True if the BC is periodic."""
is_periodic(bc::BoundaryConditions) = bc.periodic

"""True if any constrained value is nonzero (inhomogeneous BC)."""
function is_inhomogeneous(bc::BoundaryConditions)
    bc.robin !== nothing && return bc.robin[3] != 0.0
    any(x -> x !== nothing && x != 0.0, (bc.u, bc.du, bc.d2u))
end

# ── End boundary condition type system ───────────────────────────────────────

# These are declared as submodules to avoid namespace clashes with each other and other packages
include("CubicBSpline.jl")
include("Fourier.jl")
include("Chebyshev.jl")
using .CubicBSpline, .Fourier, .Chebyshev

# Basis-agnostic atmospheric thermodynamics, shared by Springsteel-grid clients
# (Scythe, Daisho, …). Submodule to keep its many generic names (entropy,
# temperature, pressure, …) out of the top-level `using Springsteel` namespace;
# consumers import explicitly, e.g. `using Springsteel.Thermodynamics: entropy`.
include("thermodynamics.jl")
export Thermodynamics

include("basis_cache.jl")
export clear_basis_caches!, basis_cache_sizes

# Define unified generic transform functions at the Springsteel module level.
# Each submodule defines its own version (e.g., CubicBSpline.Btransform!,
# Chebyshev.Btransform!) but those are separate function objects. These
# wrappers create a single dispatch point so downstream code can call
# Btransform!(col) regardless of basis type.
Btransform(obj::CubicBSpline.Spline1D, u::Vector{Float64})  = CubicBSpline.Btransform(obj, u)
Btransform(obj::Chebyshev.Chebyshev1D, u::Vector{Float64})  = Chebyshev.Btransform(obj, u)
Btransform!(obj::CubicBSpline.Spline1D)  = CubicBSpline.Btransform!(obj)
Btransform!(obj::Chebyshev.Chebyshev1D)  = Chebyshev.Btransform!(obj)

Atransform(obj::CubicBSpline.Spline1D, b::AbstractVector)  = CubicBSpline.Atransform(obj, b)
Atransform(obj::Chebyshev.Chebyshev1D, b::AbstractVector)  = Chebyshev.Atransform(obj, b)
Atransform!(obj::CubicBSpline.Spline1D)  = CubicBSpline.Atransform!(obj)
Atransform!(obj::Chebyshev.Chebyshev1D)  = Chebyshev.Atransform!(obj)

Itransform(obj::CubicBSpline.Spline1D, u::AbstractVector)  = CubicBSpline.Itransform(obj, u)
Itransform(obj::Chebyshev.Chebyshev1D, u::AbstractVector)  = Chebyshev.Itransform(obj, u)
Itransform!(obj::CubicBSpline.Spline1D)  = CubicBSpline.Itransform!(obj)
Itransform!(obj::Chebyshev.Chebyshev1D)  = Chebyshev.Itransform!(obj)

Ixtransform(obj::CubicBSpline.Spline1D)  = CubicBSpline.Ixtransform(obj)
Ixtransform(obj::Chebyshev.Chebyshev1D)  = Chebyshev.Ixtransform(obj)
# In-place forms: write the derivative into a caller-provided buffer instead of
# allocating a fresh vector per call — the per-column equation-set hot paths use
# these with per-thread scratch so a timestep makes zero transform allocations.
Ixtransform(obj::CubicBSpline.Spline1D, ux::AbstractVector)  = CubicBSpline.Ixtransform(obj, ux)
Ixtransform(obj::Chebyshev.Chebyshev1D, ux::AbstractVector)  = Chebyshev.Ixtransform(obj, ux)

Ixxtransform(obj::CubicBSpline.Spline1D)  = CubicBSpline.Ixxtransform(obj)
Ixxtransform(obj::Chebyshev.Chebyshev1D)  = Chebyshev.Ixxtransform(obj)
Ixxtransform(obj::CubicBSpline.Spline1D, uxx::AbstractVector)  = CubicBSpline.Ixxtransform(obj, uxx)
Ixxtransform(obj::Chebyshev.Chebyshev1D, uxx::AbstractVector)  = Chebyshev.Ixxtransform(obj, uxx)

IInttransform(obj::CubicBSpline.Spline1D, u::Vector{Float64}, C0::Float64=0.0) = CubicBSpline.IInttransform(obj, u, C0)
# Cached 2-arg form (integrate the function held in obj.uMish), mirroring the
# Chebyshev signature so basis-agnostic callers use one `IInttransform(col, C0)`.
IInttransform(obj::CubicBSpline.Spline1D, C0::Float64=0.0) = CubicBSpline.IInttransform(obj, C0)
IInttransform(obj::Chebyshev.Chebyshev1D, C0::Float64=0.0) = Chebyshev.IInttransform(obj, C0)

export AbstractGrid
export SpringsteelGrid, SpringsteelGridParameters, GridParameters
export CubicBSpline, SplineParameters, Spline1D
export SBtransform, SBtransform!, SAtransform!, SItransform!
export SAtransform, SBxtransform, SItransform, SIxtransform, SIxxtransform
export SAtransform_bounded!, SAtransform_bounded, set_lower_bound!, set_lower_bound_from_profile!
export clear_lower_bound!, bound_shortfall, basis_integrals
export setMishValues

export FourierParameters, Fourier1D, Fourier
export FBtransform, FBtransform!, FAtransform!, FItransform!
export FBxtransform, FIxtransform, FIxxtransform, FIInttransform

export Chebyshev, ChebyshevParameters, Chebyshev1D
export CBtransform, CBtransform!, CAtransform!, CItransform!
export CBxtransform, CIxtransform, CIxxtransform, CIInttransform

# Generic (basis-agnostic) transform wrappers — dispatch on 1D basis object type
export Btransform, Btransform!, Atransform, Atransform!
export Itransform, Itransform!, Ixtransform, Ixxtransform, IInttransform

export SplineParameters, Spline1D
export createGrid, getGridpoints, calcTileSizes
export read_physical_grid, write_grid, check_grid_dims
export save_grid, load_grid, grid_border_status, write_netcdf, read_netcdf
export calcPatchMap, calcHaloMap, allocateSplineBuffer, num_columns
export calcPatchMap_multidim, calcHaloMap_multidim
export sumSpectralTile!, setSpectralTile!, getBorderSpectral, sumSharedSpectral
export spectralTransform!, splineTransform!, tileTransform!, gridTransform!
export regularGridTransform, getRegularGridpoints
export applyFilter!

# Filter type exports
export AbstractFilter, SpectralFilter, GaussianFilter, LanczosFilter

# Multi-patch exports
export PatchInterface, MultiPatchGrid
export PatchInterfaceMetadata, InterfacePayload
export update_interface!, multiGridTransform!
export compute_interface_payload, compute_interface_payload!
export compute_free_border_payload, compute_free_border_payload!
export apply_interface_payload!
export PatchChain, PatchEmbedded
export AbstractMultiGrid, SpringsteelMultiGrid, createMultiGrid
export lerp_payload!, evaluate_grid_ipoints, evaluate_grid_ipoints!, evaluate_grid_points

# Boundary condition type system
export BoundaryConditions, BCSpec, bc_rank, is_periodic, is_inhomogeneous
export NaturalBC, DirichletBC, NeumannBC, SecondDerivativeBC
export RobinBC, PeriodicBC, CauchyBC, ExponentialBC
export SymmetricBC, AntisymmetricBC, ZerosBC, FixedBC

# Unified type system exports
export AbstractGeometry, CartesianGeometry, CylindricalGeometry, SphericalGeometry
export AbstractBasisType, SplineBasisType, FourierBasisType, ChebyshevBasisType, NoBasisType
export SplineBasisArray, FourierBasisArray, ChebyshevBasisArray, NoBasisArray
export SL_Grid, SLZ_Grid
export RLR_Grid, SLR_Grid
export R_Grid, RL_Grid, RZ_Grid, RR_Grid, RLZ_Grid, RRR_Grid, Spline1D_Grid, Spline2D_Grid
export RiRk_Grid, RiRj_Grid
# Geometry-name aliases for spline grids
export Polar_Grid, Cylindrical_Grid, Spline3D_Grid, Samurai_Grid, SphericalShell_Grid, Sphere_Grid
# Fourier-based grids: canonical L / LL / LLZ, descriptive Ring1D / Ring2D / DoublyPeriodic
export L_Grid, LL_Grid, LLZ_Grid
export Ring1D_Grid, Ring2D_Grid, DoublyPeriodic_Grid
# Chebyshev-based grids: canonical Z / ZZ / ZZZ, descriptive Column1D / Column2D / Column3D
export Z_Grid, ZZ_Grid, ZZZ_Grid
export Column1D_Grid, Column2D_Grid, Column3D_Grid

# Factory exports
export parse_geometry, compute_derived_params
export num_deriv_slots

# Basis interface exports
export gridpoints, spectral_dim, physical_dim

# Solver framework exports
export OperatorTerm, AbstractSolverBackend, AbstractLinearBackend
export LocalLinearBackend, OptimizationBackend
export SpringsteelProblem, SpringsteelSolution
export operator_matrix, assemble_operator, assemble_from_equation
export solve, solver_gridpoints

# Interpolation framework exports
export grid_from_regular_data, grid_from_netcdf
export interpolate_to_grid, interpolate_to_grid!
export evaluate_unstructured
export set_boundary_values!, set_wall_derivatives!
export cartesian_to_cylindrical, cylindrical_to_cartesian
export cartesian_to_cylindrical_3d, cylindrical_to_cartesian_3d
export cartesian_to_spherical, spherical_to_cartesian
export cylindrical_to_spherical, spherical_to_cylindrical
export latlon_to_spherical, spherical_to_latlon

"""
    SpringsteelGridParameters

Configuration structure for spectral grid construction using mixed basis functions.
Uses dimension-agnostic field names (`iMin`/`iMax`, `jMin`/`jMax`, `kMin`/`kMax`)
that map to the i, j, k dimensions of the grid regardless of physical interpretation.

Construct with `@kwdef` keyword syntax.  Many fields are auto-calculated from
primary parameters (marked *auto* below).

# Fields

## Geometry
- `geometry::String = "1D"`: Grid geometry type. Options: `"R"`, `"RZ"`, `"RL"`,
  `"RR"`, `"RLZ"`, `"RRR"`, `"SL"`, `"SLZ"`, `"Z"`, `"ZZ"`, `"ZZZ"`, `"L"`,
  `"LL"`, `"LLZ"`

# Sizing a cubic B-spline axis

A cubic B-spline direction is defined by its **cell count**, not its gridpoint count.
For a spline axis with `n` cells and `mubar` quadrature points per cell:

    physical gridpoints  Dim  = n * mubar
    spectral coefficients bDim = n + 3        (independent of mubar and of the BC type)

Consequently a spline `iDim`/`jDim`/`kDim` **must** be an exact multiple of `mubar`;
a value that is not throws an `ArgumentError` naming the nearest valid cell counts.

Each spline axis accepts its cell count directly — `num_cells_i` (equivalently
`num_cells`), `num_cells_j`, `num_cells_k` — which is the recommended form.  Passing the
gridpoint count (`iDim`/`jDim`/`kDim`) instead still works and back-derives the cell count.
Passing both is fine when they agree and an `ArgumentError` when they do not.

If a Cartesian spline j- or k-axis is left unspecified (`num_cells_j == 0` **and**
`jDim == 0`), its cell count defaults to **uniform nodal spacing**: the number of cells
that makes the j cell width match the i cell width, rounded up —

    num_cells_j = ceil((jMax - jMin) / DX_i),   DX_i = (iMax - iMin) / num_cells

Because this is a ratio it is invariant under i-direction tiling.  When the division is
not exact the rounding leaves `DX_j != DX_i`, and a warning is emitted; set `num_cells_j`
explicitly to control the resolution and silence it.

## i-Dimension (CubicBSpline, Chebyshev, or Fourier depending on geometry)
- `iMin::Float64 = 0.0`: Minimum i-coordinate
- `iMax::Float64 = 0.0`: Maximum i-coordinate
- `num_cells::Int64 = 0`: Number of cubic B-spline cells in i (spline geometries)
- `num_cells_i::Int64 = 0`: Alias for `num_cells` (`0` = unset). Supplying both with
  different values is an error.
- `mubar::Int64 = 3`: Quadrature points per cell (1–5 for Gauss; any ≥1 for regular)
- `quadrature::Symbol = :gauss`: Quadrature type (`:gauss` or `:regular`)
- `iDim::Int64`: Physical gridpoints (*auto*: `num_cells * mubar`). May be supplied
  instead of a cell count, in which case `num_cells = iDim ÷ mubar`.
- `b_iDim::Int64`: Spectral coefficients (*auto*: `num_cells + 3`)
- `l_q::Dict = Dict("default" => 2.0)`: Spline filter length (per variable)
- `BCL::Dict = CubicBSpline.R0`: Left boundary condition (per variable)
- `BCR::Dict = CubicBSpline.R0`: Right boundary condition (per variable)

## j-Dimension (Fourier or CubicBSpline depending on geometry)
- `jMin::Float64 = 0.0`: Minimum j-coordinate
- `jMax::Float64 = 2π`: Maximum j-coordinate
- `max_wavenumber::Dict = Dict("default" => -1)`: Max Fourier wavenumber (-1 = ring-specific)
- `num_cells_j::Int64 = 0`: Number of cubic B-spline cells in j, for Cartesian spline-j
  geometries (`RR`, `RRR`). `0` = *auto* (uniform nodal spacing, see above).  Remains `0`
  for Fourier-j geometries, where `jDim` is a derived ring-point total.
- `jDim::Int64 = 0`: Physical gridpoints. Derived for Fourier j; for spline j it is
  `num_cells_j * mubar` and may be supplied instead of `num_cells_j`.
- `b_jDim::Int64 = 0`: Spectral modes/coefficients
- `BCU::Dict = Fourier.PERIODIC`: j-left/upper boundary condition (per variable)
- `BCD::Dict = Fourier.PERIODIC`: j-right/lower boundary condition (per variable)

## k-Dimension (Chebyshev or CubicBSpline depending on geometry)
- `kMin::Float64 = 0.0`: Minimum k-coordinate
- `kMax::Float64 = 0.0`: Maximum k-coordinate
- `num_cells_k::Int64 = 0`: Number of cubic B-spline cells in k, for spline-k geometries
  (`RRR`, `RiRk`, `RLR`, `SLR`). `0` = *auto* (uniform nodal spacing, see above).  Remains
  `0` for Chebyshev-k geometries (`RZ`, `RLZ`, `SLZ`).
- `kDim::Int64 = 0`: Physical gridpoints. For spline k it is `num_cells_k * mubar` and may
  be supplied instead of `num_cells_k`.
- `b_kDim::Int64`: Spectral coefficients (*auto*: anti-aliased from `kDim` for Chebyshev k,
  `num_cells_k + 3` for spline k)
- `BCB::Dict = Chebyshev.R0`: k-bottom boundary condition (per variable)
- `BCT::Dict = Chebyshev.R0`: k-top boundary condition (per variable)

## Variables
- `vars::Dict = Dict("u" => 1)`: Variable name → index mapping

## Spectral Filters
- `fourier_filter::Dict = Dict()`: Fourier filter config (per variable, `"default"` fallback)
- `chebyshev_filter::Dict = Dict()`: Chebyshev filter config (per variable, `"default"` fallback)
- `spline_filter::Dict = Dict()`: Per-direction spline filter config of shape
  `Dict{String, Dict{Symbol, AbstractFilter}}` (variable → direction → filter,
  with `"default"` / `:default` fallbacks).  Applied as a physical-space
  convolution on the mish before SB; supports `GaussianFilter` and
  `LanczosFilter`.

## Axis treatment of the Fourier-azimuth cylinders (RL, RLZ, RLR only; opt-in)
Ring `i` (global index `i' = i + patchOffsetL`) carries the azimuthal wavenumbers
`k ≤ min(max_wavenumber, i')`, and wavenumber `k` has its own radial spline fit (cosine and
sine part). All three keys default to empty, which is bitwise the transform without them; every
other geometry refuses a non-default value.
- `wavenumber_cut::Dict{String,Symbol} = Dict()`: per variable (`"default"` fallback).
  `:none` (the default): wavenumber `k`'s radial spline spans the whole radius; the rings that
  cannot carry `k` enter its fit as zeros and the inverse discards its values there.
  `:ring_zeros`: wavenumber `k`'s spline is constrained to be exactly zero (to rounding) at the
  ring radii that cannot carry `k`. A product of two such fields then has a zero radial
  derivative there, so the ring-summed radial flux divergence `Σ W (1/r) ∂_r(r a b)` over the
  rings that carry each wavenumber is the full Gauss sum and telescopes to the wall values (to
  rounding when the quadrature integrates it exactly, `mubar ≥ 4`; at `mubar = 3` the Gauss-3
  defect remains), and the regular-grid / unstructured evaluation agrees with the grid at every
  ring. The global fit accuracy is today's; within the first few cells of each `k ≥ 3` the
  spline lags the data (it must vanish at the inner rings). See
  `CubicBSpline.SplineParameters.zero_mish_left`.
- `BCL_wavenumber::Dict{String,Dict{Int,Any}} = Dict()`: per variable (`"default"` fallback),
  a table `m => BC` of left (axis) boundary conditions by wavenumber: entry `m` applies to
  wavenumbers `m, m+1, …` up to the next key, wavenumbers below the smallest key keep the
  variable's `BCL`. Values are homogeneous, non-periodic BCs in either spelling
  (`DirichletBC()`, `CubicBSpline.R1T0`, …). An entry for `m = 0` replaces the wavenumber-0
  spline's BCL.
- `axis_regularity::Dict{String,Symbol} = Dict()`: convenience for `BCL_wavenumber` at an axis
  `r = 0`, per variable: `:scalar` (`m = 0`: zero slope, R1T1; `m = 1`: zero value, R1T0;
  `|m| ≥ 2`: zero value and slope, R2T10) or `:vector` for a polar vector component `u_r` or
  `u_λ` (`m = 0`: zero value; `|m| = 1`: zero slope, free value; `|m| ≥ 2`: zero value). The
  exact vector condition at `|m| = 1` also couples `u_r` and `u_λ` (a flow across the axis has
  `u_r = U cos(λ - λ0)`, `u_λ = -U sin(λ - λ0)`: their axis values are one vector), which a
  per-variable BC cannot impose. A variable may set `axis_regularity` or `BCL_wavenumber`, not
  both; neither combines with an inhomogeneous `BCL` (R3X, R1T1X). With `:ring_zeros` as well,
  a scalar's `|m| ≥ 2` zero value and slope add two axis constraints to the ring zeros in the
  first cell, which costs near-axis accuracy (measured: O(Δ²), 28× at `m = 2`).

## Capped azimuthal rings (RL, RLZ, RLR only; opt-in)
By default ring `i` (global index `i' = i + patchOffsetL`) has `N = 4 + 4i'` equally spaced
azimuthal points starting at `λ = π (i' - 1)/N` and carries the wavenumbers `k ≤ N/4 - 1 = i'`
(products of three carried fields are alias-free on the ring). A cap separates the ring point
count from the ring index far from the axis:
- `max_ring_points::Int64 = 0`: `0` (the default) is the rule above, bitwise. A positive value
  `N_cap` (a multiple of 4, at least 8) gives ring `i'` `N = min(4 + 4i', N_cap)` points and
  wavenumbers `k ≤ N/4 - 1`, so every ring inside the cap radius (`4 + 4i' ≤ N_cap`) is today's
  ring and every ring beyond it carries `N_cap/4 - 1` wavenumbers. `max_wavenumber` truncates
  further (`k ≤ min(N/4 - 1, max_wavenumber)` on every ring). The spectral array keeps its
  shape: the wavenumbers no ring carries hold zeros.
- `capped_ring_layout::Symbol = :cell_stagger`: where the first point of a capped ring sits
  (ignored without a cap). Ring `i'_c = N_cap/4 - 1` is the first with `N_cap` points (an
  ordinary ring). `:cell_stagger`: the rings of one radial spline cell (global cell
  `(i' - 1) ÷ mubar`) share azimuths, consecutive cells are shifted by half a sector
  `π/N_cap`, and the cell holding `i'_c` shares its azimuths. `:aligned`: every ring with
  `N_cap` points shares the azimuths of ring `i'_c`. `:ring_stagger`: the present per-ring
  half-sector advance continued at fixed `N`, `λ_1 = π (i' - 1)/N_cap`.
The layouts are defined on the global ring index, so a radius split into patches or tiles
(`patchOffsetL ≠ 0`) has the same points as the single patch; nested patches at different
resolutions each apply the cap to their own global ring index.

## Tiling (distributed computing)
- `spectralIndexL::Int64 = 1`: Left spectral index for tile
- `spectralIndexR::Int64`: Right spectral index (*auto*)
- `patchOffsetL::Int64`: Left patch offset in gridpoints (*auto*). On the spherical grids (SL,
  SLZ, SLR) it is not a position: `iDim + patchOffsetL` is the number of latitudes the ring sizes
  and wavenumbers are scaled by, so the tiles of a patch all have the patch's value of the sum
- `patchOffsetR::Int64`: Right patch offset (*auto*)
- `tile_num::Int64 = 0`: Tile number identifier

## Regular Output Grid
- `i_regular_out::Int64`: i-points for regular output (`0` = *auto*: `num_cells + 1`
  for spline i, `iDim + 1` for Fourier/Chebyshev i)
- `j_regular_out::Int64`: j-points for regular output (`0` = *auto*: j-cells + 1 for
  Cartesian spline j, the outermost-ring rule `iDim*2 + 1` for cylindrical/spherical
  Fourier j, `jDim + 1` otherwise)
- `k_regular_out::Int64`: k-points for regular output (`0` = *auto*: k-cells + 1 for
  spline k, `kDim + 1` for Chebyshev k)

The *auto* values are resolved by [`compute_derived_params`](@ref) (run inside
[`createGrid`](@ref)); explicitly set (nonzero) values are preserved.

# Boundary Condition Options

Boundary conditions can be specified using the basis-agnostic [`BoundaryConditions`](@ref)
type or the legacy module-qualified Dict constants.  Both forms are accepted in the
per-variable Dict values.

**Generic constructors** (recommended):
- `NaturalBC()` — no constraint (free)
- `DirichletBC(v=0)` — fix value
- `NeumannBC(v=0)` — fix first derivative
- `SecondDerivativeBC(v=0)` — fix second derivative
- `RobinBC(α, β, γ=0)` — linear combination `αu + βu' = γ` (CubicBSpline only)
- `ExponentialBC(λ)` — outward decay `u = +λu'` (CubicBSpline only)
- `PeriodicBC()` — periodic
- `CauchyBC(u, du)` — compound: fix value and first derivative (CubicBSpline only)
- `SymmetricBC()` — alias for `NeumannBC(0)`
- `AntisymmetricBC()` — fix value and second derivative to zero (CubicBSpline only)

**Legacy Dict constants** (still supported):
- **CubicBSpline**: `R0`, `R1T0`, `R1T1`, `R1T2`, `R2T10`, `R2T20`, `R3`, `R3X`, `PERIODIC`
- **Fourier**: `PERIODIC`
- **Chebyshev**: `R0`, `R1T0`, `R1T1`

# Example: 1D Spline Grid (generic BCs)
```julia
gp = SpringsteelGridParameters(
    geometry = "R",
    iMin = 0.0, iMax = 10.0,
    num_cells = 20,
    BCL = Dict("u" => DirichletBC()),
    BCR = Dict("u" => DirichletBC()),
    vars = Dict("u" => 1))
grid = createGrid(gp)
```

# Example: 1D Spline Grid (legacy BCs)
```julia
gp = SpringsteelGridParameters(
    geometry = "R",
    iMin = 0.0, iMax = 10.0,
    num_cells = 20,
    BCL = Dict("u" => CubicBSpline.R1T0),
    BCR = Dict("u" => CubicBSpline.R1T0),
    vars = Dict("u" => 1))
grid = createGrid(gp)
```

# Example: 2D Spline × Chebyshev (RZ)
```julia
gp = SpringsteelGridParameters(
    geometry = "RZ",
    iMin = 0.0, iMax = 1.0, num_cells = 15,
    kMin = 0.0, kMax = 1.0, kDim = 20,
    BCL = Dict("u" => CubicBSpline.R1T0),
    BCR = Dict("u" => CubicBSpline.R1T0),
    BCB = Dict("u" => Chebyshev.R1T0),
    BCT = Dict("u" => Chebyshev.R1T0),
    vars = Dict("u" => 1))
```

# Example: 2D Spline × Fourier (RL, cylindrical)
```julia
gp = SpringsteelGridParameters(
    geometry = "RL",
    iMin = 1.0, iMax = 5.0, num_cells = 30,
    max_wavenumber = Dict("v" => 100),
    BCL = Dict("v" => CubicBSpline.R0),
    BCR = Dict("v" => CubicBSpline.R0),
    vars = Dict("v" => 1))
```

# Example: 3D Spline × Spline × Spline (RRR, explicit cell counts)
```julia
gp = SpringsteelGridParameters(
    geometry = "RRR",
    iMin = 0.0, iMax = 10.0, num_cells_i = 10,   # DX_i = 1.0, iDim = 30
    jMin = 0.0, jMax = 20.0, num_cells_j = 20,   # DX_j = 1.0, jDim = 60
    kMin = 0.0, kMax =  2.5, num_cells_k = 5,    # DX_k = 0.5, kDim = 15
    vars = Dict("u" => 1))
```

See also: [`createGrid`](@ref), [`R_Grid`](@ref)
"""
Base.@kwdef struct SpringsteelGridParameters
    geometry::String = "1D"
    iMin::real = 0.0
    iMax::real = 0.0
    num_cells::int = 0
    num_cells_i::int = 0
    mubar::int = 3
    quadrature::Symbol = :gauss
    iDim::int = num_cells * mubar
    b_iDim::int = num_cells + 3
    l_q::Dict{String,Float64} = Dict("default" => 2.0)
    # The six BC fields stay a bare `Dict`: they accept both the legacy Dict-valued
    # BC constants (CubicBSpline.R0 is a Dict{String,Int64}, R1T0 a Dict{String,Float64})
    # and the newer `BoundaryConditions` struct, whose only common supertype is `Any`.
    # See agent_files/project_bc_type_unification.md.
    BCL::Dict = Dict("default" => CubicBSpline.R0)
    BCR::Dict = Dict("default" => CubicBSpline.R0)
    jMin::real = 0.0
    jMax::real = 2 * π
    max_wavenumber::Dict{String,Int64} = Dict("default" => -1) # Default is -1 to indicate ring specific
    num_cells_j::int = 0
    jDim::int = 0
    b_jDim::int = 0
    BCU::Dict = Dict("default" => Fourier.PERIODIC)
    BCD::Dict = Dict("default" => Fourier.PERIODIC)
    kMin::real = 0.0
    kMax::real = 0.0
    num_cells_k::int = 0
    kDim::int = 0
    b_kDim::int = min(kDim, floor(((2 * kDim) - 1) / 3) + 1)
    BCB::Dict = Dict("default" => Chebyshev.R0)
    BCT::Dict = Dict("default" => Chebyshev.R0)
    vars::Dict{String,Int64} = Dict("u" => 1)
    # Spectral filters (per-variable, keyed by variable name or "default")
    fourier_filter::Dict{String,AbstractFilter} = Dict{String,AbstractFilter}()
    chebyshev_filter::Dict{String,AbstractFilter} = Dict{String,AbstractFilter}()
    # Spline-direction filter: per-variable, per-direction (`:i`, `:j`, `:k`,
    # `:default`).
    spline_filter::Dict{String,Dict{Symbol,AbstractFilter}} = Dict{String,Dict{Symbol,AbstractFilter}}()
    # Positivity: per-variable, per-direction (`:i`, `:j`, `:k`, `:default`) lower bound on
    # the reconstructed field, imposed as a box constraint on the spline coefficients (see
    # `CubicBSpline.SAtransform_bounded!`). A `Float64` is a uniform physical bound —
    # `0.0` for a positive-definite total such as `rho_r`. Empty (the default) leaves every
    # spline unconstrained and every existing configuration bit-identical.
    #
    # Only the spline directions honour it, and only where the boundary condition is R0
    # (NaturalBC) or R1T1 (NeumannBC); anything else throws at grid construction. For a
    # variable carried as a perturbation from a reference profile the bound is `-ā`, which
    # is not known until the reference exists — install those at runtime with
    # `CubicBSpline.set_lower_bound_from_profile!` instead of here.
    positivity::Dict{String,Dict{Symbol,Float64}} = Dict{String,Dict{Symbol,Float64}}()
    # Patch indices
    spectralIndexL::int = 1
    spectralIndexR::int = spectralIndexL + b_iDim - 1
    patchOffsetL::int = (spectralIndexL - 1) * mubar
    patchOffsetR::int = patchOffsetL + iDim
    tile_num::int = 0
    # Regular output sizing. 0 = auto: resolved geometry-aware by
    # compute_derived_params — spline axes resample onto cell-boundary nodes
    # (cells + 1); the cylindrical/spherical Fourier azimuth keeps the
    # outermost-ring rule (iDim*2 + 1); Chebyshev/Fourier axes use their
    # gridpoint count + 1. Nonzero user values pass through untouched.
    i_regular_out::int = 0
    j_regular_out::int = 0
    k_regular_out::int = 0
    # Metric weight of the i-direction spline fit (`CubicBSpline.SplineParameters.weight`):
    # `:none` (default) or `:radial`, which reads the i coordinate as a radius and fits in the
    # cylindrical metric so the transform preserves ∫ f r dr [dλ] (an axisymmetric r-z cylinder
    # on an R, RZ or RiRk grid; the RL, RLZ and RLR cylinders, every wavenumber's radial fit
    # alike). Every other geometry refuses a non-default value at createGrid
    # (`_I_WEIGHT_GEOMETRIES` in factory.jl).
    i_weight::Symbol = :none
    # Axis treatment of the Fourier-azimuth cylinders RL, RLZ, RLR (see the docstring section
    # "Axis treatment"). All empty by default = bitwise the transform without them; every
    # other geometry refuses a non-default value at createGrid (`_validate_wavenumber_keys`).
    wavenumber_cut::Dict{String,Symbol} = Dict{String,Symbol}()
    BCL_wavenumber::Dict{String,Dict{Int,Any}} = Dict{String,Dict{Int,Any}}()
    axis_regularity::Dict{String,Symbol} = Dict{String,Symbol}()
    # Capped azimuthal rings of the Fourier-azimuth cylinders RL, RLZ, RLR (see the docstring
    # section "Capped azimuthal rings"). 0 = no cap = the present ring rule, bitwise; every
    # other geometry refuses a nonzero cap at createGrid (`_validate_ring_cap`).
    max_ring_points::int = 0
    capped_ring_layout::Symbol = :cell_stagger
end

# Deprecated alias for SpringsteelGridParameters. Kept for one release
# cycle so downstream packages can migrate without a hard break — use
# SpringsteelGridParameters in new code.
Base.@deprecate_binding GridParameters SpringsteelGridParameters true

# ── Unified type system ────────────────────────────────────────────────────────────
# Must be included after SpringsteelGridParameters (used as field type in SpringsteelGrid)
include("types.jl")
include("basis_interface.jl")

# ── Grid factory ──────────────────────────────────────────────────────────────────
# Must be included after types.jl (uses geometry/basis sentinel types)
include("factory.jl")

# ── Per-wavenumber ahat registry (shared by transforms and multipatch) ───────
# Must be included after types.jl (uses SpringsteelGrid), before transforms
include("multipatch_registry.jl")

# ── Cartesian and Cylindrical/Spherical transforms ───────────────────────────
# Must be included after factory.jl (uses _RLGrid and related aliases)
include("transforms_cartesian.jl")


# Must be included after factory.jl (uses _RLGrid alias → SpringsteelGrid{...})
include("transforms_cylindrical.jl")

# Must be included after transforms_cylindrical.jl (shares spectral layout conventions)
include("transforms_spherical.jl")

# ── Per-grid scratch buffer registry for transform inner loops ───────────────
# Must be included after the transforms_*.jl files (uses _RLGrid, _SLZGrid, etc.)
include("transform_scratch.jl")

# ── 1D Tiling ───────────────────────────────────────────────────────────────────────
# Must be included after transforms_*.jl (uses num_columns from Cylindrical/Spherical files)
include("tiling.jl")

# ── Solver framework ──────────────────────────────────────────────────────────────────
# Must be included after basis modules and factory.jl
include("solver.jl")

# ── Operator algebra (S1 of the solver refactor) ────────────────────────────────────
# High-level AST for building operators via ∂ᵢ/∂_r/... overloads. Lowers to the
# Vector{OperatorTerm} format consumed by assemble_operator. Additive front-end —
# the low-level solver.jl path is unchanged.
# Must be included after solver.jl (uses OperatorTerm) and types.jl (uses
# SpringsteelGrid and the *Geometry sentinel types).
include("operator_algebra.jl")

export DerivMono, ScaledMono, OperatorExpr
export ∂ᵢ, ∂ⱼ, ∂ₖ, d_i, d_j, d_k
export ∂_x, ∂_y, ∂_z, ∂_r, ∂_θ, ∂_λ
export d_x, d_y, d_z, d_r, d_theta, d_lambda

# ── Stateful linear problem (S2 of the solver refactor) ────────────────────────────
# Adds SpringsteelField, Field alias, Pair-based SpringsteelProblem constructor,
# and solve! that reuses a cached workspace (factorisation, M_eval, BC rows) to
# eliminate the per-call rebuild cost of the legacy solve path.
include("solver_problem.jl")
export SpringsteelField, Field, TypedOperator, solve!
export SparseLinearBackend, KrylovLinearBackend, SVDLinearBackend

# ── Interpolation framework ──────────────────────────────────────────────────────────
# Must be included after transforms_*.jl (uses _cheb_eval_pts!) and factory.jl
include("interpolation.jl")

# ── Grid relocation ────────────────────────────────────────────────────────────────
# Must be included after interpolation.jl (uses evaluate_unstructured)
include("relocation.jl")
export relocate_grid, relocate_grid!, grid_center

# ── Filtering framework ─────────────────────────────────────────────────────────────
# Must be included after transforms_*.jl (uses grid type aliases)
include("filtering.jl")

# ── Multi-patch grid connections ───────────────────────────────────────────────────
# Must be included after transforms_*.jl and types.jl (uses grid types and gridTransform!)
include("multipatch.jl")

# ── Multigrid relocation (must be after both relocation.jl and multipatch.jl) ────
include("relocation_multigrid.jl")


# I/O routines
include("io.jl")

# Hydrostatic reference (base) state: physical-density types + builders, shared by
# Springsteel-grid clients (Scythe dynamics, Daisho data assimilation).
include("reference_state.jl")
export AbstractReferenceState, DryReferenceState, MoistReferenceState,
    CondensateReferenceState, PressureReferenceState

# Module end
end
