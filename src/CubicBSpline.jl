module CubicBSpline

#= This module holds the functions for manipulating cubic B-splines.
The math and terminology closely follow Ooyama, K. V., 2002: The cubic-spline transform method: Basic definitions and tests in a 1d single domain. Mon. Wea. Rev., 130, 2392–2415. =#

using LinearAlgebra
using SparseArrays
using SuiteSparse

# Banded LLᵀ Cholesky factor for the (P+Q) variational system.
# Provides AbstractSplineFactor, BandedCholesky3, DenseSplineFactor and
# allocation-free ldiv! used by SAtransform!.
include("banded_cholesky.jl")

export SplineParameters, Spline1D
#export R0, R1T0, R1T1, R1T2, R2T10, R2T20, R3, PERIODIC
export SBtransform, SBtransform!, SAtransform!, SItransform!
export SAtransform, SBxtransform, SItransform, SIxtransform, SIxxtransform
export SIIntcoefficients, SIInttransform, SIIntcoefficients!, SIInttransform!, SBxtransform!
export setMishValues
export set_ahat_r3x!, set_ahat_neumann!
export SAtransform_bounded!, SAtransform_bounded, set_lower_bound!, set_lower_bound_from_profile!
export clear_lower_bound!, bound_shortfall, basis_integrals
# Generic (no-prefix) wrappers for abstract 1D basis dispatch
export Btransform, Btransform!, Bxtransform
export Atransform, Atransform!
export Itransform, Itransform!, Ixtransform, Ixxtransform, IInttransform

#Define some convenient aliases
const real = Float64
const int = Int64
const uint = UInt64
const ONESIXTH = 1.0/6.0
const FOURSIXTH = 4.0/6.0
const sqrt35 = sqrt(3.0/5.0)

# Homogeneous boundary conditions following Ooyama (2002).
# The *rank* r is the number of independent constraints imposed at the boundary,
# which removes r border coefficients from the spectral solve via the
# base-folding operator Γ.  The *type* t identifies which derivative is
# constrained (T0 = value, T1 = first derivative, T2 = second derivative).

"""
Rank-0 boundary condition (Ooyama 2002, Eq. 3.2a): **no constraint** at the
boundary. All border spline coefficients remain free variational parameters. Use
when no physical condition needs to be enforced at the domain edge (e.g. open
or internal boundaries in nested-domain applications).
"""
const R0 = Dict("R0" => 0)

"""
Rank-1, type-0 boundary condition (Ooyama 2002, Eq. 3.2b): **zero field value**
at the boundary, ``u(x_0) = 0`` (homogeneous Dirichlet). Removes one border
coefficient via the base-folding operator. Base-folding coefficients
(Ooyama 2002, Table 1): ``\\alpha_1 = -4``, ``\\beta_1 = -1``.
"""
const R1T0 = Dict("α1" => -4.0, "β1" => -1.0)

"""
Rank-1, type-1 boundary condition (Ooyama 2002, Eq. 3.2c): **zero first
derivative** at the boundary, ``u'(x_0) = 0`` (homogeneous Neumann). Removes
one border coefficient. Sufficient to enforce symmetry at a reflecting boundary.
Base-folding coefficients (Table 1): ``\\alpha_1 = 0``, ``\\beta_1 = 1``.
"""
const R1T1 = Dict("α1" =>  0.0, "β1" =>  1.0)

"""
Rank-1, type-2 boundary condition (Ooyama 2002, Eq. 3.2d): **zero second
derivative** at the boundary, ``u''(x_0) = 0``. Removes one border coefficient.
Base-folding coefficients (Table 1): ``\\alpha_1 = 2``, ``\\beta_1 = -1``.
"""
const R1T2 = Dict("α1" =>  2.0, "β1" => -1.0)

"""
Rank-2, type-1-0 boundary condition (Ooyama 2002, Eq. 3.2f): **zero value and
zero first derivative** at the boundary, ``u(x_0) = u'(x_0) = 0``. Removes two
border coefficients. Appropriate for a symmetrically reflecting boundary.
Base-folding coefficients (Table 1): ``\\alpha_2 = 1``, ``\\beta_2 = -0.5``.
"""
const R2T10 = Dict("α2" => 1.0, "β2" => -0.5)

"""
Rank-2, type-2-0 boundary condition (Ooyama 2002, Eq. 3.2g): **zero value and
zero second derivative** at the boundary, ``u(x_0) = u''(x_0) = 0``. Removes
two border coefficients. Forces the field to be **antisymmetric** with respect
to the boundary (the implicit field on the other side has opposite sign).
Base-folding coefficients (Table 1): ``\\alpha_2 = -1``, ``\\beta_2 = 0``.
"""
const R2T20 = Dict("α2" => -1.0, "β2" => 0.0)

"""
Rank-3 boundary condition (Ooyama 2002, Eq. 3.2h): **zero value, zero first
derivative, and zero second derivative** at the boundary,
``u(x_0) = u'(x_0) = u''(x_0) = 0``. Eliminates all three border
coefficients. The inhomogeneous variant R3X (where the three conditions carry
external data from an adjacent domain) is the primary tool for domain nesting
and will be implemented in a future release.
"""
const R3 = Dict("R3" => 0)

"""
Rank-3, inhomogeneous boundary condition (Ooyama 2002, section 3): **specified
value, first derivative, and second derivative** at the boundary,
``u(x_0) = u_0,\\; u'(x_0) = u_1,\\; u''(x_0) = u_2``. Eliminates all three
border coefficients, identical to R3 in the gammaBC matrix, but the SAtransform
uses a background coefficient vector `ahat` that carries the inhomogeneous data.
The primary use case is grid nesting, where an inner grid obtains boundary data
from an outer grid that changes each timestep. Set boundary values via
[`set_ahat_r3x!`](@ref).
"""
const R3X = Dict("R3X" => 0)

"""
Rank-1, **inhomogeneous Neumann** boundary condition: ``u'(x_0) = g`` with `g`
supplied at RUNTIME rather than baked into the basis. Identical to R1T1
(`α1 = 0, β1 = 1`) in the `gammaBC` matrix — so the admissible subspace, and
therefore every stability property of a solver built on this basis, is exactly
R1T1's — but the SAtransform adds the background coefficient vector `ahat`,
which carries `g`. Set it with [`set_ahat_neumann!`](@ref).

The motivating case is a rigid wall in a compressible atmosphere. `w ≡ 0` at the
wall makes ``∂p'/∂z = -g ρ_t'`` an exact identity there, so the pressure needs a
*nonzero, state-dependent* wall derivative — while the semi-implicit acoustic
solve, which eliminates `w` and cannot see that derivative, needs the R1T1
subspace to stay operator-consistent. Homogeneous R1T1 gets the second and loses
the first; R1T2 gets the first and loses the second (measurably: it costs a
factor ~2.7 in stable timestep). R1T1X gets both, because `ahat` is an AFFINE
offset and leaves the homogeneous subspace — hence the stability — untouched.
"""
const R1T1X = Dict("α1" => 0.0, "β1" => 1.0, "X1" => 1)

"""
Periodic boundary condition (Ooyama 2002, section 3e): couples the left and
right domain boundaries to simulate a cyclically continuous space. The border
basis functions are folded onto the interior so that the domain has exactly
`num_cells` independent coefficients. This is the only BC option for the
[Fourier](https://csu-tropical.github.io/Springsteel.jl/dev/fourier/) module and is also available for B-splines.
"""
const PERIODIC = Dict("PERIODIC" => 0)

# Default mish points per cell (kept for backward compatibility; prefer sp.mubar)
const mubar = 3
const gaussweight = [5.0/18.0, 8.0/18.0, 5.0/18.0]

# ── Quadrature rule tables ────────────────────────────────────────────────────
# Gauss-Legendre nodes on [-1, 1] and weights (sum to 2) for mubar 1–5.
# These are mapped to [0, 1] by _quadrature_rule.

const _GL_NODES = Dict{Int,Vector{Float64}}(
    1 => [0.0],
    2 => [-1.0/sqrt(3.0), 1.0/sqrt(3.0)],
    3 => [-sqrt(3.0/5.0), 0.0, sqrt(3.0/5.0)],
    4 => [-sqrt(3.0/7.0 + 2.0/7.0*sqrt(6.0/5.0)),
           -sqrt(3.0/7.0 - 2.0/7.0*sqrt(6.0/5.0)),
            sqrt(3.0/7.0 - 2.0/7.0*sqrt(6.0/5.0)),
            sqrt(3.0/7.0 + 2.0/7.0*sqrt(6.0/5.0))],
    5 => [-sqrt(5.0 + 2.0*sqrt(10.0/7.0))/3.0,
           -sqrt(5.0 - 2.0*sqrt(10.0/7.0))/3.0,
            0.0,
            sqrt(5.0 - 2.0*sqrt(10.0/7.0))/3.0,
            sqrt(5.0 + 2.0*sqrt(10.0/7.0))/3.0],
)
const _GL_WEIGHTS = Dict{Int,Vector{Float64}}(
    1 => [2.0],
    2 => [1.0, 1.0],
    3 => [5.0/9.0, 8.0/9.0, 5.0/9.0],
    4 => [(18.0 - sqrt(30.0))/36.0,
           (18.0 + sqrt(30.0))/36.0,
           (18.0 + sqrt(30.0))/36.0,
           (18.0 - sqrt(30.0))/36.0],
    5 => [(322.0 - 13.0*sqrt(70.0))/900.0,
           (322.0 + 13.0*sqrt(70.0))/900.0,
            128.0/225.0,
           (322.0 + 13.0*sqrt(70.0))/900.0,
           (322.0 - 13.0*sqrt(70.0))/900.0],
)

const _MAX_GAUSS_MUBAR = 5

"""
    _quadrature_rule(mubar::Int, quadrature::Symbol) -> (Vector{Float64}, Vector{Float64})

Return `(quadpoints, quadweights)` for the given `mubar` and quadrature type.

- `quadpoints`: positions within a cell as fractions of DX, in `[0, 1)`.
- `quadweights`: integration weights normalised so that `sum(quadweights) == 1`.
  Multiply by `DX` to get the physical integration weight.

Quadrature types:
- `:gauss` — Gauss-Legendre rule (mubar 1–$(_MAX_GAUSS_MUBAR) supported).
- `:regular` — equispaced midpoint rule (any mubar ≥ 1).
"""
function _quadrature_rule(mb::Int, quadrature::Symbol)
    if mb < 1
        throw(ArgumentError("mubar must be ≥ 1, got $mb"))
    end

    if quadrature == :gauss
        if mb > _MAX_GAUSS_MUBAR
            throw(ArgumentError(
                "Gauss-Legendre tables only available for mubar 1–$(_MAX_GAUSS_MUBAR), got $mb. " *
                "Use quadrature=:regular for larger mubar."))
        end
        # Map GL nodes from [-1, 1] to [0, 1] and scale weights to sum to 1
        gl_nodes = _GL_NODES[mb]
        gl_weights = _GL_WEIGHTS[mb]
        qpts = [(xi + 1.0) / 2.0 for xi in gl_nodes]
        qwts = [w / 2.0 for w in gl_weights]
        return qpts, qwts

    elseif quadrature == :regular
        # Equispaced midpoint rule: points at cell-local (2k-1)/(2N)
        qpts = [(2*k - 1) / (2*mb) for k in 1:mb]
        qwts = fill(1.0 / mb, mb)
        return qpts, qwts

    else
        throw(ArgumentError(
            "Unknown quadrature type: $quadrature. Use :gauss or :regular."))
    end
end

"""
    SplineParameters

Immutable parameter struct (using `@kwdef`) for a 1D cubic B-spline basis.

# Fields
- `xmin::Float64`: Left boundary of the domain
- `xmax::Float64`: Right boundary of the domain
- `num_cells::Int64`: Number of spline cells
- `mubar::Int64`: Number of quadrature (mish) points per cell (default `3`).
  This controls the physical grid density within each cell. The spectral resolution
  is always `bDim = num_cells + 3` regardless of `mubar`.
- `quadrature::Symbol`: Quadrature type (default `:gauss`).
  - `:gauss` — Gauss-Legendre quadrature (mubar 1–5). Optimal integration accuracy.
  - `:regular` — equispaced midpoint rule (any mubar ≥ 1). Produces a globally
    uniform physical grid with spacing `DX/mubar`.
- `l_q::Float64`: Filter length scale (default `2.0`). Larger values produce smoother spectral fits
- `BCL::Dict`: Left boundary condition (one of [`R0`](@ref), [`R1T0`](@ref), [`R1T1`](@ref), [`R1T2`](@ref), [`R2T10`](@ref), [`R2T20`](@ref), [`R3`](@ref), [`PERIODIC`](@ref))
- `BCR::Dict`: Right boundary condition (same options as `BCL`)
- `DX::Float64`: Cell width, computed as `(xmax - xmin) / num_cells`
- `DXrecip::Float64`: Reciprocal of `DX`, precomputed for efficiency
- `bDim::Int64`: Number of spectral coefficients, computed as `num_cells + 3`
- `mishDim::Int64`: Total physical (mish) gridpoints, computed as `num_cells * mubar`
- `weight::Symbol`: Metric weight `w(x)` of the least-squares fit (default `:none`, `w ≡ 1`).
  `:radial` reads `x` as a radius (`xmin ≥ 0`) and fits in the cylindrical metric, `w(x) = x`:
  the transform minimises ``\\sum_g W_g w_g (u_g - f_g)^2 + \\varepsilon_q \\int w\\,(u^{(3)})^2 dx``,
  so its normal equations with the test function ``\\psi = 1`` (in the space under R0, R1T1,
  R1T2) preserve the weighted quadrature integral ``\\sum_g W_g x_g f_g = \\int f\\, r\\, dr``
  exactly -- the mass of an axisymmetric field. Unweighted, that would need ``\\psi = x`` in the
  space, which a zero-gradient (R1T1) end excludes. The weight enters the SB projection and the
  `(P + Q)` Gram matrix (so the R3X/R1T1X `ahat` path and the positivity limiter, whose mass
  weights are the basis integrals, are weighted consistently) and nothing else: the SI
  evaluation is unchanged, and the integration operator (`P⁽¹⁾`, `SBxtransform`, `SIInt*`) stays
  unweighted, a separate projection of its own. Periodic BCs are refused with `:radial`.
- `zero_mish_left::Int64`: Number of leading mish points at which the spline is constrained to
  VANISH (default `0`, the ordinary spline). The SA solve then minimises the same functional
  over the BC space intersected with ``\\{u : u(x_g) = 0,\\ g = 1 \\ldots n\\}`` (an equality-
  constrained fit; see `PointConstrainedFactor`), so the reconstruction is zero, to rounding, at
  those points and the fit elsewhere is the best one that is. Only the open-form `(P + Q)` solve
  changes: SB, SI, Γ, the `(P + Q)` matrix and the integration operator are the unconstrained
  spline's and are shared with it, and the banded solve is kept (a ``\\le 3``-dimensional dense
  head on the banded factor). Used for the radial fit of a Fourier wavenumber on the cylinders,
  whose innermost rings cannot carry it (`SpringsteelGridParameters.wavenumber_cut = :ring_zeros`).
  Refused with PERIODIC BCs, with an inhomogeneous left BC (R3X, R1T1X: their `ahat` would
  re-add content at the constrained points) and when the constrained points reach the cells
  carrying an inhomogeneous right BC. A positivity bound cannot be installed on such a spline.

# Example
```julia
sp = CubicBSpline.SplineParameters(
    xmin = 0.0,
    xmax = 100.0,
    num_cells = 20,
    l_q = 2.0,
    BCL = CubicBSpline.R0,
    BCR = CubicBSpline.R0
)

# Regular grid with 2 points per cell
sp_reg = CubicBSpline.SplineParameters(
    xmin = 0.0, xmax = 100.0, num_cells = 20,
    mubar = 2, quadrature = :regular
)
```

See also: [`Spline1D`](@ref), `_quadrature_rule` (internal)
"""
Base.@kwdef struct SplineParameters
    xmin::real = 0.0
    xmax::real = 0.0
    num_cells::int = 1
    mubar::int = 3
    quadrature::Symbol = :gauss
    l_q::real = 2.0
    BCL::Dict = R0
    BCR::Dict = R0
    DX::real = (xmax - xmin) / num_cells
    DXrecip::real = 1.0/DX
    bDim::int = num_cells + 3
    mishDim::int = num_cells * mubar
    weight::Symbol = :none
    zero_mish_left::int = 0
end

function Base.:(==)(a::SplineParameters, b::SplineParameters)
    a.xmin == b.xmin && a.xmax == b.xmax && a.num_cells == b.num_cells &&
    a.mubar == b.mubar && a.quadrature == b.quadrature && a.l_q == b.l_q &&
    a.BCL == b.BCL && a.BCR == b.BCR && a.weight == b.weight &&
    a.zero_mish_left == b.zero_mish_left
end

function Base.hash(sp::SplineParameters, h::UInt)
    h = hash(:SplineParameters, h)
    for f in (sp.xmin, sp.xmax, sp.num_cells, sp.mubar, sp.quadrature, sp.l_q, sp.BCL, sp.BCR)
        h = hash(f, h)
    end
    # the default weight leaves the hash of every existing parameter set unchanged
    sp.weight === :none || (h = hash(sp.weight, h))
    # likewise the default zero_mish_left
    sp.zero_mish_left == 0 || (h = hash((:zero_mish_left, sp.zero_mish_left), h))
    return h
end

function _validate_spline_params(sp::SplineParameters)
    if sp.mubar < 1
        throw(ArgumentError("mubar must be ≥ 1, got $(sp.mubar)"))
    end
    if sp.quadrature ∉ (:gauss, :regular)
        throw(ArgumentError(
            "Unknown quadrature type: $(sp.quadrature). Use :gauss or :regular."))
    end
    if sp.quadrature == :gauss && sp.mubar > _MAX_GAUSS_MUBAR
        throw(ArgumentError(
            "Gauss-Legendre tables only available for mubar 1–$(_MAX_GAUSS_MUBAR), got $(sp.mubar). " *
            "Use quadrature=:regular for larger mubar."))
    end
    if sp.weight ∉ (:none, :radial)
        throw(ArgumentError("Unknown spline weight: $(sp.weight). Use :none or :radial."))
    end
    if sp.weight === :radial
        sp.xmin < 0.0 && throw(ArgumentError(
            "weight = :radial reads x as a radius and needs xmin ≥ 0, got xmin = $(sp.xmin)"))
        (sp.BCL == PERIODIC || sp.BCR == PERIODIC) && throw(ArgumentError(
            "weight = :radial is refused with PERIODIC boundary conditions (a radius is not periodic)"))
    end
    if sp.zero_mish_left != 0
        (0 <= sp.zero_mish_left <= sp.mishDim) || throw(ArgumentError(
            "zero_mish_left must be in 0:mishDim = 0:$(sp.mishDim), got $(sp.zero_mish_left)"))
        (sp.BCL == PERIODIC || sp.BCR == PERIODIC) && throw(ArgumentError(
            "zero_mish_left > 0 is refused with PERIODIC boundary conditions"))
        (haskey(sp.BCL, "R3X") || haskey(sp.BCL, "X1")) && throw(ArgumentError(
            "zero_mish_left > 0 is refused with an inhomogeneous BCL (R3X / R1T1X): its ahat " *
            "would re-add content at the constrained points"))
        rR = _bc_rank_rows(sp.BCR, :right)
        (rR !== nothing && sp.num_cells < rR[1]) && throw(ArgumentError(
            "zero_mish_left > 0 needs num_cells ≥ the right BC's rank $(rR[1]), got $(sp.num_cells)"))
    end
    _validate_bc_cell_count(sp)
end

# The quadrature factor of the mish/quadrature point `x` with Gauss weight `qw`: `DX·qw` for the
# unweighted fit (the exact expression the transforms always used, so `:none` is bitwise the old
# transform) and `DX·qw·x` for the cylindrical-metric fit.
@inline _wq(sp::SplineParameters, qw, x) =
    sp.weight === :radial ? (sp.DX * qw) * x : sp.DX * qw

# Rank of a cubic-spline BC (coefficients it slaves) and the number of free-coefficient rows
# of Γ its slaved coefficients are written in, as built by `GammaBC` / `calcGammaBC`:
#   α1 (R1T0, R1T1, R1T2, R1T1X): rank 1, two rows   α2 (R2T10, R2T20): rank 2, one row
#   R0: rank 0, none   R3 / R3X: rank 3, none   PERIODIC: rank 1 left / 2 right, 1 / 2 rows
# `nothing` for a BC GammaBC does not recognise (it raises its own error).
function _bc_rank_rows(bc::Dict, side::Symbol)
    haskey(bc, "α1") && return (1, 2)
    haskey(bc, "α2") && return (2, 1)
    bc == R0 && return (0, 0)
    (bc == R3 || haskey(bc, "R3X")) && return (3, 0)
    bc == PERIODIC && return side === :left ? (1, 1) : (2, 2)
    return nothing
end

# A BC set is degenerate when the free space Minterior = num_cells + 3 - rankL - rankR has
# fewer rows than either side's slaved coefficients are expressed in. Γ cannot represent such
# a set, and the @inbounds Γ applies in SAtransform!/SIIntcoefficients! would index outside
# it, so reject it here with the minimum cell count instead.
function _validate_bc_cell_count(sp::SplineParameters)
    L = _bc_rank_rows(sp.BCL, :left)
    R = _bc_rank_rows(sp.BCR, :right)
    (L === nothing || R === nothing) && return nothing
    (rL, needL), (rR, needR) = L, R
    need = max(needL, needR)
    Minterior = sp.num_cells + 3 - rL - rR
    if Minterior < need
        ncmin = max(1, need + rL + rR - 3)
        throw(ArgumentError(
            "boundary conditions BCL = $(sp.BCL), BCR = $(sp.BCR) need at least $ncmin " *
            "cells, got num_cells = $(sp.num_cells): they constrain $(rL) + $(rR) of the " *
            "$(sp.num_cells + 3) coefficients, leaving $(Minterior) free, and they are " *
            "expressed in $(need) free coefficient(s)."))
    end
    return nothing
end

# BC kind codes for GammaBC fast-path dispatch (Int8 to keep struct compact).
const _GBC_R0  = Int8(0)   # No constraints; identity block over the relevant range
const _GBC_α1  = Int8(1)   # Rank-1 (Dirichlet-like): two stacked entries on the boundary column
const _GBC_α2  = Int8(2)   # Rank-2: two stacked entries on a single boundary row
const _GBC_PER = Int8(3)   # Periodic wraparound (corner couplings)
const _GBC_R3  = Int8(4)   # Rank-3 (R3 / R3X): pure interior selector, no boundary contribution

"""
    GammaBC <: AbstractMatrix{Float64}

Structured representation of the boundary-condition projection matrix Γ.

Γ has size `(Minterior, Mdim)` and a very specific shape: an identity block over
the interior columns plus at most two non-zero entries per boundary column. Storing
the full dense matrix wastes both memory and time — every `mul!(out, Γ, b)` in
`SAtransform!` was an O(Mdim²) matrix-vector product against an essentially
identity matrix. This type exposes the structure to enable O(Mdim) apply operations
while still subtyping `AbstractMatrix{Float64}` for any code path that wants the
dense view (`Matrix(γ)`, `getindex`, `≈`, etc.).

# Apply rules

Let `i ∈ 1:Minterior` and `j ∈ 1:Mdim`. The interior identity block satisfies
`Γ[i, i + rankL] = 1`, so

    (Γ b)[i] = b[i + rankL]                       for i ∈ 1:Minterior
    (Γᵀ x)[j] = x[j - rankL]                      for j ∈ rankL+1 : Mdim - rankR

Plus boundary corrections (added on top of the base shift); see the source for the
full BCL/BCR table.
"""
struct GammaBC <: AbstractMatrix{Float64}
    Mdim::Int
    Minterior::Int
    rankL::Int
    rankR::Int
    leftKind::Int8
    rightKind::Int8
    αL::Float64
    βL::Float64
    αR::Float64
    βR::Float64
end

Base.size(γ::GammaBC) = (γ.Minterior, γ.Mdim)

@inline function Base.getindex(γ::GammaBC, i::Int, j::Int)
    @boundscheck checkbounds(γ, i, j)
    val = (j == i + γ.rankL) ? 1.0 : 0.0
    if γ.leftKind == _GBC_α1
        if j == 1
            i == 1 && (val += γ.αL)
            i == 2 && (val += γ.βL)
        end
    elseif γ.leftKind == _GBC_α2
        if j == 1 && i == 1
            val += γ.αL
        elseif j == 2 && i == 1
            val += γ.βL
        end
    elseif γ.leftKind == _GBC_PER
        if j == 1 && i == γ.Minterior
            val += 1.0
        end
    end
    if γ.rightKind == _GBC_α1
        if j == γ.Mdim
            i == γ.Minterior     && (val += γ.αR)
            i == γ.Minterior - 1 && (val += γ.βR)
        end
    elseif γ.rightKind == _GBC_α2
        if j == γ.Mdim && i == γ.Minterior
            val += γ.αR
        elseif j == γ.Mdim - 1 && i == γ.Minterior
            val += γ.βR
        end
    elseif γ.rightKind == _GBC_PER
        if j == γ.Mdim - 1 && i == 1
            val += 1.0
        elseif j == γ.Mdim && i == 2
            val += 1.0
        end
    end
    return val
end

"""
    GammaBC(sp::SplineParameters) -> GammaBC

Build the structured Γ operator from a `SplineParameters`. Mirrors the BC ladder
in [`calcGammaBC`](@ref) — both must agree element-wise (verified in tests).
"""
function GammaBC(sp::SplineParameters)
    if haskey(sp.BCL, "α1")
        rankL = 1; leftKind = _GBC_α1
        αL = sp.BCL["α1"]; βL = sp.BCL["β1"]
    elseif haskey(sp.BCL, "α2")
        rankL = 2; leftKind = _GBC_α2
        αL = sp.BCL["α2"]; βL = sp.BCL["β2"]
    elseif sp.BCL == R0
        rankL = 0; leftKind = _GBC_R0
        αL = 0.0; βL = 0.0
    elseif sp.BCL == R3 || haskey(sp.BCL, "R3X")
        rankL = 3; leftKind = _GBC_R3
        αL = 0.0; βL = 0.0
    elseif sp.BCL == PERIODIC
        rankL = 1; leftKind = _GBC_PER
        αL = 0.0; βL = 0.0
    else
        error("GammaBC: unrecognised BCL: $(sp.BCL)")
    end

    if haskey(sp.BCR, "α1")
        rankR = 1; rightKind = _GBC_α1
        αR = sp.BCR["α1"]; βR = sp.BCR["β1"]
    elseif haskey(sp.BCR, "α2")
        rankR = 2; rightKind = _GBC_α2
        αR = sp.BCR["α2"]; βR = sp.BCR["β2"]
    elseif sp.BCR == R0
        rankR = 0; rightKind = _GBC_R0
        αR = 0.0; βR = 0.0
    elseif sp.BCR == R3 || haskey(sp.BCR, "R3X")
        rankR = 3; rightKind = _GBC_R3
        αR = 0.0; βR = 0.0
    elseif sp.BCR == PERIODIC
        rankR = 2; rightKind = _GBC_PER
        αR = 0.0; βR = 0.0
    else
        error("GammaBC: unrecognised BCR: $(sp.BCR)")
    end

    Mdim = sp.num_cells + 3
    Minterior = Mdim - rankL - rankR
    return GammaBC(Mdim, Minterior, rankL, rankR, leftKind, rightKind, αL, βL, αR, βR)
end

# ── Fast in-place apply: out (Minterior) ← Γ * b (Mdim) ────────────────────────
function LinearAlgebra.mul!(out::AbstractVector{Float64},
                            γ::GammaBC,
                            b::AbstractVector{Float64})
    Min = γ.Minterior
    rL  = γ.rankL
    @boundscheck (length(out) == Min && length(b) == γ.Mdim) ||
        throw(DimensionMismatch("GammaBC mul!: size(γ)=$((Min,γ.Mdim)), out=$(length(out)), b=$(length(b))"))
    @inbounds for i in 1:Min
        out[i] = b[i + rL]
    end
    lk = γ.leftKind
    @inbounds if lk == _GBC_α1
        out[1] += γ.αL * b[1]
        out[2] += γ.βL * b[1]
    elseif lk == _GBC_α2
        out[1] += γ.αL * b[1] + γ.βL * b[2]
    elseif lk == _GBC_PER
        out[Min] += b[1]
    end
    rk = γ.rightKind
    Mdim = γ.Mdim
    @inbounds if rk == _GBC_α1
        out[Min]     += γ.αR * b[Mdim]
        out[Min - 1] += γ.βR * b[Mdim]
    elseif rk == _GBC_α2
        out[Min]     += γ.αR * b[Mdim] + γ.βR * b[Mdim - 1]
    elseif rk == _GBC_PER
        out[1] += b[Mdim - 1]
        out[2] += b[Mdim]
    end
    return out
end

# ── Fast in-place apply: out (Mdim) ← Γᵀ * x (Minterior) ───────────────────────
function LinearAlgebra.mul!(out::AbstractVector{Float64},
                            γt::LinearAlgebra.Adjoint{Float64,GammaBC},
                            x::AbstractVector{Float64})
    γ = parent(γt)
    Min = γ.Minterior
    rL  = γ.rankL
    rR  = γ.rankR
    Mdim = γ.Mdim
    @boundscheck (length(out) == Mdim && length(x) == Min) ||
        throw(DimensionMismatch("GammaBC adjoint mul!: size(γᵀ)=$((Mdim,Min)), out=$(length(out)), x=$(length(x))"))
    @inbounds for j in 1:rL
        out[j] = 0.0
    end
    @inbounds for j in (Mdim - rR + 1):Mdim
        out[j] = 0.0
    end
    @inbounds for i in 1:Min
        out[i + rL] = x[i]
    end
    lk = γ.leftKind
    @inbounds if lk == _GBC_α1
        out[1] = γ.αL * x[1] + γ.βL * x[2]
    elseif lk == _GBC_α2
        out[1] = γ.αL * x[1]
        out[2] = γ.βL * x[1]
    elseif lk == _GBC_PER
        out[1] = x[Min]
    end
    rk = γ.rightKind
    @inbounds if rk == _GBC_α1
        out[Mdim] = γ.αR * x[Min] + γ.βR * x[Min - 1]
    elseif rk == _GBC_α2
        out[Mdim - 1] = γ.βR * x[Min]
        out[Mdim]     = γ.αR * x[Min]
    elseif rk == _GBC_PER
        out[Mdim - 1] = x[1]
        out[Mdim]     = x[2]
    end
    return out
end

"""
    _MishBasisWeights

Internal. The cubic B-spline basis values at a spline's own mish points, for the inverse
transforms `SItransform` (derivative 0), `SIxtransform` (1) and `SIxxtransform` (2).

The mish is fixed for the life of a spline, so the per-point work the arbitrary-points
`SItransform(sp, a, points, u, derivative)` repeats on every call (locating the support,
applying the `-1 ≤ m ≤ num_cells+1` guard, evaluating `basis` four times) is done once
here. Entry `w[t, i, d+1]` is `basis(sp, m, x_i, d)` for the `t`-th in-range node `m` of
point `i`, in the order the per-point loop visits them, and coefficient `first[i] + t - 1`
pairs with it. The weights are produced BY `basis`, and the cached transform sums
`w * a` terms into a zero in the same order, so it is bitwise the per-point path.

Boundary conditions do not enter: `basis` and the mish depend only on the domain, cell
count and quadrature, and every BC (periodic included) acts on the coefficients through
`gammaBC` in the SA step, never in SI.
"""
struct _MishBasisWeights
    first::Vector{Int}       # coefficient index (mi) of the first in-range node, per point
    nterm::Vector{Int}       # number of in-range nodes (≤ 4), per point
    w::Array{Float64, 3}     # (4, npoints, 3): weights for derivatives 0, 1, 2
end

"""
    Spline1D

One-dimensional cubic B-spline object.  Construct via `Spline1D(sp::SplineParameters)`.

# Fields
- `params::SplineParameters`: Configuration (domain, cells, BCs, filter length, mubar, quadrature)
- `quadpoints::Vector{Float64}`: Cell-local quadrature positions in `[0, 1)` (length `mubar`)
- `quadweights::Vector{Float64}`: Quadrature weights normalised to sum to 1 (length `mubar`)
- `gammaBC::Matrix{Float64}`: Boundary-condition projection matrix (maps interior to full coefficient space)
- `pq`: Full `(P + Q)` matrix used in the least-squares / variational solve
- `pqFactor::AbstractSplineFactor`: Banded LLᵀ Cholesky factorisation of the open-form `(P + Q)` matrix for fast solves. A `BandedCholesky3` for non-periodic BCs (cubic B-splines have fixed half-bandwidth 3); a `DenseSplineFactor` for the periodic-BC fallback where Γ wraparound breaks the band structure.
- `p1`: Full `(P⁽¹⁾ + Q)` matrix for the integral variational solve (same Q as `pq`, but P uses first-derivative basis ``\\varphi'_m``; see [`calcP1factor`](@ref))
- `p1Factor::AbstractSplineFactor`: Banded (or dense, for periodic BCs) LLᵀ Cholesky factorisation of the open-form `(P⁽¹⁾ + Q)` matrix, used by [`SIIntcoefficients`](@ref) for fast integration solves
- `mishPoints::Vector{Float64}`: Physical locations of the mish points (length `num_cells * mubar`)
- `uMish::Vector{Float64}`: Physical field values at mish points (mutable working buffer)
- `b::Vector{Float64}`: B-vector (result of SB transform, inner products ⟨φₘ, u⟩)
- `a::Vector{Float64}`: Spectral coefficient vector (result of SA transform)
- `ahat::Vector{Float64}`: Background coefficient vector for inhomogeneous R3X boundary conditions (length `bDim`). Initialised to zeros; set via [`set_ahat_r3x!`](@ref) for grid nesting.
- `lower::Vector{Float64}`: Per-coefficient lower bound for the positivity-constrained solve, or **empty** (the default) for the ordinary unconstrained solve. Set via [`set_lower_bound!`](@ref). See [`SAtransform_bounded!`](@ref).
- `ibwt::Vector{Float64}`: Exact basis-function integrals `wᵢ = ∫Bᵢ dx`, populated alongside `lower`; empty when unbounded. These make the constrained solve conservative, since `∫f = Σᵢ aᵢ wᵢ`.

# Notes
- Constructing `Spline1D` builds `gammaBC` and factorises the `(P + Q)` matrix, which is the
  computationally expensive step.  Reuse spline objects when possible.
- The number of quadrature points per cell (`mubar`) and the quadrature type
  (`:gauss` or `:regular`) are set in [`SplineParameters`](@ref).

See also: [`SplineParameters`](@ref), [`SBtransform`](@ref), [`SAtransform`](@ref), [`SItransform`](@ref)
"""
struct Spline1D
    params::SplineParameters
    quadpoints::Vector{real}
    quadweights::Vector{real}
    gammaBC::GammaBC
    pq::Symmetric{Float64, Matrix{Float64}}
    pqFactor::Union{BandedCholesky3, DenseSplineFactor, PointConstrainedFactor}
    p1::Symmetric{Float64, Matrix{Float64}}
    p1Factor::Union{BandedCholesky3, DenseSplineFactor}
    mishPoints::Vector{real}
    uMish::Vector{real}
    b::Vector{real}
    a::Vector{real}
    ahat::Vector{real}
    # Scratch buffers for in-place transforms. Allocated once at construction.
    # `_scratch_btilde` (length bDim) holds (b - pq·ahat) for the R3X SA path
    #   and the negated SBxtransform output for the integration (SIInt) path.
    # `_scratch_Min`/`_scratch_Mout` (length Minterior) hold the input/output
    #   of the pqFactor / p1Factor solve in interior space.
    # `_scratch_bx` (length bDim) holds the SBxtransform forward result for
    #   the SIIntcoefficients path.
    _scratch_btilde::Vector{real}
    _scratch_Min::Vector{real}
    _scratch_Mout::Vector{real}
    _scratch_bx::Vector{real}
    # Precomputed SBtransform projection matrix: b = _sb_matrix * uMish.
    # Sparse with at most 4*mubar nonzeros per row; entries bake in DX, qwts,
    # and basis values. Built once at construction.
    _sb_matrix::SparseMatrixCSC{real, int}
    # Positivity support. EMPTY is the sentinel for "unconstrained", so the fast path in
    # `SAtransform_bounded!` is a single `isempty` on a concretely-typed field and every
    # existing configuration is bit-identical. Both are resized together by
    # `set_lower_bound!` and emptied by `clear_lower_bound!`.
    lower::Vector{real}
    ibwt::Vector{real}
    # Mass that the constrained solve could NOT place because the column was infeasible
    # (its total mass is below the minimum an admissible field can have). Accumulated, not
    # reset; read it to know whether the limiter is silently creating mass.
    _bound_shortfall::Base.RefValue{real}
    # Basis weights at `mishPoints` for SI / SIx / SIxx, tabulated once per template and
    # shared like `mishPoints` (see `_MishBasisWeights`). `nothing` only if tabulation was
    # not possible, in which case the mish transforms take the per-point `basis()` path.
    _mish_weights::Union{Nothing, _MishBasisWeights}
    # `_has_ahat(params)`, recorded at construction: whether the SA solve carries `ahat`
    # (R3X / R1T1X). The BC set is fixed for the life of a spline — Γ and the factorisations
    # are built from it and no API adds or removes BC entries; `ahat` itself stays live.
    _ahat_bc::Bool
end

"""
    basis(sp::SplineParameters, m::Int64, x::Float64, derivative::Int64) -> Float64

Evaluate the cubic B-spline basis function φₘ(x) or one of its derivatives.

Follows the Ooyama (2002) compact-support cubic B-spline formulation. Each basis function
is nonzero only within two cell widths of node `m`.

# Arguments
- `sp::SplineParameters`: Spline configuration (domain and cell width)
- `m::Int64`: Node index.  Node positions are `xmin + m*DX` for `m = -1, 0, ..., num_cells+1`
- `x::Float64`: Physical evaluation point; must lie within `[sp.xmin, sp.xmax]`
- `derivative::Int64`: Order of derivative to evaluate:
  - `0` — function value
  - `1` — first derivative ∂φ/∂x
  - `2` — second derivative ∂²φ/∂x²
  - `3` — third derivative (piecewise constant, used for the Q-matrix smoothing term)

# Returns
- `Float64`: Value of φₘ(x) or its requested derivative at `x`

# Throws
- `DomainError` if `x` lies outside `[sp.xmin, sp.xmax]`
"""
function basis(sp::SplineParameters, m::int, x::real, derivative::int)
    
    b = 0.0
    if (x < sp.xmin) || (x > sp.xmax)
        throw(DomainError(x, "x outside spline domain"))
    end
    xm = sp.xmin + (m * sp.DX)
    delta = (x - xm) * sp.DXrecip
    z = abs(delta)
    if (z < 2.0)
        if (derivative == 0)
            z = 2.0 - z
            b = (z*z*z) * ONESIXTH
            z -= 1.0
            if (z > 0)
                b -= (z*z*z) * FOURSIXTH
           end
        elseif (derivative == 1)
            z = 2.0 - z
            b = (z*z) * ONESIXTH
            z -= 1.0
            if (z > 0)
                b -= (z*z) * FOURSIXTH
            end
            b *= ((delta > 0) ? -1.0 : 1.0) * 3.0 * sp.DXrecip
        elseif (derivative == 2)
            z = 2.0 - z
            b = z
            z -= 1.0
            if (z > 0)
                b -= z * 4
            end
            b *= sp.DXrecip * sp.DXrecip
        elseif (derivative == 3)
            if (z > 1.0)
                b = 1.0
            elseif (z < 1.0)
                b = -3.0
            end
            b *= ((delta > 0) ? -1.0 : 1.0) * sp.DXrecip * sp.DXrecip * sp.DXrecip
        end
    end
    return b
end

"""
    calcGammaBC(sp::SplineParameters) -> Matrix{Float64}

Build the boundary-condition projection matrix Γ.

The matrix maps the interior (free) spline coefficients to the full coefficient vector
of length `num_cells + 3`, encoding the homogeneous boundary conditions specified by
`sp.BCL` and `sp.BCR`.  It is used inside [`SAtransform`](@ref) to fold and unfold
boundary conditions during the spectral solve.

# Arguments
- `sp::SplineParameters`: Spline parameters including `BCL`, `BCR`, and `num_cells`

# Returns
- `Matrix{Float64}`: Projection matrix of size `(Minterior, num_cells+3)` where
  `Minterior = num_cells + 3 - rankL - rankR` and `rankL`/`rankR` are the number of
  constraints imposed by the left/right BCs.
"""
function calcGammaBC(sp::SplineParameters)
    if haskey(sp.BCL,"α1")
        rankL = 1
    elseif haskey(sp.BCL,"α2")
        rankL = 2
    elseif sp.BCL == R0
        rankL = 0
    elseif sp.BCL == R3 || haskey(sp.BCL, "R3X")
        rankL = 3
    elseif sp.BCL == PERIODIC
        rankL = 1
    end

    if haskey(sp.BCR,"α1")
        rankR = 1
    elseif haskey(sp.BCR,"α2")
        rankR = 2
    elseif sp.BCR == R0
        rankR = 0
    elseif sp.BCR == R3 || haskey(sp.BCR, "R3X")
        rankR = 3
    elseif sp.BCR == PERIODIC
        rankR = 2
    end

    Mdim = sp.num_cells + 3
    Minterior_dim = Mdim - rankL - rankR

    # Create the BC matrix
    gammaBC = zeros(real, Minterior_dim, Mdim)
    if haskey(sp.BCL,"α1")
        gammaBC[1,1] = sp.BCL["α1"]
        gammaBC[2,1] = sp.BCL["β1"]
        gammaBC[:,2:(Mdim-rankR)] = Matrix(1.0I, Minterior_dim, Minterior_dim)
    elseif haskey(sp.BCL,"α2")
        gammaBC[1,1] = sp.BCL["α2"]
        gammaBC[1,2] = sp.BCL["β2"]
        gammaBC[:,3:(Mdim-rankR)] = Matrix(1.0I, Minterior_dim, Minterior_dim)
    elseif sp.BCL == PERIODIC
        gammaBC[Minterior_dim,1] = 1.0
        gammaBC[:,2:(Mdim-rankR)] = Matrix(1.0I, Minterior_dim, Minterior_dim)
    elseif sp.BCL == R3 || haskey(sp.BCL, "R3X")
        gammaBC[:,4:(Mdim-rankR)] = Matrix(1.0I, Minterior_dim, Minterior_dim)
    else
        gammaBC[:,1:(Mdim-rankR)] = Matrix(1.0I, Minterior_dim, Minterior_dim)
    end

    if haskey(sp.BCR,"α1")
        gammaBC[Minterior_dim,Mdim] = sp.BCR["α1"]
        gammaBC[Minterior_dim-1,Mdim] = sp.BCR["β1"]
    elseif haskey(sp.BCR,"α2")
        gammaBC[Minterior_dim,Mdim] = sp.BCR["α2"]
        gammaBC[Minterior_dim,Mdim-1] = sp.BCR["β2"]
    elseif sp.BCR == PERIODIC
        gammaBC[1,Mdim-1] = 1.0
        gammaBC[2,Mdim] = 1.0
    end
    return gammaBC
end

"""
    calcPQfactor(sp::SplineParameters, gammaBC::Matrix{Float64}) -> (Matrix{Float64}, AbstractSplineFactor)

Build the variational `(P + Q)` matrix and return its banded LLᵀ Cholesky factorisation
(or a dense Cholesky fallback for the periodic-BC edge case).

Following Ooyama (2002), the spectral fit minimises a penalised least-squares functional:

``J[a] = \\langle u - \\hat{u},\\, u - \\hat{u} \\rangle_P + \\varepsilon_q \\langle a''', a''' \\rangle_Q``

where P contains mass-matrix inner products of basis functions and Q contains inner products
of their third derivatives.  The smoothing weight is:

``\\varepsilon_q = \\left(\\frac{l_q \\cdot \\Delta x}{2\\pi}\\right)^6``

The open-form `(P + Q)` (with BCs folded in via `gammaBC`) is factorised with a sparse
Cholesky decomposition for repeated fast linear solves during [`SAtransform`](@ref).

# Arguments
- `sp::SplineParameters`: Spline parameters (domain, cells, filter length `l_q`)
- `gammaBC::Matrix{Float64}`: Boundary-condition projection matrix from [`calcGammaBC`](@ref)

# Returns
- `(pq::Matrix{Float64}, pqFactor::AbstractSplineFactor)`: Full `(P + Q)` matrix and its Cholesky factor
"""
function calcPQfactor(sp::SplineParameters, gammaBC::AbstractMatrix{real})
    # One-time construction: materialise a dense view of Γ for the BC fold below.
    # Apply hot path uses the structured GammaBC and never goes through this path.
    gammaBC_dense = gammaBC isa Matrix{real} ? gammaBC : Matrix{real}(gammaBC)
    qpts, qwts = _quadrature_rule(sp.mubar, sp.quadrature)
    eps_q = ((sp.l_q*sp.DX)/(2*π))^6
    Mdim = sp.num_cells + 3

    # Create the P and Q matrices
    P = zeros(real, Mdim, Mdim)
    Q = zeros(real, Mdim, Mdim)

    for mi1 = 1:Mdim
        for mi2 = 1:Mdim
            if abs(mi1 - mi2) > 3
                continue
            end
            m1 = mi1 - 2
            m2 = mi2 - 2
            for mc = 0:(sp.num_cells-1)
                if (mc < (m1 - 2)) || (mc > (m1 + 1))
                    continue
                end
                if (mc < (m2 - 2)) || (mc > (m2 + 1))
                    continue
                end
                for mu = 1:sp.mubar
                    i = mu + (sp.mubar * mc)
                    x = sp.xmin + mc * sp.DX + qpts[mu] * sp.DX
                    pm1 = basis(sp, m1, x, 0)
                    qm1 = basis(sp, m1, x, 3)
                    pm2 = basis(sp, m2, x, 0)
                    qm2 = basis(sp, m2, x, 3)
                    wq = _wq(sp, qwts[mu], x)
                    P[mi1,mi2] += wq * pm1 * pm2
                    Q[mi1,mi2] += wq * eps_q * qm1 * qm2
                end
            end
        end
    end

    # Fold in the BCs to get open form
    PQ = Symmetric(P + Q)
    PQopen = Symmetric((gammaBC_dense * P * gammaBC_dense') + (gammaBC_dense * Q * gammaBC_dense'))
    # Cubic B-splines have fixed half-bandwidth 3 in (P+Q), preserved by all
    # non-periodic BC reductions in calcGammaBC. The PERIODIC case introduces
    # corner wraparound (γ row 1 → col Mdim-1, etc.) that breaks the band
    # structure, so we fall back to a dense Cholesky for that edge case only.
    is_periodic = (sp.BCL == PERIODIC) || (sp.BCR == PERIODIC)
    PQfactor = is_periodic ? cholesky_dense_factor(PQopen) : cholesky_banded3(PQopen)
    return PQ, PQfactor
end

"""
    calcP1factor(sp::SplineParameters, gammaBC::Matrix{Float64}) -> (Matrix{Float64}, AbstractSplineFactor)

Build the integral variational `(P⁽¹⁾ + Q)` matrix and return its banded LLᵀ Cholesky
factorisation (or a dense Cholesky fallback for the periodic-BC edge case).

Follows Ooyama (2002) Eq. 4.24. Like [`calcPQfactor`](@ref), but the P matrix inner products
use the **first derivative** of the basis function rather than the function itself:

``P^{(1)}_{m_1 m_2} = \\sum_{\\text{cells}} \\Delta x \\sum_\\mu w_\\mu \\varphi'_{m_1}(x_\\mu)\\,\\varphi'_{m_2}(x_\\mu)``

The Q (smoothing) matrix is identical to the one in [`calcPQfactor`](@ref).  The factorised
system is used by [`SIIntcoefficients`](@ref) to find spectral coefficients of the
indefinite integral.

# Arguments
- `sp::SplineParameters`: Spline parameters (domain, cells, filter length `l_q`)
- `gammaBC::Matrix{Float64}`: Boundary-condition projection matrix from [`calcGammaBC`](@ref)

# Returns
- `(p1q::Matrix{Float64}, p1qFactor::AbstractSplineFactor)`: Full `(P⁽¹⁾ + Q)` matrix and its Cholesky factor

See also: [`calcPQfactor`](@ref), [`SIIntcoefficients`](@ref)
"""
function calcP1factor(sp::SplineParameters, gammaBC::AbstractMatrix{real})
    gammaBC_dense = gammaBC isa Matrix{real} ? gammaBC : Matrix{real}(gammaBC)
    qpts, qwts = _quadrature_rule(sp.mubar, sp.quadrature)
    eps_q = ((sp.l_q*sp.DX)/(2*π))^6
    Mdim = sp.num_cells + 3

    # Create the P1 matrix (first-derivative inner products) and Q matrix (same as calcPQfactor)
    P1 = zeros(real, Mdim, Mdim)
    Q = zeros(real, Mdim, Mdim)

    for mi1 = 1:Mdim
        for mi2 = 1:Mdim
            if abs(mi1 - mi2) > 3
                continue
            end
            m1 = mi1 - 2
            m2 = mi2 - 2
            for mc = 0:(sp.num_cells-1)
                if (mc < (m1 - 2)) || (mc > (m1 + 1))
                    continue
                end
                if (mc < (m2 - 2)) || (mc > (m2 + 1))
                    continue
                end
                for mu = 1:sp.mubar
                    i = mu + (sp.mubar * mc)
                    x = sp.xmin + mc * sp.DX + qpts[mu] * sp.DX
                    pm1 = basis(sp, m1, x, 1)  # first derivative of basis
                    pm2 = basis(sp, m2, x, 1)  # first derivative of basis
                    qm1 = basis(sp, m1, x, 3)
                    qm2 = basis(sp, m2, x, 3)
                    P1[mi1,mi2] += sp.DX * qwts[mu] * pm1 * pm2
                    Q[mi1,mi2]  += sp.DX * qwts[mu] * eps_q * qm1 * qm2
                end
            end
        end
    end

    # Fold in the BCs to get open form.
    # A small Tikhonov regularization (eps_lambda * I) is added to handle the null space of P1:
    # the constant function lies in null(P1) and null(Q) when BCs impose no constraint
    # (e.g. R0). This null space corresponds to the free constant of integration (C0), which
    # is set by the caller. The regularization does not affect the non-constant modes.
    eps_lambda = 1e-10
    P1Q = Symmetric(P1 + Q)
    P1Qopen_raw = (gammaBC_dense * P1 * gammaBC_dense') + (gammaBC_dense * Q * gammaBC_dense')
    n = size(P1Qopen_raw, 1)
    # Add the Tikhonov regularizer directly into the dense matrix before
    # wrapping as Symmetric — keeps the operation purely dense and preserves
    # the bandwidth-3 structure (the eps_lambda·I sits on the diagonal).
    @inbounds for i in 1:n
        P1Qopen_raw[i, i] += eps_lambda
    end
    P1Qopen = Symmetric(P1Qopen_raw)
    is_periodic = (sp.BCL == PERIODIC) || (sp.BCR == PERIODIC)
    P1Qfactor = is_periodic ? cholesky_dense_factor(P1Qopen) : cholesky_banded3(P1Qopen)
    return P1Q, P1Qfactor
end

"""
    calcMishPoints(sp::SplineParameters) -> Vector{Float64}

Compute the Gaussian quadrature ("mish") point locations.

For each of the `num_cells` cells, three Gauss–Legendre quadrature points are placed
at positions determined by the `sqrt(3/5)` abscissae (5-point rule mapped to each cell).
These are the physical-space locations where field values must be provided for the
spectral transform.

# Arguments
- `sp::SplineParameters`: Spline parameters (domain, cell width)

# Returns
- `Vector{Float64}`: Sorted vector of `num_cells * mubar` (= `num_cells * 3`) mish point
  coordinates in `[xmin, xmax]`

See also: [`Spline1D`](@ref), [`SBtransform`](@ref)
"""
function calcMishPoints(sp::SplineParameters)
    qpts, _ = _quadrature_rule(sp.mubar, sp.quadrature)
    x = zeros(real, sp.mishDim)
    for mc = 0:(sp.num_cells-1)
        for mu = 1:sp.mubar
            i = mu + (sp.mubar * mc)
            x[i] = sp.xmin + mc * sp.DX + qpts[mu] * sp.DX
        end
    end
    return x
end

"""
    Spline1D(sp::SplineParameters) -> Spline1D

Construct a [`Spline1D`](@ref) object from spline parameters.

This constructor pre-computes and caches all objects needed for repeated spectral
transforms:
1. The boundary-condition projection matrix `gammaBC` via [`calcGammaBC`](@ref)
2. The `(P + Q)` matrix and its sparse Cholesky factorisation via [`calcPQfactor`](@ref)
3. The mish point locations via [`calcMishPoints`](@ref)
4. Zero-initialised working buffers `uMish`, `b`, and `a`

Reuse the constructed `Spline1D` object for multiple transforms to amortise the
Choleksy factorisation cost.

# Arguments
- `sp::SplineParameters`: Spline configuration

# Returns
- `Spline1D`: Initialised spline object ready for transform calls

# Example
```julia
sp = CubicBSpline.SplineParameters(
    xmin = 0.0, xmax = 1.0, num_cells = 10,
    BCL = CubicBSpline.R0, BCR = CubicBSpline.R0
)
spline = CubicBSpline.Spline1D(sp)
```

See also: [`SBtransform`](@ref), [`SAtransform`](@ref), [`SItransform`](@ref)
"""
struct _SplineTemplate
    params::SplineParameters
    quadpoints::Vector{real}
    quadweights::Vector{real}
    gammaBC::GammaBC
    pq::Symmetric{Float64, Matrix{Float64}}
    pqFactor::Union{BandedCholesky3, DenseSplineFactor, PointConstrainedFactor}
    p1::Symmetric{Float64, Matrix{Float64}}
    p1Factor::Union{BandedCholesky3, DenseSplineFactor}
    mishPoints::Vector{real}
    _sb_matrix::SparseMatrixCSC{real, int}
    _mish_weights::Union{Nothing, _MishBasisWeights}
end

const _SPLINE_TEMPLATE_CACHE = Dict{SplineParameters, _SplineTemplate}()
const _SPLINE_CACHE_LOCK = ReentrantLock()

function _build_spline_template(sp::SplineParameters)
    _validate_spline_params(sp)
    qpts, qwts = _quadrature_rule(sp.mubar, sp.quadrature)
    gammaBC = GammaBC(sp)
    pq, pqFactor = calcPQfactor(sp, gammaBC)
    p1, p1Factor = calcP1factor(sp, gammaBC)
    mishPoints = calcMishPoints(sp)
    sb_matrix = _build_sb_matrix(sp, qpts, qwts)
    mish_weights = _build_mish_weights(sp, mishPoints)
    return _SplineTemplate(sp, qpts, qwts, gammaBC, pq, pqFactor, p1, p1Factor,
                           mishPoints, sb_matrix, mish_weights)
end

# Tabulate the SI weights at `points` (the template's mish), replaying exactly the node
# search, guard and `basis` calls of the per-point `SItransform(sp, a, points, u, d)`.
# Returns `nothing` if any point would make that path throw (it never does for a mish,
# whose points are interior to every cell), so such a spline keeps the per-point path
# and its error behaviour.
function _build_mish_weights(sp::SplineParameters, points::Vector{real})
    n = length(points)
    first = zeros(Int, n)
    nterm = zeros(Int, n)
    w = zeros(Float64, 4, n, 3)
    try
        for i in 1:n
            x = points[i]
            xm = ceil(int, (x - sp.xmin - (2.0 * sp.DX)) * sp.DXrecip)
            t = 0
            for m = xm:(xm + 3)
                if (m >= -1) && (m <= (sp.num_cells+1))
                    t += 1
                    t == 1 && (first[i] = m + 2)
                    # in-range nodes are consecutive, so node t is coefficient first+t-1
                    @assert m + 2 == first[i] + t - 1
                    for d in 0:2
                        w[t, i, d + 1] = basis(sp, m, x, d)
                    end
                end
            end
            nterm[i] = t
        end
    catch err
        (err isa DomainError || err isa InexactError) || rethrow()
        return nothing
    end
    return _MishBasisWeights(first, nterm, w)
end

function _get_spline_template(sp::SplineParameters)
    sp.zero_mish_left > 0 && return _get_constrained_template(sp)
    lock(_SPLINE_CACHE_LOCK) do
        get!(_SPLINE_TEMPLATE_CACHE, sp) do
            _build_spline_template(sp)
        end
    end
end

function _clear_spline_cache!()
    lock(_SPLINE_CACHE_LOCK) do
        empty!(_SPLINE_TEMPLATE_CACHE)
        empty!(_REVERSED_OPEN_CACHE)
    end
end

# ── Point-constrained splines (`zero_mish_left > 0`) ─────────────────────────────────────────
#
# The constrained spline shares everything with the unconstrained one of the same parameters
# (Γ, the dense `pq` / `p1`, the integration factor, the mish, the SB matrix and the SI
# weights) and differs only in its open-form solve, a `PointConstrainedFactor`. One banded
# factor of the REVERSED open-form matrix per unconstrained parameter set serves every
# constrained spline built on it; it is cached here, beside the template cache.

_without_zero_mish(sp::SplineParameters) = SplineParameters(
    xmin = sp.xmin, xmax = sp.xmax, num_cells = sp.num_cells, mubar = sp.mubar,
    quadrature = sp.quadrature, l_q = sp.l_q, BCL = sp.BCL, BCR = sp.BCR, weight = sp.weight)

# (open-form matrix Γ(P+Q)Γᵀ as a sparse band, banded factor of its index reversal)
const _REVERSED_OPEN_CACHE = Dict{SplineParameters, Tuple{SparseMatrixCSC{Float64,Int}, BandedCholesky3}}()

function _reversed_open_factor(t::_SplineTemplate)
    Γ = sparse(Matrix{real}(t.gammaBC))
    PQ = sparse(Matrix{real}(t.pq))
    A = Γ * PQ * Γ'
    A = (A + A') ./ 2                       # exact symmetry for the factorisation
    n = size(A, 1)
    Arev = Matrix{Float64}(A[n:-1:1, n:-1:1])
    return (A, cholesky_banded3(Symmetric(Arev, :L)))
end

function _get_constrained_template(sp::SplineParameters)
    lock(_SPLINE_CACHE_LOCK) do
        t = get(_SPLINE_TEMPLATE_CACHE, sp, nothing)
        t === nothing || return t
        _validate_spline_params(sp)
        bsp = _without_zero_mish(sp)
        base = _get_spline_template(bsp)           # reentrant lock; not inside a get!
        rev = get(_REVERSED_OPEN_CACHE, bsp, nothing)
        if rev === nothing
            rev = _reversed_open_factor(base)
            _REVERSED_OPEN_CACHE[bsp] = rev
        end
        F = _point_constrained_factor(sp, base.mishPoints, rev[1], rev[2])
        t = _SplineTemplate(sp, base.quadpoints, base.quadweights, base.gammaBC, base.pq, F,
                            base.p1, base.p1Factor, base.mishPoints, base._sb_matrix,
                            base._mish_weights)
        _SPLINE_TEMPLATE_CACHE[sp] = t
        return t
    end
end

# Orthonormal basis of the null space of C (r × q), relative rank tolerance.
function _nullspace_basis(C::AbstractMatrix{Float64})
    q = size(C, 2)
    (q == 0 || size(C, 1) == 0) && return Matrix{Float64}(I, q, q)
    F = svd(C; full = true)
    smax = isempty(F.S) ? 0.0 : maximum(F.S)
    rk = count(σ -> σ > 1e-9 * smax, F.S)
    return Matrix(F.V[:, (rk + 1):q])
end

"""
    _point_constrained_factor(sp, mishPoints, A, Lrev) -> PointConstrainedFactor

Build the constrained solve of `sp` (`sp.zero_mish_left = L > 0`): the fit over the BC space
with the spline zero at mish points `1:L`.

The admissible coefficients are found cell by cell in the full (a-) coefficient space, keeping
an orthonormal basis `B` of the vectors on coefficients `1:c+3` (nodes `-1 … c+1`) that satisfy
the left BC and every constraint in cells `0 … c-1`. Cell `c` adds the coefficient of node
`c+2` (free, or fixed by the right BC's fold once the head reaches it) and its constrained
points, whose rows touch only coefficients `c+1:c+4`. Every point is interior to its cell, so
the new basis function is nonzero there: each cell adds one unknown and at least one
independent constraint, and the null-space dimension `d` never exceeds the left BC's
`3 - rankL ≤ 3`. When the constraints of whole cells remove every degree of freedom (`d = 0`,
e.g. two full cells at `mubar ≥ 3`) the earlier coefficients are EXACTLY zero, which becomes
the zero block `c[1:z]`.
"""
function _point_constrained_factor(sp::SplineParameters, mishPoints::Vector{Float64},
                                   A::SparseMatrixCSC{Float64,Int}, Lrev::BandedCholesky3)
    γ = GammaBC(sp)
    n, rL, rR = γ.Minterior, γ.rankL, γ.rankR
    Mdim = sp.num_cells + 3
    L = sp.zero_mish_left
    cL = cld(L, sp.mubar)                        # cells holding constrained points
    jmax = min(cL + 3, Mdim)                     # last coefficient the head touches
    if _has_ahat(SplineParameters(BCR = sp.BCR)) && jmax >= Mdim - 2
        throw(ArgumentError(
            "zero_mish_left = $L reaches the last three cells, whose coefficients carry the " *
            "inhomogeneous right BC $(sp.BCR); cap the constrained points (for a Fourier " *
            "cylinder, a smaller max_wavenumber) or use a homogeneous BCR"))
    end
    # Initial basis on coefficients 1:3 from the left BC (a = Γᵀc on the first rows).
    B = if γ.leftKind == _GBC_R0
        Matrix{Float64}(I, 3, 3)
    elseif γ.leftKind == _GBC_α1
        [γ.αL γ.βL; 1.0 0.0; 0.0 1.0]
    elseif γ.leftKind == _GBC_α2
        reshape([γ.αL, γ.βL, 1.0], 3, 1)
    else                                         # R3: the three border coefficients are zero
        zeros(Float64, 3, 0)
    end
    if size(B, 2) > 0
        B = Matrix(qr(B).Q)[:, 1:size(B, 2)]
    end
    for c in 0:(cL - 1)
        j = c + 4                                # coefficient (node c + 2) entering in cell c
        q = size(B, 2)
        if j <= Mdim - rR
            Bn = zeros(Float64, j, q + 1)
            Bn[1:(j - 1), 1:q] .= B
            Bn[j, q + 1] = 1.0
        else                                     # fixed by the right BC's fold
            Bn = zeros(Float64, j, q)
            Bn[1:(j - 1), :] .= B
            if γ.rightKind == _GBC_α1            # a_M = αR a_{M-1} + βR a_{M-2}
                Bn[j, :] .= γ.αR .* B[j - 1, :] .+ γ.βR .* B[j - 2, :]
            elseif γ.rightKind == _GBC_α2        # a_{M-1} = βR a_{M-2}, a_M = αR a_{M-2}
                Bn[j, :] .= (j == Mdim - 1 ? γ.βR : γ.αR) .* B[Mdim - 2, :]
            end                                  # R0 never folds; R3: zero rows
        end
        # constrained points of this cell
        g1 = c * sp.mubar + 1
        g2 = min(L, (c + 1) * sp.mubar)
        E = zeros(Float64, g2 - g1 + 1, 4)
        for (r, g) in enumerate(g1:g2), t in 1:4
            E[r, t] = basis(sp, c + t - 2, mishPoints[g], 0)
        end
        N = _nullspace_basis(E * Bn[(c + 1):(c + 4), :])
        B = Bn * N
    end
    d = size(B, 2)
    d <= 3 || error("_point_constrained_factor: null-space dimension $d > 3 (unexpected)")
    # interior (c-) rows of the head: c_i = a_{i + rankL}
    h0 = min(jmax, Mdim - rR) - rL
    Zc = B[(rL + 1):(h0 + rL), :]
    z = 0
    while z < h0 && all(iszero, view(Zc, z + 1, :))
        z += 1
    end
    z = d == 0 ? h0 : z
    nw = h0 - z
    Zw = d == 0 ? zeros(Float64, nw, 0) : Matrix(qr(Zc[(z + 1):h0, :]).Q)[:, 1:d]
    m = n - h0
    mq = min(3, m)
    if d == 0
        return PointConstrainedFactor(n, z, h0, 0, Zw, Lrev, zeros(Float64, 0, mq),
                                      zeros(Float64, 0, 0))
    end
    W = (z + 1):h0
    S = Symmetric(Zw' * (Matrix(A[W, W]) * Zw))
    L21 = zeros(Float64, d, mq)
    if mq > 0
        # coupling rows h0+1 … h0+mq; in the reversed tail they are rev m … m-mq+1
        C = Matrix(A[(h0 + 1):(h0 + mq), W]) * Zw          # mq × d, original order
        Crev = C[mq:-1:1, :]                                # rev m-mq+1 … m
        Lb = zeros(Float64, mq, mq)                         # trailing block of Lt
        for a in 1:mq, b in 1:a
            ia = m - mq + a; ib = m - mq + b
            Lb[a, b] = Lrev.L[1 + ia - ib, ib]
        end
        X = LowerTriangular(Lb) \ Crev                      # mq × d
        L21 .= X'
    end
    Sc = Matrix(S) .- L21 * L21'
    L22 = Matrix(cholesky(Symmetric((Sc + Sc') ./ 2)).L)
    return PointConstrainedFactor(n, z, h0, d, Zw, Lrev, L21, L22)
end

# A constrained spline that SHARES its working buffers (uMish, b, a, ahat and the solve
# scratch) with `owner`, the unconstrained spline of the same parameters. The radial fits of
# a Fourier cylinder are done one wavenumber at a time on one spline per (part, variable), so
# the per-wavenumber constrained splines can reuse that spline's buffers and cost only their
# factor. Never use two buffer-sharing splines concurrently.
function _Spline1D_sharing_buffers(sp::SplineParameters, owner::Spline1D)
    _without_zero_mish(sp) == _without_zero_mish(owner.params) || throw(ArgumentError(
        "_Spline1D_sharing_buffers: parameters differ beyond zero_mish_left"))
    t = _get_spline_template(sp)
    return Spline1D(t.params, t.quadpoints, t.quadweights, t.gammaBC,
                    t.pq, t.pqFactor, t.p1, t.p1Factor, t.mishPoints,
                    owner.uMish, owner.b, owner.a, owner.ahat,
                    owner._scratch_btilde, owner._scratch_Min, owner._scratch_Mout,
                    owner._scratch_bx, t._sb_matrix,
                    real[], real[], Ref(zero(real)),
                    t._mish_weights, _has_ahat(t.params))
end

function _spline_cache_size()
    lock(_SPLINE_CACHE_LOCK) do
        length(_SPLINE_TEMPLATE_CACHE)
    end
end

function Spline1D(sp::SplineParameters; lower::Union{Nothing,AbstractVector} = nothing)
    t = _get_spline_template(sp)
    Minterior = size(t.gammaBC, 1)
    spline = Spline1D(t.params, t.quadpoints, t.quadweights, t.gammaBC,
                      t.pq, t.pqFactor, t.p1, t.p1Factor, t.mishPoints,
                      zeros(real, sp.mishDim),
                      zeros(real, sp.bDim),
                      zeros(real, sp.bDim),
                      zeros(real, sp.bDim),
                      zeros(real, sp.bDim),
                      zeros(real, Minterior),
                      zeros(real, Minterior),
                      zeros(real, sp.bDim),
                      t._sb_matrix,
                      real[], real[], Ref(zero(real)),
                      t._mish_weights, _has_ahat(t.params))
    lower === nothing || set_lower_bound!(spline, lower)
    return spline
end

# Build the sparse projection matrix M such that b = M * uMish for SBtransform.
# Mirrors the loop structure of SBtransform: for each row mi (basis index m=mi-2),
# walk the at-most-4 cells whose support overlaps and accumulate
#   M[mi, mu + mubar*mc] = DX * qwts[mu] * basis(sp, m, x_{mc,mu}, 0)
function _build_sb_matrix(sp::SplineParameters, qpts::Vector{real}, qwts::Vector{real})
    Mdim    = sp.num_cells + 3
    mishDim = sp.num_cells * sp.mubar
    # Estimated nnz: each row has at most 4*mubar entries
    rows = Int64[]
    cols = Int64[]
    vals = Float64[]
    sizehint!(rows, 4 * sp.mubar * Mdim)
    sizehint!(cols, 4 * sp.mubar * Mdim)
    sizehint!(vals, 4 * sp.mubar * Mdim)
    for mi in 1:Mdim
        m = mi - 2
        for mc in 0:(sp.num_cells - 1)
            if (mc < (m - 2)) || (mc > (m + 1))
                continue
            end
            for mu in 1:sp.mubar
                i  = mu + (sp.mubar * mc)
                x  = sp.xmin + mc * sp.DX + qpts[mu] * sp.DX
                bm = basis(sp, m, x, 0)
                v  = _wq(sp, qwts[mu], x) * bm
                if v != 0.0
                    push!(rows, mi)
                    push!(cols, i)
                    push!(vals, v)
                end
            end
        end
    end
    return sparse(rows, cols, vals, Mdim, mishDim)
end

"""
    setMishValues(spline::Spline1D, uMish::Vector{Float64})

Copy physical field values into the spline's internal mish buffer.

Convenience wrapper that performs `spline.uMish .= uMish`.  Use before calling
`SBtransform!(spline)` when you prefer the in-place workflow.

# Arguments
- `spline::Spline1D`: Target spline object
- `uMish::Vector{Float64}`: Field values at the mish points (length `num_cells * 3`)

See also: [`SBtransform`](@ref)
"""
function setMishValues(spline::Spline1D, uMish::Vector{real})
    spline.uMish .= uMish
end

"""
    SBtransform(sp::SplineParameters, uMish::Vector{Float64}) -> Vector{Float64}
    SBtransform(spline::Spline1D,      uMish::Vector{Float64}) -> Vector{Float64}
    SBtransform!(spline::Spline1D)

Compute the **SB transform**: project physical field values at the mish points onto the
cubic B-spline basis to obtain the B-vector ``b_m = \\langle \\varphi_m,\\, u \\rangle``.

``b_m = \\sum_{\\text{cells}} \\Delta x \\sum_{\\mu} w_\\mu \\,\\varphi_m(x_\\mu)\\, u(x_\\mu)``

This is the first step of the two-step physical→spectral transform.  The full transform
continues with [`SAtransform`](@ref).

# Arguments  
- `sp` / `spline`: Spline parameters or a constructed `Spline1D`
- `uMish::Vector{Float64}`: Field values at the `num_cells * 3` mish points

# Returns
- `Vector{Float64}`: B-vector of length `num_cells + 3` (allocating versions)
- The in-place `SBtransform!` stores the result in `spline.b`

# Notes
- The boundary folds (gammaBC) are **not** applied here; they are applied inside
  [`SAtransform`](@ref).

See also: [`SAtransform`](@ref), [`SBxtransform`](@ref)
"""
function SBtransform(sp::SplineParameters, uMish::Vector{real})
    qpts, qwts = _quadrature_rule(sp.mubar, sp.quadrature)
    Mdim = sp.num_cells + 3
    b = zeros(real,Mdim)

    for mi = 1:Mdim
        m = mi - 2
        for mc = 0:(sp.num_cells-1)
            if (mc < (m - 2)) || (mc > (m + 1))
                continue
            end
            for mu = 1:sp.mubar
                i = mu + (sp.mubar * mc)
                x = sp.xmin + mc * sp.DX + qpts[mu] * sp.DX
                bm = basis(sp, m, x, 0)
                b[mi] += _wq(sp, qwts[mu], x) * bm * uMish[i]
            end
        end
    end

    # Don't border fold it here, only in SA
    return b
end

function SBtransform(spline::Spline1D, uMish::Vector{real})

    b = SBtransform(spline.params,uMish)
    return b
end

function SBtransform!(spline::Spline1D)
    # Single sparse matvec using the precomputed projection matrix.
    mul!(spline.b, spline._sb_matrix, spline.uMish)
    return spline.b
end

"""
    SBxtransform(sp::SplineParameters, uMish::Vector{Float64}, BCL::Float64, BCR::Float64) -> Vector{Float64}
    SBxtransform(spline::Spline1D,      uMish::Vector{Float64}, BCL::Float64, BCR::Float64) -> Vector{Float64}

Compute the **SBx transform**: B-vector of the derivative ``f'`` via integration by parts.

``b_m = \\bigl[\\varphi_m \\cdot f\\bigr]_{x_0}^{x_0'} - \\int \\varphi'_m(x)\\, f(x)\\, dx``

# Arguments
- `sp` / `spline`: Spline parameters or a constructed `Spline1D`
- `uMish::Vector{Float64}`: Field values at the `num_cells * 3` mish points
- `BCL::Float64`: Value of `f` at the left boundary `xmin` (not a boundary condition constant)
- `BCR::Float64`: Value of `f` at the right boundary `xmax`

# Returns
- `Vector{Float64}`: B-vector for `f'`, of length `num_cells + 3`

See also: [`SBtransform`](@ref), [`SAtransform`](@ref)
"""
function SBxtransform(sp::SplineParameters, uMish::Vector{real}, BCL::real, BCR::real)
    qpts, qwts = _quadrature_rule(sp.mubar, sp.quadrature)
    Mdim = sp.num_cells + 3
    b = zeros(real, Mdim)

    for mi = 1:Mdim
        m = mi - 2
        for mc = 0:(sp.num_cells-1)
            if (mc < (m - 2)) || (mc > (m + 1))
                continue
            end
            for mu = 1:sp.mubar
                i = mu + (sp.mubar * mc)
                x = sp.xmin + mc * sp.DX + qpts[mu] * sp.DX
                bm = basis(sp, m, x, 1)
                b[mi] += sp.DX * qwts[mu] * bm * uMish[i]
            end
        end
        bl = basis(sp, m, sp.xmin, 0) * BCL
        br = basis(sp, m, sp.xmax, 0) * BCR
        b[mi] = br - bl - b[mi]
    end

    return b
end

function SBxtransform(spline::Spline1D, uMish::Vector{real}, BCL::real, BCR::real)

    bx = SBxtransform(spline.params, uMish, BCL, BCR)
    return bx
end

"""
    SBxtransform!(spline::Spline1D, uMish_input::AbstractVector, BCL::Real, BCR::Real)
        -> Vector{Float64}

In-place forward Bx transform. Writes the B¹ vector (length `bDim`) into the
spline's `_scratch_bx` buffer using the cached `quadpoints`/`quadweights` and
returns it. Allocation-free; intended for the [`SIIntcoefficients`](@ref) hot path.

The boundary terms `BCL`, `BCR` are typically zero for the indefinite-integral
solve; non-zero values implement inhomogeneous integration boundary data.

See also: [`SBxtransform`](@ref), [`SIIntcoefficients`](@ref)
"""
function SBxtransform!(spline::Spline1D, uMish_input::AbstractVector,
                       BCL::Real, BCR::Real)
    sp   = spline.params
    qpts = spline.quadpoints
    qwts = spline.quadweights
    Mdim = sp.num_cells + 3
    bx   = spline._scratch_bx
    fill!(bx, 0.0)

    @inbounds for mi = 1:Mdim
        m = mi - 2
        for mc = 0:(sp.num_cells - 1)
            if (mc < (m - 2)) || (mc > (m + 1))
                continue
            end
            for mu = 1:sp.mubar
                i  = mu + (sp.mubar * mc)
                x  = sp.xmin + mc * sp.DX + qpts[mu] * sp.DX
                bm = basis(sp, m, x, 1)
                bx[mi] += sp.DX * qwts[mu] * bm * uMish_input[i]
            end
        end
        bl = basis(sp, m, sp.xmin, 0) * BCL
        br = basis(sp, m, sp.xmax, 0) * BCR
        bx[mi] = br - bl - bx[mi]
    end
    return bx
end

"""
    SIIntcoefficients(sp::SplineParameters, gammaBC::Matrix{Float64}, p1Factor, uMish::Vector{Float64}) -> Vector{Float64}
    SIIntcoefficients(spline::Spline1D, uMish::Vector{Float64}) -> Vector{Float64}

Compute the **integral spectral coefficients** of the indefinite integral of `uMish`.

Follows Ooyama (2002) Eqs. 4.23–4.25.  Builds the right-hand side vector
``r_m = \\int \\varphi'_m(x)\\, f(x)\\,dx`` via quadrature, then solves the variational
system using the pre-factored ``(P^{(1)} + Q)`` matrix:

``\\hat{a}^{\\text{int}} = \\Gamma^T \\Bigl[(\\Gamma\\,(P^{(1)}+Q)\\,\\Gamma^T)^{-1}\\,\\Gamma\\, r\\Bigr]``

where ``P^{(1)}_{m_1 m_2} = \\int \\varphi'_{m_1}\\varphi'_{m_2}\\,dx``.

Note: ``r_m = -\\text{SBxtransform}(f, 0, 0)`` — the raw derivative-basis inner product without
boundary correction.  Boundary values of ``f`` are not required; the constant of integration
is applied separately via `C0` in [`SIInttransform`](@ref).

# Variants
- `SIIntcoefficients(sp, gammaBC, p1Factor, uMish)` — lowest-level; all components explicit
- `SIIntcoefficients(spline, uMish)` — convenience form using cached `spline` internals

# Arguments
- `sp` / `spline`: Spline parameters or a constructed `Spline1D`
- `uMish::Vector{Float64}`: Field values at the mish points (the function to be integrated)

# Returns
- `Vector{Float64}`: Spectral coefficient vector `aInt` of length `num_cells + 3`

See also: [`SIInttransform`](@ref), [`SBxtransform`](@ref), [`calcP1factor`](@ref)
"""
function SIIntcoefficients(sp::SplineParameters, gammaBC::AbstractMatrix{real}, p1Factor, uMish::Vector{real})
    # RHS = ∫ φ'_m f dx = -SBxtransform(f, 0, 0)
    bx = SBxtransform(sp, uMish, 0.0, 0.0)
    aInt = gammaBC' * (p1Factor \ (gammaBC * (-bx)))
    return aInt
end

"""
    SIIntcoefficients!(spline::Spline1D, uMish_input::AbstractVector) -> spline.a

In-place form of [`SIIntcoefficients`](@ref). Writes the integral A-coefficients
into `spline.a` (clobbering any prior contents) using `_scratch_bx`,
`_scratch_Min`, and `_scratch_Mout`. Allocation-free.

Like `SAtransform!`, this overwrites `spline.a`.
"""
function SIIntcoefficients!(spline::Spline1D, uMish_input::AbstractVector)
    # RHS = ∫ φ'_m f dx = -SBxtransform(f, 0, 0); negate in place.
    SBxtransform!(spline, uMish_input, 0.0, 0.0)
    bx = spline._scratch_bx
    @. bx = -bx
    γ = spline.gammaBC
    mul!(spline._scratch_Min, γ, bx)
    ldiv!(spline._scratch_Mout, spline.p1Factor, spline._scratch_Min)
    mul!(spline.a, γ', spline._scratch_Mout)
    return spline.a
end

function SIIntcoefficients(spline::Spline1D, uMish::Vector{real})
    SIIntcoefficients!(spline, uMish)
    return copy(spline.a)
end

"""
    SIInttransform(sp::SplineParameters, gammaBC::Matrix{Float64}, p1Factor, uMish::Vector{Float64}, C0::Float64 = 0.0) -> Vector{Float64}
    SIInttransform(spline::Spline1D, uMish::Vector{Float64}, C0::Float64 = 0.0) -> Vector{Float64}

Compute the **indefinite integral** of the B-spline expansion in physical space.

Applies [`SIIntcoefficients`](@ref) (Ooyama 2002, Eqs. 4.23–4.25) to obtain the spectral
coefficients of the antiderivative, then evaluates the expansion at the mish points via
[`SItransform`](@ref).  The optional constant of integration `C0` is added uniformly to
every physical output value.

# Variants
- `SIInttransform(sp, gammaBC, p1Factor, uMish, C0)` — lowest-level call; all components explicit
- `SIInttransform(spline, uMish, C0)` — convenience form using cached `spline` internals

# Arguments
- `sp` / `spline`: Spline parameters or a constructed `Spline1D`
- `uMish::Vector{Float64}`: Field values at the mish points (the function to be integrated)
- `C0::Float64`: Constant of integration (default `0.0`); added uniformly to the output

# Returns
- `Vector{Float64}`: Integral field values of length `num_cells * 3` at the mish points

See also: [`SIIntcoefficients`](@ref), [`SItransform`](@ref), [`SIxtransform`](@ref)
"""
function SIInttransform(sp::SplineParameters, gammaBC::AbstractMatrix{real}, p1Factor, uMish::Vector{real}, C0::real = 0.0)
    aInt = SIIntcoefficients(sp, gammaBC, p1Factor, uMish)
    uInt = SItransform(sp, aInt)
    return uInt .+ C0
end

"""
    SIInttransform!(spline::Spline1D, uMish_input::AbstractVector,
                    uInt::AbstractVector, C0::Real = 0.0) -> uInt

In-place form of [`SIInttransform`](@ref). Computes the indefinite integral
of `uMish_input` and writes the physical-space result into the user-provided
`uInt` buffer (length `mishDim`). Allocation-free; clobbers `spline.a`.
"""
function SIInttransform!(spline::Spline1D, uMish_input::AbstractVector,
                         uInt::AbstractVector, C0::Real = 0.0)
    SIIntcoefficients!(spline, uMish_input)
    _si_mish!(spline, uInt, 0)
    @. uInt += C0
    return uInt
end

function SIInttransform(spline::Spline1D, uMish::Vector{real}, C0::real = 0.0)
    uInt = zeros(real, spline.params.mishDim)
    SIInttransform!(spline, uMish, uInt, C0)
    return uInt
end

"""
    SAtransform(sp::SplineParameters, gammaBC::Matrix{Float64}, pqFactor, b::Vector{Float64}) -> Vector{Float64}
    SAtransform(spline::Spline1D, b::AbstractVector) -> Vector{Float64}
    SAtransform!(spline::Spline1D)
    SAtransform(spline::Spline1D, b::Vector{Float64}, ahat::Vector{Float64}) -> Vector{Float64}

Compute the **SA transform**: convert a B-vector to spectral A-coefficients by solving
the variational system with boundary conditions.

``a = \\Gamma^T \\bigl[(\\Gamma (P+Q) \\Gamma^T)^{-1}\\, \\Gamma\\, b\\bigr]``

where ``\\Gamma`` is the boundary-condition projection matrix and `(P+Q)` is the
pre-computed (and pre-factored) variational matrix.

# Variants
- `SAtransform(sp, gammaBC, pqFactor, b)` — lowest-level call with all components explicit
- `SAtransform(spline, b)` — allocates and returns `a` using the cached spline internals
- `SAtransform!(spline)` — in-place; reads `spline.b`, writes `spline.a`
- `SAtransform(spline, b, ahat)` — inhomogeneous/incremental form; `ahat` is a background
  coefficient vector that carries inhomogeneous boundary values

# Returns
- `Vector{Float64}`: Spectral coefficient vector `a` of length `num_cells + 3`
  (allocating variants); the in-place `SAtransform!` stores in `spline.a`

See also: [`SBtransform`](@ref), [`SItransform`](@ref)
"""
function SAtransform(sp::SplineParameters, gammaBC::AbstractMatrix{Float64}, pqFactor, b::Vector{real})
    a = gammaBC' * (pqFactor \ (gammaBC * b))
    return a
end

function SAtransform(spline::Spline1D, b::AbstractVector)

    # R3X (inhomogeneous rank-3) splines carry coupled border coefficients in
    # spline.ahat; honor them exactly as the in-place SAtransform! does. The
    # tiled b→a path (3-arg splineTransform!) relies on this so that patch
    # splines coupled to a nest neighbor reconstruct with the donated border.
    if _has_ahat(spline)
        btilde = spline.gammaBC * (b .- (spline.pq * spline.ahat))
        return (spline.gammaBC' * (spline.pqFactor \ btilde)) .+ spline.ahat
    end
    a = spline.gammaBC' * (spline.pqFactor \ (spline.gammaBC * b))
    return a
end

"""
    _has_ahat(sp::SplineParameters) -> Bool

Return `true` if either boundary condition is inhomogeneous, i.e. carries its
boundary data in the background coefficient vector `ahat` rather than in the
basis: R3X (rank-3, [`set_ahat_r3x!`](@ref)) or R1T1X (rank-1 Neumann,
[`set_ahat_neumann!`](@ref)).
"""
_has_ahat(sp::SplineParameters) =
    haskey(sp.BCL, "R3X") || haskey(sp.BCR, "R3X") ||
    haskey(sp.BCL, "X1")  || haskey(sp.BCR, "X1")

# The same answer for a constructed spline, without the per-call Dict lookups (four `haskey`
# on abstractly typed Dicts were ~19% of an SAtransform!).
@inline _has_ahat(spline::Spline1D) = spline._ahat_bc

function SAtransform!(spline::Spline1D)
    # In-place SA transform: writes spline.a from spline.b (and spline.ahat for R3X).
    # Uses pre-allocated scratch buffers and `mul!`/`ldiv!` for fully in-place ops.
    # CHOLMOD's 3-arg `ldiv!(x, F, b)` writes the solve result without allocating.
    #
    #   Non-R3X path:    a = γ' (PQ \ (γ b))
    #   R3X path:        a = γ' (PQ \ (γ (b - pq·ahat))) + ahat
    γ = spline.gammaBC
    if _has_ahat(spline)
        # _scratch_btilde = b - pq·ahat   (bDim-length)
        mul!(spline._scratch_btilde, spline.pq, spline.ahat)
        @. spline._scratch_btilde = spline.b - spline._scratch_btilde
        # _scratch_Min = γ * _scratch_btilde   (Minterior-length)
        mul!(spline._scratch_Min, γ, spline._scratch_btilde)
        # _scratch_Mout = pqFactor \ _scratch_Min   (in-place CHOLMOD solve)
        ldiv!(spline._scratch_Mout, spline.pqFactor, spline._scratch_Min)
        # spline.a = γ' * _scratch_Mout + ahat
        mul!(spline.a, γ', spline._scratch_Mout)
        @. spline.a += spline.ahat
    else
        # _scratch_Min = γ * spline.b
        mul!(spline._scratch_Min, γ, spline.b)
        # _scratch_Mout = pqFactor \ _scratch_Min   (in-place CHOLMOD solve)
        ldiv!(spline._scratch_Mout, spline.pqFactor, spline._scratch_Min)
        # spline.a = γ' * _scratch_Mout
        mul!(spline.a, γ', spline._scratch_Mout)
    end
    return spline.a
end

# ── Positivity-constrained SA solve ───────────────────────────────────────────
#
# Cubic B-splines are non-negative and partition unity:
#
#     f(x) = Σᵢ aᵢ Bᵢ(x),   Bᵢ ≥ 0,   Σᵢ Bᵢ ≡ 1     ⟹     aᵢ ≥ Lᵢ ∀i  ⟹  f(x) ≥ min Lᵢ
#
# so a pointwise lower bound on the reconstructed field follows from a LINEAR box constraint
# on the coefficients. The mass is likewise linear, ∫f = Σᵢ aᵢ wᵢ with wᵢ = ∫Bᵢ, so a clip
# plus a proportional shrink of the surplus enforces the bound while conserving mass exactly.
#
# WHY THIS LIVES IN THE FIT and not on the reconstructed field: the projection is idempotent,
# so a deficit that reaches the state is never removed and the next step deposits another one
# on top. Constraining the coefficients makes an admissible state a FIXED POINT of the refit,
# which is what breaks that accumulation. See
# Scythe.jl/reference/FINDINGS_NEGATIVE_WATER_ATTRIBUTION.md (CORRECTION section).
#
# ── MULTI-DIMENSIONAL DESIGN (read before extending to a new geometry) ───────────────────
#
# A tensor-product inverse transform collapses one direction at a time, each leg turning one
# spectral index into physical values. Two rules follow, and together they are the whole
# design:
#
#   RULE 1 (sufficiency) — bounding the LAST leg guarantees the reconstructed field is above
#   the bound at every point the model ever evaluates. By the time the last leg runs, every
#   earlier direction has already been collapsed to a physical coordinate, so the convex-hull
#   property in that one remaining direction covers the whole field.
#
#   RULE 2 (feasibility) — bounding the EARLIER legs is what keeps the last leg solvable.
#   A leg can only be fixed conservatively if the quantity it represents has non-negative
#   total mass; there is no non-negative spline with negative mass. Bounding leg n-1 supplies
#   exactly that guarantee for leg n, because Σₘ bₘ = ∫u (partition of unity) and
#   Σₘ aₘ wₘ = ∫u (the fit preserves the integral — the l_q penalty contributes nothing since
#   Σₘ φₘ ≡ 1 has zero third derivative). So `b ≥ 0` componentwise ⟹ the next leg's column
#   mass is ≥ 0 ⟹ it never hits the infeasible branch. Skip an early leg and the deficit it
#   would have paid locally has to be paid by the last leg instead, out of a donor pool that
#   may be empty — which is precisely how `bound_shortfall` becomes nonzero.
#
# WHAT AN INTERMEDIATE LEG REPRESENTS. Only the last leg fits the field itself. Leg n fits the
# remaining directions' B-coefficients, i.e. inner products ⟨φₘ, u⟩. Because the basis is
# non-negative, `u ≥ c` maps to `⟨φₘ, u⟩ ≥ c·wₘ` — so a bound of ZERO carries through every
# leg unchanged, while a nonzero physical bound picks up that direction's basis integral, and
# a bound that varies along a not-yet-collapsed direction becomes that direction's B-coefficient
# of the bounding profile. Get this wrong and the constraint is silently the wrong one.
#
# NON-SPLINE DIRECTIONS (Fourier, Chebyshev). There is no convex-hull property — the basis
# functions change sign — so no box constraint on their coefficients can express positivity.
#   * If such a leg is LAST, Rule 1 does not apply and this machinery cannot make the field
#     non-negative; the direction needs a conservative clip in PHYSICAL space instead, using
#     that direction's quadrature weights (uniform for Fourier).
#   * If it is INTERMEDIATE (the Fourier ring in RLR/SLR, where the leg order is
#     radial spline → Fourier ring → vertical spline), it can inject negatives that only the
#     last leg can repair, so Rule 2 is weakened and some shortfall is expected. An
#     untruncated Fourier transform is interpolatory and rings not at all; only
#     `max_wavenumber` truncation generates the deficit.
# A fully spline geometry (RiRk, RR, RRR) has neither problem: bound every leg and both rules
# hold exactly.

"""
    basis_integrals(spline) -> Vector{Float64}

Exact integrals `wᵢ = ∫Bᵢ dx` of every basis function over the spline's domain (`∫Bᵢ x dx`
under `weight = :radial`, the cylindrical mass weights, so the limiter conserves `∫f r dr`).

Read straight off the SB projection matrix: `_sb_matrix[i, j] = DX·qw·Bᵢ(xⱼ)`, so the row sum
is the Gauss quadrature of `Bᵢ` on the mish — exact, because Gauss with `mubar ≥ 2` integrates
a cubic exactly. All entries are strictly positive, which the conservative redistribution in
`_apply_lower_bound!` relies on.
"""
basis_integrals(spline::Spline1D) = vec(sum(spline._sb_matrix, dims = 2))

# A boundary condition is bound-safe when Γᵀ maps free coefficients to slaved ones by COPYING
# (so a box constraint in free space implies the box constraint on every coefficient):
#   R0        — no slaved coefficients at all, Γ is the identity block
#   R1T1/α1   — the Neumann mirror a[1] = a[3], a[end] = a[end-2] (α = 0, β = 1)
# Dirichlet-like (α1 with α = -4, β = -1), rank-2, R3/R3X and periodic all form slaved
# coefficients from signed COMBINATIONS, for which no box constraint in free space suffices.
# R3X additionally pins the border trio to `ahat`, which a child patch does not own.
_bound_safe_side(kind::Int8, α::Float64, β::Float64) =
    kind == _GBC_R0 || (kind == _GBC_α1 && α == 0.0 && β == 1.0)

_bound_safe(γ::GammaBC) = _bound_safe_side(γ.leftKind, γ.αL, γ.βL) &&
                          _bound_safe_side(γ.rightKind, γ.αR, γ.βR)

"""
    set_lower_bound!(spline, L) -> spline

Install a per-coefficient lower bound `L` (length `bDim`) for [`SAtransform_bounded!`](@ref),
and precompute the basis integrals the conservative solve needs.

`L` is in coefficient space. For a variable carried as a total (`ρ_r`) it is `zeros(bDim)`; for
one carried as a perturbation from a reference (`ρ_c`, `ρ_d`, `ρ_t`) it is `-ā`, the negated
reference coefficients — use [`set_lower_bound_from_profile!`](@ref) to build that from a
profile sampled on the mish.

Throws for boundary conditions where a box constraint on the free coefficients does not imply
the bound on the slaved ones (Dirichlet, rank-2, R3/R3X, periodic) — see `_bound_safe`.
"""
function set_lower_bound!(spline::Spline1D, L::AbstractVector)
    bDim = spline.params.bDim
    length(L) == bDim ||
        throw(DimensionMismatch("lower bound has length $(length(L)), expected bDim = $bDim"))
    spline.params.zero_mish_left == 0 ||
        error("positivity bound is not supported on a point-constrained spline (zero_mish_left > 0)")
    _bound_safe(spline.gammaBC) ||
        error("positivity bound is not supported for BCL = $(spline.params.BCL), " *
              "BCR = $(spline.params.BCR): the boundary condition forms slaved coefficients " *
              "from signed combinations of the free ones, so a box constraint in free space " *
              "does not imply the bound on the reconstruction. Supported: R0 (NaturalBC) and " *
              "R1T1 (NeumannBC).")
    resize!(spline.lower, bDim)
    copyto!(spline.lower, L)
    resize!(spline.ibwt, bDim)
    copyto!(spline.ibwt, basis_integrals(spline))
    return spline
end

"""
    set_lower_bound_from_profile!(spline, u_ref) -> spline

Install the lower bound implied by a physical reference profile `u_ref` sampled at the mish
points, for a variable carried as a perturbation from it (`a ≥ -ā`).

Uses the SUPPORT-MINIMUM rule: coefficient `i` influences `f` only on the cells its basis
function covers, and `f(x) ≥ min` of the coefficients whose support contains `x`, so requiring

    L[i] = -min(u_ref over the cells that Bᵢ covers)

is sufficient for `f + u_ref ≥ 0` everywhere. It is slightly conservative where `u_ref` varies
within a basis function's 4-cell support, which is the safe direction.
"""
function set_lower_bound_from_profile!(spline::Spline1D, u_ref::AbstractVector)
    sp = spline.params
    length(u_ref) == sp.mishDim ||
        throw(DimensionMismatch("reference profile has length $(length(u_ref)), " *
                                "expected mishDim = $(sp.mishDim)"))
    L = zeros(real, sp.bDim)
    @inbounds for mi in 1:sp.bDim
        m = mi - 2                                   # basis index; support is cells m-2 … m+1
        lo_cell = max(0, m - 2)
        hi_cell = min(sp.num_cells - 1, m + 1)
        umin = Inf
        for mc in lo_cell:hi_cell, j in (sp.mubar * mc + 1):(sp.mubar * (mc + 1))
            umin = min(umin, u_ref[j])
        end
        L[mi] = isfinite(umin) ? -umin : 0.0
    end
    return set_lower_bound!(spline, L)
end

"""Remove the positivity bound, restoring the ordinary unconstrained solve."""
function clear_lower_bound!(spline::Spline1D)
    empty!(spline.lower)
    empty!(spline.ibwt)
    return spline
end

"""
    bound_shortfall(spline) -> Float64

Accumulated mass the constrained solve could not place conservatively, because the column's
total mass was below the minimum an admissible field can carry (`θ > 1` in
`_apply_lower_bound!`). Nonzero means the limiter has created mass; it should stay at
or near zero for a physically sensible bound.
"""
bound_shortfall(spline::Spline1D) = spline._bound_shortfall[]

"""
    _apply_lower_bound!(spline) -> spline.a

Enforce `a ≥ lower` while preserving `Σᵢ aᵢ wᵢ` exactly. Single pass, no iteration.

Works in FREE (interior) space `y`, where `a = Γᵀy (+ ahat)`: the mass functional there is
`w_eff = Γw` and the box bound is `Ly`, the tightest of the bounds on the coefficients each
`y` entry feeds. Then, with `D` the mass the clip must add and `H` the surplus available,

    clip violators to the bound;  θ = D/H;  surplus ← (1-θ)·surplus

removes exactly `θ·H = D`, so the round-off is one ulp of the column mass. Feasibility after
the shrink is immediate (`Ly + (1-θ)(y-Ly) ≥ Ly` for `θ ≤ 1`), so there is nothing to iterate.
`θ > 1` is infeasible by construction rather than by algorithm failure — the column is set to
its minimum-mass admissible state and the deficit is added to `_bound_shortfall`.
"""
function _apply_lower_bound!(spline::Spline1D)
    # `_scratch_Mout` already holds the unconstrained interior solution y.
    _bound_free_space!(spline, spline._scratch_Mout)
    mul!(spline.a, spline.gammaBC', spline._scratch_Mout)
    _has_ahat(spline) && (@. spline.a += spline.ahat)
    return spline.a
end

"""
    _apply_lower_bound_to!(spline, a) -> a

The same limiter applied to an EXTERNALLY held coefficient vector, for the allocating
`SAtransform(spline, b)` path that `splineTransform!` uses on the i-leg.

The free-space vector is recovered from `a` by the base shift `y[i] = a[i + rankL]`, which is
exact for every bound-safe Γ (R0 and the R1T1 mirror both leave the interior block an
identity), so this is the same computation as [`_apply_lower_bound!`](@ref) without needing the
solve's scratch to still be live.
"""
function _apply_lower_bound_to!(spline::Spline1D, a::AbstractVector)
    γ = spline.gammaBC
    y = spline._scratch_Mout
    @inbounds for i in 1:γ.Minterior
        y[i] = a[i + γ.rankL] - (_has_ahat(spline) ? spline.ahat[i + γ.rankL] : 0.0)
    end
    _bound_free_space!(spline, y) || return a
    mul!(a, γ', y)
    _has_ahat(spline) && (@. a += spline.ahat)
    return a
end

"""
    _bound_free_space!(spline, y) -> Bool

Clip-and-shrink `y` in place; returns `true` if anything was changed. Shared core of
[`_apply_lower_bound!`](@ref) and [`_apply_lower_bound_to!`](@ref).
"""
function _bound_free_space!(spline::Spline1D, y::AbstractVector)
    γ = spline.gammaBC
    L = spline.lower
    rankL = γ.rankL
    Min = γ.Minterior

    # Bounds and mass weights in free space. Both are cheap enough to form on the fly and
    # only run on columns that actually violate, which is the rare case.
    w_eff = spline._scratch_Min     # safe to clobber: the pqFactor solve is done
    Leff = spline._scratch_bx       # bDim-length; only the SIInt path uses it otherwise

    mul!(w_eff, γ, spline.ibwt)

    # The inhomogeneous branch solves a = Γᵀy + ahat, so the constraint on the free space is
    # Γᵀy ≥ L - ahat. `ahat` is a constant offset, so the mass functional is unaffected.
    if _has_ahat(spline)
        @. Leff = L - spline.ahat
    else
        copyto!(Leff, L)
    end

    D = 0.0
    H = 0.0
    viol = false
    @inbounds for i in 1:Min
        # Tightest bound on the coefficients this free entry feeds: the base shift always,
        # plus the mirrored border coefficient when the BC copies one.
        Ly = Leff[i + rankL]
        if γ.leftKind == _GBC_α1 && i == 2
            Ly = max(Ly, Leff[1])
        end
        if γ.rightKind == _GBC_α1 && i == Min - 1
            Ly = max(Ly, Leff[γ.Mdim])
        end
        d = y[i] - Ly
        if d < 0.0
            D -= d * w_eff[i]
            viol = true
            y[i] = Ly
        else
            H += d * w_eff[i]
        end
        # Stash the bound so the second pass does not recompute it.
        spline._scratch_btilde[i] = Ly
    end
    viol || return false

    if H > 0.0 && D <= H
        θ = D / H
        @inbounds for i in 1:Min
            Ly = spline._scratch_btilde[i]
            d = y[i] - Ly
            d > 0.0 && (y[i] = Ly + (1.0 - θ) * d)
        end
    else
        # Infeasible: no admissible field in this space carries so little mass. Take the
        # minimum-mass admissible state and record what that created.
        @inbounds for i in 1:Min
            y[i] = spline._scratch_btilde[i]
        end
        spline._bound_shortfall[] += D - H
    end
    return true
end

"""
    SAtransform_bounded(spline, b) -> Vector{Float64}

Allocating [`SAtransform`](@ref) followed by the positivity limiter when a bound is installed.

This is the i-leg counterpart of [`SAtransform_bounded!`](@ref): `splineTransform!` builds the
patch A-coefficients through the allocating form, and bounding there is what puts the constraint
on the STATE rather than only on a reconstruction.
"""
function SAtransform_bounded(spline::Spline1D, b::AbstractVector)
    a = SAtransform(spline, b)
    isempty(spline.lower) && return a
    return _apply_lower_bound_to!(spline, a)
end

"""
    SAtransform_bounded!(spline) -> spline.a

`SAtransform!`, followed by the positivity limiter when a bound is installed.

With no bound (the default for every spline) this is `SAtransform!` plus one `isempty` check,
so it is bit-identical to the unconstrained transform. Call it only where the VALUE of the
field is reconstructed — applying it to a derivative pass would clip a derivative, which is
meaningless.
"""
@inline function SAtransform_bounded!(spline::Spline1D)
    SAtransform!(spline)
    isempty(spline.lower) && return spline.a
    return _apply_lower_bound!(spline)
end

function SAtransform(spline::Spline1D, b::Vector{real}, ahat::Vector{real})

    btilde = spline.gammaBC * (b - (spline.pq * ahat))
    a = (spline.gammaBC' * (spline.pqFactor \ btilde)) + ahat
    return a
end

# ── R3X inhomogeneous boundary support ───────────────────────────────────────

"""
    _border_matrix(sp::SplineParameters, side::Symbol) -> Matrix{Float64}

Build the 3×3 matrix relating boundary derivative values to border coefficients.

For `side == :left`, the three border basis functions are m = -1, 0, 1 (array
indices 1, 2, 3). For `side == :right`, they are m = N-1, N, N+1 (last 3 array
indices), where N = `num_cells`.

Row `d+1` of the matrix contains the `d`-th derivative of each border basis
function evaluated at the boundary point.

Returns an invertible 3×3 matrix `M` such that `M \\ [u₀, u₁, u₂]` gives the
border coefficients that produce the desired boundary values.
"""
function _border_matrix(sp::SplineParameters, side::Symbol)
    x = (side == :left) ? sp.xmin : sp.xmax
    border_ms = (side == :left) ? [-1, 0, 1] : [sp.num_cells-1, sp.num_cells, sp.num_cells+1]
    M = zeros(3, 3)
    for (col, m) in enumerate(border_ms)
        for deriv in 0:2
            M[deriv+1, col] = basis(sp, m, x, deriv)
        end
    end
    return M
end

"""
    set_ahat_r3x!(spline::Spline1D, u0::Real, u1::Real, u2::Real, side::Symbol)

Set the inhomogeneous R3X boundary conditions on `spline`.

Computes the border coefficients that produce the specified boundary values
`u(x₀) = u0`, `u'(x₀) = u1`, `u''(x₀) = u2` and stores them in `spline.ahat`.

# Arguments
- `spline::Spline1D`: Spline with R3X boundary condition on the specified side
- `u0::Real`: Desired field value at the boundary
- `u1::Real`: Desired first derivative at the boundary
- `u2::Real`: Desired second derivative at the boundary
- `side::Symbol`: `:left` or `:right`

# Example
```julia
sp = SplineParameters(xmin=0.0, xmax=1.0, num_cells=10,
                      BCL=CubicBSpline.R3X, BCR=CubicBSpline.R3X)
spline = Spline1D(sp)
set_ahat_r3x!(spline, 1.0, 0.0, 0.0, :left)   # u(0) = 1
set_ahat_r3x!(spline, 2.0, 0.0, 0.0, :right)  # u(1) = 2
```

See also: `R3X` (interface BC constant), `_border_matrix` (internal)
"""
function set_ahat_r3x!(spline::Spline1D, u0::Real, u1::Real, u2::Real, side::Symbol)
    M = _border_matrix(spline.params, side)
    border_coeffs = M \ [u0, u1, u2]
    if side == :left
        spline.ahat[1:3] .= border_coeffs
    elseif side == :right
        spline.ahat[end-2:end] .= border_coeffs
    else
        throw(ArgumentError("side must be :left or :right, got :$side"))
    end
end

"""
    set_ahat_neumann!(spline::Spline1D, du::Real, side::Symbol)

Set the inhomogeneous Neumann boundary derivative `u'(x₀) = du` on an
[`R1T1X`](@ref) spline, by storing the single border coefficient that produces
it in `spline.ahat`.

Only the eliminated border coefficient is written (index 1 for `:left`,
`end` for `:right`), because that is precisely the coefficient the R1T1
`gammaBC` relation determines from the interior. The homogeneous part of the
fit contributes zero boundary derivative by construction, so the whole of `du`
comes from `ahat` and the two are exactly separable:

    a = γ'(PQ \\ (γ (b - pq·ahat))) + ahat        (SAtransform!)

Consequences worth relying on: `du = 0` reproduces the homogeneous R1T1 fit
bit-for-bit, `du` may be changed between fits at no cost beyond this call, and
because `ahat` is an affine offset it does not alter the admissible subspace —
a solver's stability is R1T1's regardless of `du`.

Cheap enough to call per column per timestep: one `basis` evaluation and one
store.

# Arguments
- `spline::Spline1D`: spline whose BC on `side` is [`R1T1X`](@ref)
- `du::Real`: desired first derivative at the boundary
- `side::Symbol`: `:left` (x = xmin) or `:right` (x = xmax)

See also: [`set_ahat_r3x!`](@ref), [`R1T1X`](@ref)
"""
function set_ahat_neumann!(spline::Spline1D, du::Real, side::Symbol)
    sp = spline.params
    # The border basis function whose coefficient the R1T1 relation eliminates,
    # and its slope at the wall. Taken from `basis` rather than the uniform-mesh
    # closed form (±1/2DX) so this stays correct if the normalisation changes.
    if side === :left
        slope = basis(sp, -1, sp.xmin, 1)
        spline.ahat[1] = du / slope
    elseif side === :right
        slope = basis(sp, sp.num_cells + 1, sp.xmax, 1)
        spline.ahat[end] = du / slope
    else
        throw(ArgumentError("side must be :left or :right, got :$side"))
    end
    return spline
end

"""
    SItransform(sp::SplineParameters, a::Vector{Float64}, x::Float64, derivative::Int64 = 0) -> Float64
    SItransform(sp::SplineParameters, a::Vector{Float64}, derivative::Int64 = 0) -> Vector{Float64}
    SItransform(sp::SplineParameters, a::Vector{Float64}, points::Vector{Float64}, derivative::Int64 = 0) -> Vector{Float64}
    SItransform(sp::SplineParameters, a::Vector{Float64}, points::Vector{Float64}, u::AbstractVector, derivative::Int64 = 0) -> Vector{Float64}
    SItransform!(spline::Spline1D)
    SItransform(spline::Spline1D, u::AbstractVector) -> Vector{Float64}
    SItransform(spline::Spline1D, points::Vector{Float64}, u::AbstractVector) -> Vector{Float64}

Compute the **SI transform**: evaluate the B-spline expansion at physical locations.

``u(x) = \\sum_m a_m\\, \\varphi_m(x)``

This is the spectral→physical step and is the inverse of the SB+SA pipeline.

# Variants
- Single point: `SItransform(sp, a, x, derivative)` — returns one `Float64`
- All mish points (allocating): `SItransform(sp, a, derivative)`
- Custom points (allocating): `SItransform(sp, a, points, derivative)`
- Custom points (in-place): `SItransform(sp, a, points, u, derivative)` — writes into `u`
- In-place at mish points: `SItransform!(spline)` — writes into `spline.uMish`
- Convenience at mish points: `SItransform(spline, u)`
- Convenience at custom points: `SItransform(spline, points, u)`

# Arguments
- `sp` / `spline`: Spline parameters or a `Spline1D` object
- `a::Vector{Float64}`: Spectral coefficient vector of length `num_cells + 3`
- `x` / `points`: Evaluation location(s); must lie within `[xmin, xmax]`
- `derivative::Int64`: Derivative order (default `0`; supports `0`, `1`, `2`)
- `u`: Pre-allocated output vector (written in-place where applicable)

# Returns
- Evaluated field values (and/or derivatives) at the requested points

See also: [`SAtransform`](@ref), [`SIxtransform`](@ref), [`SIxxtransform`](@ref)
"""
function SItransform(sp::SplineParameters, a::AbstractVector{<:Real}, x::real, derivative::int = 0)
    u = 0.0
    xm = ceil(int,(x - sp.xmin - (2.0 * sp.DX)) * sp.DXrecip)
    for m = xm:(xm + 3)
        if (m >= -1) && (m <= (sp.num_cells+1))
            mi = m + 2
            u += basis(sp, m, x, derivative) * a[mi]
        end
    end
    return u
end

function SItransform(sp::SplineParameters, a::AbstractVector{<:Real}, derivative::int = 0)
    qpts, _ = _quadrature_rule(sp.mubar, sp.quadrature)

    u = zeros(real,sp.mishDim)
    for mc = 0:(sp.num_cells-1)
        for mu = 1:sp.mubar
            i = mu + (sp.mubar * mc)
            x = sp.xmin + mc * sp.DX + qpts[mu] * sp.DX
            for m = (mc-1):(mc+2)
                if (m >= -1) && (m <= (sp.num_cells+1))
                    mi = m + 2
                    u[i] += basis(sp, m, x, derivative) * a[mi]
                end
            end
        end
    end
    return u
end

function SItransform(sp::SplineParameters, a::AbstractVector{<:Real}, points::AbstractVector{<:Real}, derivative::int = 0)

    u = zeros(real,length(points))
    for i in eachindex(points)
        xm = ceil(int,(points[i] - sp.xmin - (2.0 * sp.DX)) * sp.DXrecip)
        for m = xm:(xm + 3)
            if (m >= -1) && (m <= (sp.num_cells+1))
                mi = m + 2
                u[i] += basis(sp, m, points[i], derivative) * a[mi]
            end
        end
    end
    return u
end

function SItransform(sp::SplineParameters, a::AbstractVector{<:Real}, points::AbstractVector{<:Real}, u::AbstractVector, derivative::int = 0)

    for i in eachindex(points)
        u[i] = 0.0
        xm = ceil(int,(points[i] - sp.xmin - (2.0 * sp.DX)) * sp.DXrecip)
        for m = xm:(xm + 3)
            if (m >= -1) && (m <= (sp.num_cells+1))
                mi = m + 2
                u[i] += basis(sp, m, points[i], derivative) * a[mi]
            end
        end
    end
    return u
end

# SI at the spline's own mish from the tabulated weights (`_MishBasisWeights`). Same
# terms, same order, same accumulation into 0.0 as the per-point method above, so the
# result is bitwise identical to it. A `Vector{Float64}` output distinct from `a` cannot
# alias the coefficients, so the sum is kept in a register; any other output (a view, a
# different element type) is written through exactly as the per-point method writes it,
# which preserves its rounding and aliasing behaviour too.
function _si_mish_weights!(u::Vector{Float64}, a::Vector{Float64},
                           W::_MishBasisWeights, dslot::Int)
    first = W.first; nterm = W.nterm; w = W.w
    @inbounds for i in eachindex(first)
        f = first[i]
        acc = 0.0
        if nterm[i] == 4
            # every interior point; written out so the compiler need not keep a trip
            # count, the additions still left to right from 0.0
            acc += w[1, i, dslot] * a[f]
            acc += w[2, i, dslot] * a[f + 1]
            acc += w[3, i, dslot] * a[f + 2]
            acc += w[4, i, dslot] * a[f + 3]
        else
            for t in 1:nterm[i]
                acc += w[t, i, dslot] * a[f + t - 1]
            end
        end
        u[i] = acc
    end
    return u
end

function _si_mish_weights!(u::AbstractVector, a::Vector{Float64},
                           W::_MishBasisWeights, dslot::Int)
    first = W.first; nterm = W.nterm; w = W.w
    @inbounds for i in eachindex(first)
        f = first[i]
        u[i] = 0.0
        for t in 1:nterm[i]
            u[i] += w[t, i, dslot] * a[f + t - 1]
        end
    end
    return u
end

# Inverse transform of `spline.a` at `spline.mishPoints` into `u`, derivative order `d`.
# Takes the tabulated path when it applies and the per-point method otherwise (no table,
# an output too short — which must raise the same BoundsError — or the coefficient
# vector itself as the output).
@inline function _si_mish!(spline::Spline1D, u::AbstractVector, d::Int)
    W = spline._mish_weights
    a = spline.a
    if W !== nothing && 0 <= d <= 2 && length(a) == spline.params.bDim &&
            u !== a && checkbounds(Bool, u, 1:length(W.first))
        return _si_mish_weights!(u, a, W, d + 1)
    end
    return SItransform(spline.params, a, spline.mishPoints, u, d)
end

function SItransform!(spline::Spline1D)

    # In-place SI transform
    u = _si_mish!(spline, spline.uMish, 0)
    return u
end

function SItransform(spline::Spline1D, u::AbstractVector)

    u = _si_mish!(spline, u, 0)
    return u
end

# Explicit points that ARE the mish (identity, not value comparison) take the table.
function SItransform(spline::Spline1D, points::AbstractVector{<:Real}, u::AbstractVector)

    points === spline.mishPoints && return _si_mish!(spline, u, 0)
    u = SItransform(spline.params,spline.a,points,u)
    return u
end

"""
    SItransform_matrix(spline::Spline1D, points::Vector{Float64}, derivative::Int64 = 0) -> Matrix{Float64}

Build the SI transform as an explicit evaluation matrix (mainly for debugging and
linear-system solving).

Returns a matrix `M` of size `(num_cells*mubar, bDim)` such that `M * a ≈ u` at the
given `points`.  Each row corresponds to one point and each column to one spline basis
function.

# Arguments
- `spline::Spline1D`: Spline object (provides parameters and `bDim`)
- `points::Vector{Float64}`: Physical evaluation locations
- `derivative::Int64`: Derivative order (default `0`)

# Returns
- `Matrix{Float64}` of size `(length(points), bDim)`

See also: [`SItransform`](@ref)
"""
function SItransform_matrix(spline::Spline1D, points::Vector{Float64}, derivative::Int64 = 0)
    sp = spline.params
    u = zeros(Float64,length(points),spline.params.bDim)
    for i in eachindex(points)
        xm = ceil(Int64,(points[i] - sp.xmin - (2.0 * sp.DX)) * sp.DXrecip)
        for m = xm:(xm + 3)
            if (m >= -1) && (m <= (sp.num_cells+1))
                mi = m + 2
                u[i,mi] = basis(sp, m, points[i], derivative)
            end
        end
    end
    return u
end

"""
    SIxtransform(spline::Spline1D) -> Vector{Float64}
    SIxtransform(spline::Spline1D, uprime::AbstractVector) -> Vector{Float64}
    SIxtransform(spline::Spline1D, points::Vector{Float64}, uprime::AbstractVector) -> Vector{Float64}
    SIxtransform(sp::SplineParameters, a::Vector{Float64}, points::AbstractVector) -> Vector{Float64}

Evaluate the **first derivative** ``u'(x) = \\partial u / \\partial x`` of the B-spline
expansion at physical locations.

All variants delegate to `SItransform(..., derivative=1)`.

# Variants
- `SIxtransform(spline)` — allocates; evaluates at all mish points
- `SIxtransform(spline, uprime)` — in-place; `uprime` is written with derivatives at mish points
- `SIxtransform(spline, points, uprime)` — in-place at custom `points`
- `SIxtransform(sp, a, points)` — allocating at custom `points` given raw parameters

# Returns
- `Vector{Float64}`: First-derivative values at the requested points

See also: [`SItransform`](@ref), [`SIxxtransform`](@ref)
"""
function SIxtransform(spline::Spline1D)
    uprime = _si_mish!(spline, zeros(real, length(spline.mishPoints)), 1)
    return uprime
end

function SIxtransform(spline::Spline1D, uprime::AbstractVector)

    uprime = _si_mish!(spline, uprime, 1)
    return uprime
end

function SIxtransform(spline::Spline1D, points::Vector{real}, uprime::AbstractVector)

    points === spline.mishPoints && return _si_mish!(spline, uprime, 1)
    uprime = SItransform(spline.params,spline.a,points,uprime,1)
    return uprime
end

function SIxtransform(sp::SplineParameters, a::Vector{real}, points::AbstractVector)

    uprime = SItransform(sp,a,points,1)
    return uprime
end

"""
    SIxxtransform(spline::Spline1D) -> Vector{Float64}
    SIxxtransform(spline::Spline1D, uprime2::AbstractVector) -> Vector{Float64}
    SIxxtransform(spline::Spline1D, points::Vector{Float64}, uprime2::AbstractVector) -> Vector{Float64}
    SIxxtransform(sp::SplineParameters, a::Vector{Float64}, points::Vector{Float64}) -> Vector{Float64}

Evaluate the **second derivative** ``u''(x) = \\partial^2 u / \\partial x^2`` of the
B-spline expansion at physical locations.

All variants delegate to `SItransform(..., derivative=2)`.

# Variants
- `SIxxtransform(spline)` — allocates; evaluates at all mish points
- `SIxxtransform(spline, uprime2)` — in-place; `uprime2` is written at mish points
- `SIxxtransform(spline, points, uprime2)` — in-place at custom `points`
- `SIxxtransform(sp, a, points)` — allocating at custom `points` given raw parameters

# Returns
- `Vector{Float64}`: Second-derivative values at the requested points

See also: [`SItransform`](@ref), [`SIxtransform`](@ref)
"""
function SIxxtransform(spline::Spline1D)
    uprime2 = _si_mish!(spline, zeros(real, length(spline.mishPoints)), 2)
    return uprime2
end

function SIxxtransform(spline::Spline1D, uprime2::AbstractVector)

    uprime2 = _si_mish!(spline, uprime2, 2)
    return uprime2
end

function SIxxtransform(spline::Spline1D, points::Vector{real}, uprime2::AbstractVector)

    points === spline.mishPoints && return _si_mish!(spline, uprime2, 2)
    uprime2 = SItransform(spline.params,spline.a,points,uprime2,2)
    return uprime2
end

function SIxxtransform(sp::SplineParameters, a::Vector{real}, points::Vector{real})

    uprime2 = SItransform(sp,a,points,2)
    return uprime2
end

"""
    spline_basis_matrix(spline::Spline1D; gammaBC=nothing) -> Matrix{Float64}

Build the ``(M \\times N)`` cubic B-spline evaluation matrix.

Entry `[i, j]` is the value of the `j`-th B-spline basis function
``\\varphi_j(x_i)`` at the `i`-th mish point. If `gammaBC` is provided,
returns the boundary-condition-folded form ``\\mathbf{M} \\boldsymbol{\\Gamma}^T``
with reduced column count.

# Keywords
- `gammaBC::Union{Matrix{Float64}, Nothing}`: If provided, fold boundary conditions
  to produce the reduced matrix of size `(mishDim, Minterior)`.

See also: [`spline_1st_derivative_matrix`](@ref), [`spline_2nd_derivative_matrix`](@ref)
"""
function spline_basis_matrix(spline::Spline1D; gammaBC::Union{AbstractMatrix{Float64}, Nothing}=nothing)
    sp = spline.params
    M = zeros(Float64, sp.mishDim, sp.bDim)
    for i in 1:sp.mishDim
        x = spline.mishPoints[i]
        xm = ceil(Int64, (x - sp.xmin - (2.0 * sp.DX)) * sp.DXrecip)
        for m = xm:(xm + 3)
            if (m >= -1) && (m <= (sp.num_cells + 1))
                mi = m + 2
                M[i, mi] = basis(sp, m, x, 0)
            end
        end
    end
    if gammaBC !== nothing
        return M * gammaBC'
    end
    return M
end

"""
    spline_1st_derivative_matrix(spline::Spline1D; gammaBC=nothing) -> Matrix{Float64}

Build the ``(M \\times N)`` cubic B-spline **first-derivative** matrix.

Entry `[i, j]` is the first derivative of the `j`-th B-spline basis function
``\\varphi'_j(x_i)`` at the `i`-th mish point. If `gammaBC` is provided,
returns the boundary-condition-folded form ``\\mathbf{M}_x \\boldsymbol{\\Gamma}^T``
with reduced column count.

# Keywords
- `gammaBC::Union{Matrix{Float64}, Nothing}`: If provided, fold boundary conditions
  to produce the reduced matrix of size `(mishDim, Minterior)`.

See also: [`spline_basis_matrix`](@ref), [`spline_2nd_derivative_matrix`](@ref)
"""
function spline_1st_derivative_matrix(spline::Spline1D; gammaBC::Union{AbstractMatrix{Float64}, Nothing}=nothing)
    sp = spline.params
    M = zeros(Float64, sp.mishDim, sp.bDim)
    for i in 1:sp.mishDim
        x = spline.mishPoints[i]
        xm = ceil(Int64, (x - sp.xmin - (2.0 * sp.DX)) * sp.DXrecip)
        for m = xm:(xm + 3)
            if (m >= -1) && (m <= (sp.num_cells + 1))
                mi = m + 2
                M[i, mi] = basis(sp, m, x, 1)
            end
        end
    end
    if gammaBC !== nothing
        return M * gammaBC'
    end
    return M
end

"""
    spline_2nd_derivative_matrix(spline::Spline1D; gammaBC=nothing) -> Matrix{Float64}

Build the ``(M \\times N)`` cubic B-spline **second-derivative** matrix.

Entry `[i, j]` is the second derivative of the `j`-th B-spline basis function
``\\varphi''_j(x_i)`` at the `i`-th mish point. If `gammaBC` is provided,
returns the boundary-condition-folded form ``\\mathbf{M}_{xx} \\boldsymbol{\\Gamma}^T``
with reduced column count.

# Keywords
- `gammaBC::Union{Matrix{Float64}, Nothing}`: If provided, fold boundary conditions
  to produce the reduced matrix of size `(mishDim, Minterior)`.

See also: [`spline_basis_matrix`](@ref), [`spline_1st_derivative_matrix`](@ref)
"""
function spline_2nd_derivative_matrix(spline::Spline1D; gammaBC::Union{AbstractMatrix{Float64}, Nothing}=nothing)
    sp = spline.params
    M = zeros(Float64, sp.mishDim, sp.bDim)
    for i in 1:sp.mishDim
        x = spline.mishPoints[i]
        xm = ceil(Int64, (x - sp.xmin - (2.0 * sp.DX)) * sp.DXrecip)
        for m = xm:(xm + 3)
            if (m >= -1) && (m <= (sp.num_cells + 1))
                mi = m + 2
                M[i, mi] = basis(sp, m, x, 2)
            end
        end
    end
    if gammaBC !== nothing
        return M * gammaBC'
    end
    return M
end

# ---------------------------------------------------------------------------
# Generic wrappers (no "S" prefix) dispatching on Spline1D
# These enable abstract 1D basis code that calls Btransform, Itransform, etc.
# without needing to know the underlying basis type.
# ---------------------------------------------------------------------------

"""Generic B-transform wrapper for `Spline1D`. Delegates to [`SBtransform`](@ref)."""
Btransform(spline::Spline1D, uMish::Vector{real}) = SBtransform(spline, uMish)

"""Generic in-place B-transform wrapper for `Spline1D`. Delegates to `SBtransform!`."""
Btransform!(spline::Spline1D) = SBtransform!(spline)

"""Generic Bx-transform wrapper for `Spline1D`. Delegates to [`SBxtransform`](@ref)."""
Bxtransform(spline::Spline1D, uMish::Vector{real}, BCL::real, BCR::real) =
    SBxtransform(spline, uMish, BCL, BCR)

"""Generic A-transform wrapper for `Spline1D` (allocating). Delegates to [`SAtransform`](@ref)."""
Atransform(spline::Spline1D, b::AbstractVector) = SAtransform(spline, b)

"""Generic A-transform wrapper for `Spline1D` (inhomogeneous form). Delegates to [`SAtransform`](@ref)."""
Atransform(spline::Spline1D, b::Vector{real}, ahat::Vector{real}) = SAtransform(spline, b, ahat)

"""Generic in-place A-transform wrapper for `Spline1D`. Delegates to `SAtransform!`."""
Atransform!(spline::Spline1D) = SAtransform!(spline)

"""Generic in-place I-transform wrapper for `Spline1D`. Delegates to `SItransform!`."""
Itransform!(spline::Spline1D) = SItransform!(spline)

"""Generic I-transform wrapper for `Spline1D` (mish points, in-place output). Delegates to [`SItransform`](@ref)."""
Itransform(spline::Spline1D, u::AbstractVector) = SItransform(spline, u)

"""Generic I-transform wrapper for `Spline1D` (custom points, in-place output). Delegates to [`SItransform`](@ref)."""
Itransform(spline::Spline1D, points::Vector{real}, u::AbstractVector) = SItransform(spline, points, u)

"""Generic Ix-transform wrapper for `Spline1D` (allocating, mish points). Delegates to [`SIxtransform`](@ref)."""
Ixtransform(spline::Spline1D) = SIxtransform(spline)

"""Generic Ix-transform wrapper for `Spline1D` (mish points, in-place output). Delegates to [`SIxtransform`](@ref)."""
Ixtransform(spline::Spline1D, uprime::AbstractVector) = SIxtransform(spline, uprime)

"""Generic Ix-transform wrapper for `Spline1D` (custom points, in-place output). Delegates to [`SIxtransform`](@ref)."""
Ixtransform(spline::Spline1D, points::Vector{real}, uprime::AbstractVector) =
    SIxtransform(spline, points, uprime)

"""Generic Ixx-transform wrapper for `Spline1D` (allocating, mish points). Delegates to [`SIxxtransform`](@ref)."""
Ixxtransform(spline::Spline1D) = SIxxtransform(spline)

"""Generic Ixx-transform wrapper for `Spline1D` (mish points, in-place output). Delegates to [`SIxxtransform`](@ref)."""
Ixxtransform(spline::Spline1D, uprime2::AbstractVector) = SIxxtransform(spline, uprime2)

"""Generic Ixx-transform wrapper for `Spline1D` (custom points, in-place output). Delegates to [`SIxxtransform`](@ref)."""
Ixxtransform(spline::Spline1D, points::Vector{real}, uprime2::AbstractVector) =
    SIxxtransform(spline, points, uprime2)

"""
Generic indefinite-integral transform wrapper for `Spline1D`, ANCHORED at `xmin`:
the returned antiderivative equals `C0` at the domain bottom, matching the Chebyshev
`IInttransform` convention so basis-agnostic callers (reference-state hydrostatic
integration, boundary-layer w from divergence) get the same semantics on both bases.

The spline-native [`SIInttransform`](@ref) is NOT anchored — Ooyama (2002)'s
antiderivative coefficients carry their own gauge (zero near the domain center) and
`C0` is added uniformly there. Passing its raw output where "value at the surface"
was meant silently offsets the profile by the mid-domain integral (a ~2x surface
pressure error in a 20 km hydrostatic column). Clobbers `spline.a`, like
`SIInttransform!`.
"""
function IInttransform(spline::Spline1D, uMish::Vector{real}, C0::real = 0.0)
    SIIntcoefficients!(spline, uMish)
    at_xmin = SItransform(spline.params, spline.a, spline.params.xmin)
    uInt = zeros(real, spline.params.mishDim)
    SItransform(spline.params, spline.a, spline.mishPoints, uInt, 0)
    @. uInt += C0 - at_xmin
    return uInt
end

"""
Cached indefinite-integral wrapper for `Spline1D` mirroring the Chebyshev
`IInttransform(column, C0)` form: integrates the function currently held in
`spline.uMish`, anchored so the result equals `C0` at `xmin` (see the
`uMish` method above).
"""
IInttransform(spline::Spline1D, C0::real = 0.0) =
    IInttransform(spline, spline.uMish, C0)

"""Generic I-transform matrix wrapper for `Spline1D`. Delegates to [`SItransform_matrix`](@ref)."""
Itransform_matrix(spline::Spline1D, points::Vector{Float64}, derivative::Int64=0) =
    SItransform_matrix(spline, points, derivative)

#Module end
end