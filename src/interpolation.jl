# ────────────────────────────────────────────────────────────────────────────
# Grid-to-grid spectral interpolation
# ────────────────────────────────────────────────────────────────────────────
#
# Four layers:
#   1. Data import            — grid_from_regular_data, grid_from_netcdf
#   2. Same-geometry interp   — interpolate_to_grid (matching {G,I,J,K})
#   3. Cross-geometry interp  — coordinate mappings, unstructured evaluation,
#                               interpolate_to_grid (mixed geometry pairs)
#   4. Helpers                — bounds checking, variable matching
#
# Must be included AFTER transforms_*.jl (uses _cheb_eval_pts!) and factory.jl.

# ════════════════════════════════════════════════════════════════════════════
# Layer 1: Data Import
# ════════════════════════════════════════════════════════════════════════════

# ── Validation helpers ────────────────────────────────────────────────────

"""
    _check_uniform_spacing(x::AbstractVector{<:Real}) -> Float64

Verify that `x` is uniformly spaced and return the spacing `h`.
Throws `ArgumentError` if spacing varies by more than 100ε relative to the range.
"""
function _check_uniform_spacing(x::AbstractVector{<:Real})
    length(x) < 2 && throw(ArgumentError("Coordinate vector must have at least 2 elements"))
    dx = diff(x)
    h = dx[1]
    max_range = maximum(abs.(x))
    tol = max(100 * eps(max_range), 100 * eps(abs(h)))
    if maximum(abs.(dx .- h)) > tol
        throw(ArgumentError(
            "Coordinate vector must be uniformly spaced. " *
            "Max spacing deviation: $(maximum(abs.(dx .- h)))"))
    end
    return Float64(h)
end

"""
    _check_mubar_divisibility(N::Int, mubar::Int)

Verify that N is divisible by mubar. Throws `ArgumentError` with guidance if not.
"""
function _check_mubar_divisibility(N::Int, mubar::Int)
    if N % mubar != 0
        divisors = filter(m -> N % m == 0, 1:min(N, 10))
        throw(ArgumentError(
            "length(coordinate)=$N is not divisible by mubar=$mubar. " *
            "Choose mubar ∈ $divisors or resample data to a compatible size."))
    end
end

"""
    _infer_domain_bounds(x, h, samples) -> (Float64, Float64)

Infer domain bounds from regularly-spaced data points, according to the sampling
convention:

- `:nodal` — the points are cell **boundaries**, endpoint-inclusive, so the domain
  is exactly `[x[1], x[end]]`. This is the layout `write_netcdf` produces and the
  one most gridded datasets use.
- `:midpoint` — the points are cell **midpoints**, so the domain extends half a
  spacing beyond each end.
"""
function _infer_domain_bounds(x::AbstractVector{<:Real}, h::Float64, samples::Symbol)
    if samples === :nodal
        return Float64(x[1]), Float64(x[end])
    else
        return Float64(x[1]) - 0.5 * h, Float64(x[end]) + 0.5 * h
    end
end

"""
    _validate_samples(samples::Symbol)

Reject anything but the two supported sampling conventions.
"""
function _validate_samples(samples::Symbol)
    samples === :nodal || samples === :midpoint || throw(ArgumentError(
        "samples must be :nodal (cell boundaries, endpoint-inclusive — the default) " *
        "or :midpoint (cell midpoints), got :$samples"))
    return samples
end

"""
    _resolve_samples(samples, lengths, mubar, explicit_cells) -> Symbol

Resolve the `samples` keyword, warning when the v1.2.0 default change alters this
call's result silently.

`samples` defaults to `:nodal` from v1.2.0; before that the behaviour was
`:midpoint` in all but name. The warning fires only where the flip is silent — a
call that omitted `samples`, omitted `num_cells`, and whose coordinate lengths
were all divisible by `mubar`. Those succeeded under the old convention and now
return a different grid. Where a length was *not* divisible the old code threw an
`ArgumentError`, so there is nothing silent to announce and no warning is issued.
"""
function _resolve_samples(samples::Union{Nothing, Symbol}, lengths::Tuple,
                          mubar::Int, explicit_cells::Bool)
    samples === nothing || return _validate_samples(samples)
    if !explicit_cells && all(N -> N % mubar == 0, lengths)
        @warn """
              grid_from_regular_data: `samples` was not given, and the meaning of \
              this call changed in v1.2.0.

              Coordinates are now read as cell BOUNDARIES (`samples = :nodal`, \
              endpoint-inclusive). Before v1.2.0 they were read as cell MIDPOINTS, \
              giving domain [x[1] - h/2, x[end] + h/2] and num_cells = length(x) ÷ \
              mubar, rather than [x[1], x[end]] and length(x) - 1.

              Pass `samples = :nodal` to accept the new reading, or \
              `samples = :midpoint` to keep the old one. Only calls whose result \
              changed silently are warned about.
              """ maxlog=1
    end
    return :nodal
end

"""
    _resolve_input_cells(N, mubar, samples, num_cells) -> (ncells, direct)

Decide the cell count for an input axis of `N` points, and whether the data can be
assigned straight onto the mish (`direct = true`) or must be projected.

Direct assignment is only possible for `:midpoint` with no explicit `num_cells`,
where the input *is* the `:regular` mish by construction — that is the historical
behaviour and it stays exact. Everything else projects, which is why `:nodal`
carries no `mubar` divisibility requirement at all.

For `:nodal` the default `ncells = N - 1` makes the input points the cell
boundaries, so `getRegularGridpoints` of the result reproduces them exactly.
"""
function _resolve_input_cells(N::Int, mubar::Int, samples::Symbol,
                              num_cells::Union{Nothing, Int})
    if num_cells !== nothing
        num_cells >= 1 || throw(ArgumentError(
            "num_cells must be at least 1, got $num_cells"))
        return num_cells, false
    end
    if samples === :nodal
        N >= 2 || throw(ArgumentError(
            "nodal input needs at least 2 points to define a cell, got $N"))
        return N - 1, false
    end
    _check_mubar_divisibility(N, mubar)
    return N ÷ mubar, true
end

# Quadrature points for one spline axis, without building a grid.
function _axis_mish(xmin::Float64, xmax::Float64, ncells::Int, mubar::Int,
                    quadrature::Symbol)
    sp = CubicBSpline.SplineParameters(xmin = xmin, xmax = xmax, num_cells = ncells,
                                       mubar = mubar, quadrature = quadrature)
    return CubicBSpline.calcMishPoints(sp)
end

# The stage-1 fit is regularised, not interpolating: with mubar = 1 there are N
# quadrature points for N + 3 coefficients, so l_q = 0 makes the PQ factorisation
# singular (PosDefException). This value is deliberately small — large enough to
# regularise, small enough not to smooth the data meaningfully.
const _PROJECT_L_Q = 0.05

# Piecewise-linear resampling operator, used only for inputs too short to support a
# cubic fit (see `_nodal_resample_matrix`). Values outside `nodes` extrapolate along
# the nearest segment, matching what the spline path does at the domain edge.
function _linear_resample_matrix(nodes::AbstractVector{<:Real},
                                 targets::AbstractVector{<:Real})
    # N >= 2 is guaranteed: every caller runs _check_uniform_spacing first, which
    # rejects a shorter coordinate vector.
    N = length(nodes)
    R = zeros(Float64, length(targets), N)
    for (i, t) in enumerate(targets)
        j = clamp(searchsortedlast(nodes, t), 1, N - 1)
        w = (Float64(t) - Float64(nodes[j])) /
            (Float64(nodes[j + 1]) - Float64(nodes[j]))
        R[i, j]     = 1.0 - w
        R[i, j + 1] = w
    end
    return R
end

"""
    _nodal_resample_matrix(nodes, targets) -> Matrix{Float64}

Build the `(length(targets) × length(nodes))` operator that carries values sampled
at uniformly spaced `nodes` onto arbitrary `targets`.

Loading regular data onto a mish always requires interpolation: with `mubar = 1`
the mish sits on cell midpoints, and with `mubar ≥ 2` the `:gauss` mish is not
uniformly spaced, so no input length ever makes it a plain assignment.

The construction fits a cubic B-spline whose own quadrature points **are** the
input nodes — a `mubar = 1`, `:regular` spline on the half-cell-extended domain
`[nodes[1] - h/2, nodes[end] + h/2]` — and then evaluates it at `targets`. That
keeps the whole operation inside the package's own well-conditioned
mish → coefficients → points path rather than inverting an ill-conditioned nodal
evaluation matrix.

`R0` (natural) boundary conditions are used regardless of the target grid's own
BCs: on a linear ramp `R0` reconstructs to ~5e-7 where `R1T0` gives ~8e-2.
"""
function _nodal_resample_matrix(nodes::AbstractVector{<:Real},
                                targets::AbstractVector{<:Real})
    N = length(nodes)
    # Below three nodes the mubar=1 fit is not usable: at N = 2 the PQ factorisation
    # is erratic (it fails for some l_q and succeeds for others). Two nodal points
    # also carry exactly a straight line, so linear interpolation is not a fallback
    # here — it is the correct answer.
    N >= 3 || return _linear_resample_matrix(nodes, targets)
    h = (Float64(nodes[end]) - Float64(nodes[1])) / (N - 1)
    gp = SpringsteelGridParameters(
        geometry   = "R",
        iMin       = Float64(nodes[1]) - 0.5 * h,
        iMax       = Float64(nodes[end]) + 0.5 * h,
        num_cells  = N,
        mubar      = 1,
        quadrature = :regular,
        vars       = Dict("u" => 1),
        l_q        = Dict("u" => _PROJECT_L_Q),
        BCL        = Dict("u" => CubicBSpline.R0),
        BCR        = Dict("u" => CubicBSpline.R0),
    )
    fit = createGrid(gp)
    tgt = collect(Float64, targets)
    R = zeros(Float64, length(tgt), N)
    for k in 1:N
        fill!(view(fit.physical, :, 1, 1), 0.0)
        fit.physical[k, 1, 1] = 1.0
        spectralTransform!(fit)
        R[:, k] .= regularGridTransform(fit, tgt)[:, 1, 1]
    end
    return R
end

# Apply a resampling operator along one axis of an N-dimensional array.
function _apply_axis(A::AbstractArray{Float64, Nd}, R::Matrix{Float64},
                     dim::Int) where {Nd}
    perm = [dim; setdiff(1:Nd, dim)]
    B    = permutedims(A, perm)
    sz   = size(B)
    out  = reshape(R * reshape(B, sz[1], :), size(R, 1), sz[2:end]...)
    return permutedims(out, invperm(perm))
end

"""
    _make_var_dict(vars::Vector{String}, nvars::Int) -> Dict{String, Int}

Build a variable name → index mapping. Auto-generates names `"v1"`, `"v2"`, …
if `vars` is empty.
"""
function _make_var_dict(vars::Vector{String}, nvars::Int)
    if isempty(vars)
        vars = ["v$i" for i in 1:nvars]
    end
    length(vars) == nvars || throw(ArgumentError(
        "Length of `vars` ($(length(vars))) must match number of data columns ($nvars)"))
    return Dict(vars[i] => i for i in 1:nvars)
end

"""
    _make_l_q_dict(l_q) -> Dict

Convert `l_q` to Dict format. Accepts a scalar (applied as `"default"`) or a Dict.
"""
_make_l_q_dict(l_q::Real) = Dict("default" => Float64(l_q))
_make_l_q_dict(l_q::Dict) = l_q

"""
    _expand_bc(bc_spec, var_dict::Dict) -> Dict

Expand a BC specification to a per-variable Dict. If `bc_spec` already has
variable-name keys, returns it directly. Otherwise, applies the BC spec to all
variables.

The convention is: `BCL = Dict("u" => CubicBSpline.R0, "v" => CubicBSpline.R1T0)`
maps variable names to BC types. If the user passes a bare BC — either a legacy
constant like `CubicBSpline.R0` or a `BoundaryConditions` struct like
`DirichletBC()` — it is applied to all variables.

The `Dict` method has to disambiguate two things that are both `Dict`s, because the
legacy BC constants *are* Dicts (`CubicBSpline.R0 === Dict("R0" => 0)`): a
per-variable mapping is told apart from a bare BC by whether its keys name variables.
A `BoundaryConditions` struct needs no such test — it can only ever be a bare BC.
"""
function _expand_bc(bc_spec::Dict, var_dict::Dict)
    var_names = keys(var_dict)
    # Check if bc_spec already has variable-name keys
    if any(k -> haskey(var_dict, k), keys(bc_spec))
        return bc_spec
    end
    # Apply same BC to all variables
    return Dict(name => bc_spec for name in var_names)
end

_expand_bc(bc_spec::BoundaryConditions, var_dict::Dict) =
    Dict(name => bc_spec for name in keys(var_dict))

# ── 1D grid_from_regular_data ────────────────────────────────────────────

"""
    grid_from_regular_data(x, data; kwargs...) -> SpringsteelGrid
    grid_from_regular_data(x, y, data; kwargs...) -> SpringsteelGrid
    grid_from_regular_data(x, y, z, data; kwargs...) -> SpringsteelGrid

Create a CubicBSpline grid from regularly-spaced data.

The coordinate vectors must be uniformly spaced.

# Sampling conventions

`samples` says where the coordinates sit relative to the grid cells:

| `samples` | coordinates are | domain | `num_cells` default |
|:--|:--|:--|:--|
| `:nodal` (default) | cell boundaries, endpoint-inclusive | `[x[1], x[end]]` | `length(x) - 1` |
| `:midpoint` | cell midpoints | `[x[1] - h/2, x[end] + h/2]` | `length(x) ÷ mubar` |

`:nodal` is the layout of most gridded datasets and of everything `write_netcdf`
writes, so a file it produced reads back with its `num_cells` and domain recovered
exactly, for any cell count.

!!! note "Default changed in v1.2.0"
    Before v1.2.0 coordinates were always read as midpoints. Omitting `samples` on
    a call whose behaviour changed silently — no `num_cells`, and every length
    divisible by `mubar` — emits a one-time warning naming both conventions. Calls
    whose lengths were not divisible raised an `ArgumentError` before, so they are
    not warned about.

# Values are projected, not assigned

Loading regular data onto the quadrature mish always interpolates. That is forced
by the geometry, not chosen: with `mubar = 1` the mish sits on cell midpoints, and
with `mubar ≥ 2` the `:gauss` mish is not uniformly spaced, so no input length ever
makes it a plain assignment.

Consequently **`mubar` and the input length are independent** — `:nodal` has no
divisibility requirement, and `num_cells` may be given explicitly to build a grid
coarser or finer than the data.

The projection fits a cubic B-spline whose own quadrature points are the input
coordinates, then evaluates it on the target mish; it converges at cubic order and
is far more accurate than linear interpolation. For an exact round trip use
`save_grid` / `load_grid`, which store the spectral coefficients directly.

`:midpoint` is the historical behaviour and keeps it exactly: the input *is* the
`:regular` mish, values are assigned rather than projected, and the length must be
divisible by `mubar`.

# Data layout

`data` is always `(total_points, nvars)` where `total_points` is the product of
all coordinate vector lengths. For multi-dimensional data, the ordering is
i-outer, j-inner (j varies fastest), matching Springsteel's physical array layout.

For a single variable `data` may be passed as a plain vector of function values; it is
reshaped to `(total_points, 1)`.

# Keyword arguments
- `mubar::Int=3`: Quadrature points per cell
- `samples::Symbol=:nodal`: `:nodal` or `:midpoint` (see above)
- `num_cells`: cell count for the i axis; `num_cells_i`/`_j`/`_k` for 2-D and 3-D.
  Defaults per the table above; setting it decouples the grid from the input
  resolution
- `l_q=2.0`: Filter length (scalar or Dict)
- `BCL`, `BCR`: i-dimension boundary conditions (default `CubicBSpline.R0`)
- `BCU`, `BCD`: j-dimension boundary conditions (2D/3D only)
- `BCB`, `BCT`: k-dimension boundary conditions (3D only)
- `vars::Vector{String}=String[]`: Variable names (auto-generated if empty)

Each BC argument takes either spelling — a `BoundaryConditions` struct (`DirichletBC()`,
`NeumannBC()`, `NaturalBC()`, …) or a legacy constant (`CubicBSpline.R0`) — applied to every
variable, or a `Dict` mapping variable names to per-variable BCs:

```julia
grid_from_regular_data(x, data; BCL = DirichletBC(), BCR = NeumannBC())
grid_from_regular_data(x, data; BCL = Dict("u" => DirichletBC(), "v" => CubicBSpline.R0))
```

# Returns

A `SpringsteelGrid` with physical data populated in derivative slot 1.
Derivative slots are filled with `NaN` — call `spectralTransform!` followed by
`gridTransform!` to compute derivatives.

See also: [`grid_from_netcdf`](@ref), [`interpolate_to_grid`](@ref)
"""
function grid_from_regular_data(x::AbstractVector{<:Real}, data::AbstractMatrix{<:Real};
        mubar::Int=3, l_q=2.0, samples::Union{Nothing, Symbol}=nothing,
        num_cells::Union{Nothing, Int}=nothing,
        BCL::BCSpec=CubicBSpline.R0, BCR::BCSpec=CubicBSpline.R0,
        vars::Vector{String}=String[])

    N = length(x)
    nvars = size(data, 2)

    samples = _resolve_samples(samples, (N,), mubar, num_cells !== nothing)
    h = _check_uniform_spacing(x)
    size(data, 1) == N || throw(ArgumentError(
        "data must have $(N) rows (matching length(x)), got $(size(data, 1))"))

    ncells, direct = _resolve_input_cells(N, mubar, samples, num_cells)
    xmin, xmax = _infer_domain_bounds(x, h, samples)
    quad = direct ? :regular : :gauss
    var_dict = _make_var_dict(vars, nvars)
    l_q_dict = _make_l_q_dict(l_q)

    gp = SpringsteelGridParameters(
        geometry  = "R",
        iMin      = xmin,
        iMax      = xmax,
        num_cells = ncells,
        mubar     = mubar,
        quadrature = quad,
        BCL       = _expand_bc(BCL, var_dict),
        BCR       = _expand_bc(BCR, var_dict),
        l_q       = l_q_dict,
        vars      = var_dict,
    )

    grid = createGrid(gp)

    # Copy function values into slot 1; fill derivative slots with NaN
    if direct
        grid.physical[:, :, 1] .= data
    else
        R = _nodal_resample_matrix(x, _axis_mish(xmin, xmax, ncells, mubar, quad))
        grid.physical[:, :, 1] .= R * data
    end
    for d in 2:size(grid.physical, 3)
        grid.physical[:, :, d] .= NaN
    end

    return grid
end

# Single-variable convenience: `data` given as a plain vector of function values rather
# than an (npoints, 1) matrix. `data` is always (total_points, nvars); one variable is
# the common case, and writing `reshape(data, :, 1)` at every call site is noise.
grid_from_regular_data(x::AbstractVector{<:Real}, data::AbstractVector{<:Real}; kwargs...) =
    grid_from_regular_data(x, reshape(data, :, 1); kwargs...)

# ── 2D grid_from_regular_data ────────────────────────────────────────────

function grid_from_regular_data(x::AbstractVector{<:Real}, y::AbstractVector{<:Real},
        data::AbstractMatrix{<:Real};
        mubar::Int=3, l_q=2.0, samples::Union{Nothing, Symbol}=nothing,
        num_cells_i::Union{Nothing, Int}=nothing,
        num_cells_j::Union{Nothing, Int}=nothing,
        BCL::BCSpec=CubicBSpline.R0, BCR::BCSpec=CubicBSpline.R0,
        BCU::BCSpec=CubicBSpline.R0, BCD::BCSpec=CubicBSpline.R0,
        vars::Vector{String}=String[])

    Nx, Ny = length(x), length(y)
    nvars = size(data, 2)

    samples = _resolve_samples(samples, (Nx, Ny), mubar,
                               num_cells_i !== nothing || num_cells_j !== nothing)
    hx = _check_uniform_spacing(x)
    hy = _check_uniform_spacing(y)
    size(data, 1) == Nx * Ny || throw(ArgumentError(
        "data must have $(Nx*Ny) rows (length(x)*length(y)), got $(size(data, 1))"))

    nci, direct_i = _resolve_input_cells(Nx, mubar, samples, num_cells_i)
    ncj, direct_j = _resolve_input_cells(Ny, mubar, samples, num_cells_j)
    direct = direct_i && direct_j
    xmin, xmax = _infer_domain_bounds(x, hx, samples)
    ymin, ymax = _infer_domain_bounds(y, hy, samples)
    quad = direct ? :regular : :gauss
    var_dict = _make_var_dict(vars, nvars)
    l_q_dict = _make_l_q_dict(l_q)

    gp = SpringsteelGridParameters(
        geometry    = "RR",
        iMin        = xmin,
        iMax        = xmax,
        num_cells_i = nci,
        mubar       = mubar,
        quadrature  = quad,
        BCL         = _expand_bc(BCL, var_dict),
        BCR         = _expand_bc(BCR, var_dict),
        jMin        = ymin,
        jMax        = ymax,
        num_cells_j = ncj,
        BCU         = _expand_bc(BCU, var_dict),
        BCD         = _expand_bc(BCD, var_dict),
        l_q         = l_q_dict,
        vars        = var_dict,
    )

    grid = createGrid(gp)

    if direct
        grid.physical[:, :, 1] .= data
    else
        Rx = _nodal_resample_matrix(x, _axis_mish(xmin, xmax, nci, mubar, quad))
        Ry = _nodal_resample_matrix(y, _axis_mish(ymin, ymax, ncj, mubar, quad))
        # Layout is i-outer / j-inner, so a column reshapes as (Ny, Nx).
        for v in 1:nvars
            A = reshape(Float64.(view(data, :, v)), Ny, Nx)
            grid.physical[:, v, 1] .= vec(Ry * A * transpose(Rx))
        end
    end
    for d in 2:size(grid.physical, 3)
        grid.physical[:, :, d] .= NaN
    end

    return grid
end

grid_from_regular_data(x::AbstractVector{<:Real}, y::AbstractVector{<:Real},
        data::AbstractVector{<:Real}; kwargs...) =
    grid_from_regular_data(x, y, reshape(data, :, 1); kwargs...)

# ── 3D grid_from_regular_data ────────────────────────────────────────────

function grid_from_regular_data(x::AbstractVector{<:Real}, y::AbstractVector{<:Real},
        z::AbstractVector{<:Real}, data::AbstractMatrix{<:Real};
        mubar::Int=3, l_q=2.0, samples::Union{Nothing, Symbol}=nothing,
        num_cells_i::Union{Nothing, Int}=nothing,
        num_cells_j::Union{Nothing, Int}=nothing,
        num_cells_k::Union{Nothing, Int}=nothing,
        BCL::BCSpec=CubicBSpline.R0, BCR::BCSpec=CubicBSpline.R0,
        BCU::BCSpec=CubicBSpline.R0, BCD::BCSpec=CubicBSpline.R0,
        BCB::BCSpec=CubicBSpline.R0, BCT::BCSpec=CubicBSpline.R0,
        vars::Vector{String}=String[])

    Nx, Ny, Nz = length(x), length(y), length(z)
    nvars = size(data, 2)

    samples = _resolve_samples(samples, (Nx, Ny, Nz), mubar,
                               num_cells_i !== nothing || num_cells_j !== nothing ||
                               num_cells_k !== nothing)
    hx = _check_uniform_spacing(x)
    hy = _check_uniform_spacing(y)
    hz = _check_uniform_spacing(z)
    size(data, 1) == Nx * Ny * Nz || throw(ArgumentError(
        "data must have $(Nx*Ny*Nz) rows, got $(size(data, 1))"))

    nci, di = _resolve_input_cells(Nx, mubar, samples, num_cells_i)
    ncj, dj = _resolve_input_cells(Ny, mubar, samples, num_cells_j)
    nck, dk = _resolve_input_cells(Nz, mubar, samples, num_cells_k)
    direct = di && dj && dk
    xmin, xmax = _infer_domain_bounds(x, hx, samples)
    ymin, ymax = _infer_domain_bounds(y, hy, samples)
    zmin, zmax = _infer_domain_bounds(z, hz, samples)
    quad = direct ? :regular : :gauss
    var_dict = _make_var_dict(vars, nvars)
    l_q_dict = _make_l_q_dict(l_q)

    gp = SpringsteelGridParameters(
        geometry    = "RRR",
        iMin        = xmin,
        iMax        = xmax,
        num_cells_i = nci,
        mubar       = mubar,
        quadrature  = quad,
        BCL         = _expand_bc(BCL, var_dict),
        BCR         = _expand_bc(BCR, var_dict),
        jMin        = ymin,
        jMax        = ymax,
        num_cells_j = ncj,
        BCU         = _expand_bc(BCU, var_dict),
        BCD         = _expand_bc(BCD, var_dict),
        kMin        = zmin,
        kMax        = zmax,
        num_cells_k = nck,
        BCB         = _expand_bc(BCB, var_dict),
        BCT         = _expand_bc(BCT, var_dict),
        l_q         = l_q_dict,
        vars        = var_dict,
    )

    grid = createGrid(gp)

    if direct
        grid.physical[:, :, 1] .= data
    else
        Rx = _nodal_resample_matrix(x, _axis_mish(xmin, xmax, nci, mubar, quad))
        Ry = _nodal_resample_matrix(y, _axis_mish(ymin, ymax, ncj, mubar, quad))
        Rz = _nodal_resample_matrix(z, _axis_mish(zmin, zmax, nck, mubar, quad))
        # Layout is k fastest, then j, then i, so a column reshapes as (Nz, Ny, Nx).
        for v in 1:nvars
            A = reshape(Float64.(view(data, :, v)), Nz, Ny, Nx)
            A = _apply_axis(A, Rz, 1)
            A = _apply_axis(A, Ry, 2)
            A = _apply_axis(A, Rx, 3)
            grid.physical[:, v, 1] .= vec(A)
        end
    end
    for d in 2:size(grid.physical, 3)
        grid.physical[:, :, d] .= NaN
    end

    return grid
end

grid_from_regular_data(x::AbstractVector{<:Real}, y::AbstractVector{<:Real},
        z::AbstractVector{<:Real}, data::AbstractVector{<:Real}; kwargs...) =
    grid_from_regular_data(x, y, z, reshape(data, :, 1); kwargs...)

# ── grid_from_netcdf ─────────────────────────────────────────────────────

"""
    grid_from_netcdf(filename::String; dim_names=nothing, var_names=nothing,
        time_index=nothing, kwargs...) -> SpringsteelGrid

Load regularly-spaced data from a NetCDF file into a CubicBSpline grid.

If `dim_names` is not specified, infers coordinate dimensions from the file
(variables whose names match dimension names, up to 3). If `var_names` is not
specified, reads every variable that is not a coordinate, a time axis, or
auxiliary metadata (0-dimensional `grid_mapping` scalars and non-numeric
variables are skipped).

# Time axis

A time axis is never a spatial dimension. It is detected, excluded from the grid
dimensions, and sliced out of each data variable at its own position in that
variable's dimension list. `time_index` selects the step (1-based):

- no time axis: `time_index` must be `nothing`;
- exactly one step: `time_index` is optional and defaults to that step;
- more than one step: `time_index` is **required** — a slice is never chosen
  silently.

An axis named `time`/`t` that carries no CF metadata is still excluded, with a
warning, rather than being fitted with a spline through time.

All remaining keyword arguments are forwarded to [`grid_from_regular_data`](@ref),
including `samples` and `num_cells`. The default `samples = :nodal` matches what
`write_netcdf` writes, so its output reads back with the cell count and domain
recovered exactly; pass `samples = :midpoint` for a file whose coordinates are cell
midpoints.

See also: [`grid_from_regular_data`](@ref), [`read_netcdf`](@ref)
"""
function grid_from_netcdf(filename::String;
        dim_names::Union{Nothing, Vector{String}}=nothing,
        var_names::Union{Nothing, Vector{String}}=nothing,
        time_index::Union{Nothing, Integer}=nothing,
        kwargs...)

    NCDataset(filename, "r") do ds
        # ── Snapshot the file's own dimensions ────────────────────────────
        # Used for the data-variable exclusion below: the test must be "is this a
        # coordinate variable in the FILE", not "is this one of the dims the
        # caller happened to name".
        file_dims = Dict{String, Int}()
        for (name, len) in ds.dim
            file_dims[name] = len
        end

        # ── Detect time axes ──────────────────────────────────────────────
        time_axes = NamedTuple[]
        for (name, _) in ds.dim
            t = _nc_time_axis(ds, name)
            t === nothing || push!(time_axes, t)
        end
        # A scalar (dimensionless) time variable has no entry in ds.dim, but would
        # otherwise be picked up as a data variable.
        for name in keys(ds)
            (haskey(file_dims, name) || ndims(ds[name]) != 0) && continue
            t = _nc_time_axis(ds, name)
            t === nothing || push!(time_axes, t)
        end

        dim_time = filter(t -> haskey(file_dims, t.name), time_axes)
        length(dim_time) <= 1 || throw(ArgumentError(
            "Multiple time dimensions found in $filename " *
            "($(join((t.name for t in dim_time), ", "))); grid_from_netcdf " *
            "supports at most one"))

        for t in time_axes
            t.cf && continue
            # maxlog=1 so a caller sweeping many files is told once, not once per
            # file. Safe for the tests: @test_logs builds its TestLogger with
            # respect_maxlog=false, so it still observes every occurrence.
            @warn "grid_from_netcdf: treating \"$(t.name)\" in $filename as a time " *
                  "axis on the strength of its name alone — it carries no CF time " *
                  "metadata (no `units = \"… since …\"`, `standard_name = \"time\"` " *
                  "or `axis = \"T\"`), so it decoded as plain numbers. It is " *
                  "excluded from the spatial dimensions rather than fitted with a " *
                  "spline through time. Add CF `units` if it is a time axis, or " *
                  "rename it if it is a spatial coordinate." maxlog=1
        end

        time_names = Set(t.name for t in time_axes)
        time_dim   = isempty(dim_time) ? nothing : dim_time[1].name

        # ── Identify coordinate dimensions ────────────────────────────────
        # Time is dropped here, before the rank check, so a 2-D + time file is a
        # 2-D grid rather than a rejected 3-D one.
        if dim_names === nothing
            # Iterate ds.dim rather than a Dict: dimension order determines the
            # i/j/k assignment, so file order must be preserved.
            dim_names_local = String[name for (name, _) in ds.dim
                                     if haskey(ds, name) && !(name in time_names)]
            isempty(dim_names_local) && throw(ArgumentError(
                "No spatial coordinate dimensions found in $filename"))
        else
            dim_names_local = String[n for n in dim_names if !(n in time_names)]
            if length(dim_names_local) != length(dim_names)
                why = Dict(t.name => t.evidence for t in time_axes)
                dropped = ["$n ($(get(why, n, "time axis")))"
                           for n in dim_names if n in time_names]
                @info "grid_from_netcdf: dropped $(join(dropped, ", ")) from " *
                      "`dim_names` — a time axis is not a spatial dimension. Select a " *
                      "step with `time_index`."
            end
            isempty(dim_names_local) && throw(ArgumentError(
                "`dim_names` contains only time axes; at least one spatial " *
                "dimension is required"))
        end

        ndims_spatial = length(dim_names_local)
        if ndims_spatial > 3
            throw(ArgumentError("At most 3 spatial dimensions supported, found " *
                "$ndims_spatial ($(join(dim_names_local, ", ")))"))
        end

        # ── Resolve the time slice ────────────────────────────────────────
        if time_dim === nothing
            time_index === nothing || throw(ArgumentError(
                "`time_index = $time_index` was given, but $filename has no time " *
                "dimension"))
            tstep = 0
        else
            nt = file_dims[time_dim]
            if time_index === nothing
                nt == 1 || throw(ArgumentError(
                    "$filename has $nt steps on time dimension \"$time_dim\" " *
                    "($(_nc_time_range(ds, time_dim))). grid_from_netcdf builds a " *
                    "single spatial grid — pass `time_index` in 1:$nt to choose a " *
                    "step."))
                tstep = 1
            else
                1 <= time_index <= nt || throw(ArgumentError(
                    "`time_index = $time_index` is out of range for time dimension " *
                    "\"$time_dim\" of $filename, which has $nt " *
                    "step$(nt == 1 ? "" : "s") (valid range 1:$nt)"))
                tstep = Int(time_index)
            end
        end

        # ── Read coordinate vectors ───────────────────────────────────────
        for name in dim_names_local
            haskey(ds, name) || throw(ArgumentError(
                "Dimension \"$name\" has no coordinate variable in $filename"))
            ndims(ds[name]) == 1 || throw(ArgumentError(
                "Coordinate variable \"$name\" is $(ndims(ds[name]))-dimensional; " *
                "grid_from_netcdf requires 1-D (rectilinear) coordinates"))
        end
        coords = [_nc_float64(Array(ds[name]), "coordinate variable \"$name\"")
                  for name in dim_names_local]

        # ── Identify data variables ───────────────────────────────────────
        if var_names === nothing
            var_names_local = String[]
            for name in keys(ds)
                haskey(file_dims, name) && continue   # any coordinate variable
                name in time_names      && continue   # scalar time variable
                v = ds[name]
                ndims(v) == 0           && continue   # crs / grid_mapping scalars
                nonmissingtype(eltype(v)) <: Real || continue
                push!(var_names_local, name)
            end
        else
            var_names_local = var_names
        end

        if isempty(var_names_local)
            throw(ArgumentError("No data variables found in $filename"))
        end

        # ── Read and reshape data ─────────────────────────────────────────
        coord_sizes = [length(c) for c in coords]
        total_points = prod(coord_sizes)
        nvars = length(var_names_local)
        data = zeros(Float64, total_points, nvars)

        for (vi, vname) in enumerate(var_names_local)
            haskey(ds, vname) || throw(ArgumentError(
                "Variable \"$vname\" not found in $filename"))
            v     = ds[vname]
            vdims = collect(dimnames(v))

            # Slice the chosen step out at the time dimension's position in THIS
            # variable's own dimension list — write_netcdf puts time first,
            # hand-built files often put it last. Done before the permutation
            # below, so that logic only ever sees spatial dimensions.
            if time_dim !== nothing && time_dim in vdims
                tpos = findfirst(==(time_dim), vdims)
                idx  = ntuple(d -> d == tpos ? tstep : Colon(), ndims(v))
                raw  = v[idx...]
                deleteat!(vdims, tpos)
            else
                raw = Array(v)
            end
            raw = _nc_float64(raw, "variable \"$vname\"")

            ndims(raw) == ndims_spatial || throw(ArgumentError(
                "Variable \"$vname\" is stored on ($(join(dimnames(v), ", "))), " *
                "leaving $(ndims(raw)) dimension(s) after the time slice, but " *
                "$ndims_spatial grid dimension(s) were requested " *
                "($(join(dim_names_local, ", ")))"))

            # Reorder the file's storage order into dim_names_local (i/j/k) order.
            # Identity when they already agree, so anything that loads today is
            # unaffected; without it a variable stored (y, x) is silently transposed.
            if vdims != dim_names_local
                Set(vdims) == Set(dim_names_local) || throw(ArgumentError(
                    "Variable \"$vname\" is stored on ($(join(vdims, ", "))), which " *
                    "does not match the grid dimensions " *
                    "($(join(dim_names_local, ", ")))"))
                raw = permutedims(raw,
                    [findfirst(==(n), vdims) for n in dim_names_local])
            end

            size(raw) == (coord_sizes...,) || throw(ArgumentError(
                "Variable \"$vname\" has size $(size(raw)) after slicing, but the " *
                "coordinates give $(Tuple(coord_sizes))"))

            # Permute from Julia column-major (1st dim fastest) to
            # Springsteel convention (last dim fastest / i-outer j-inner)
            if ndims_spatial == 1
                data[:, vi] .= vec(raw)
            elseif ndims_spatial == 2
                # Julia: raw[x, y] with x fastest
                # Springsteel: i-outer, j-inner → j fastest
                data[:, vi] .= vec(permutedims(raw, (2, 1)))
            elseif ndims_spatial == 3
                # Julia: raw[x, y, z] with x fastest
                # Springsteel: k fastest, then j, then i
                data[:, vi] .= vec(permutedims(raw, (3, 2, 1)))
            end
        end

        # ── Delegate to grid_from_regular_data ────────────────────────────
        # Merge var_names into kwargs (override any 'vars' the user passed)
        merged_kwargs = Dict{Symbol, Any}(kwargs...)
        merged_kwargs[:vars] = var_names_local

        if ndims_spatial == 1
            return grid_from_regular_data(coords[1], data; merged_kwargs...)
        elseif ndims_spatial == 2
            return grid_from_regular_data(coords[1], coords[2], data; merged_kwargs...)
        else
            return grid_from_regular_data(coords[1], coords[2], coords[3], data;
                merged_kwargs...)
        end
    end
end


# ════════════════════════════════════════════════════════════════════════════
# Layer 2: Same-Geometry Interpolation
# ════════════════════════════════════════════════════════════════════════════

# ── Variable matching ────────────────────────────────────────────────────

"""
    _match_vars(source_vars::Dict, target_vars::Dict, requested) -> Vector{Tuple{String,String}}

Find variables present in both source and target grids. Returns a vector of
`(source_name, target_name)` pairs. Warns about unmatched variables.

If `requested` is `nothing`, matches all common variables. If a vector of names,
only matches those names.
"""
function _match_vars(source_vars::Dict, target_vars::Dict, requested)
    source_names = Set(keys(source_vars))
    target_names = Set(keys(target_vars))

    if requested === nothing
        common = intersect(source_names, target_names)
    else
        requested_set = Set(requested)
        common = intersect(requested_set, source_names, target_names)
        missing_src = setdiff(intersect(requested_set, target_names), source_names)
        if !isempty(missing_src)
            @warn "Requested variables not found in source grid: $(collect(missing_src))"
        end
    end

    unmatched_target = setdiff(target_names, source_names)
    if !isempty(unmatched_target) && requested === nothing
        @warn "Target variables not in source grid (will be NaN): $(collect(unmatched_target))"
    end

    return [(name, name) for name in sort(collect(common))]
end

# ── Bounds checking ──────────────────────────────────────────────────────

"""
    _check_bounds_1d(xmin, xmax, points) -> BitVector

Return a mask where `true` indicates the point is within `[xmin, xmax]`.
"""
function _check_bounds_1d(xmin::Float64, xmax::Float64, points::AbstractVector{Float64})
    return (points .>= xmin) .& (points .<= xmax)
end

"""
    _apply_oob!(result, mask, out_of_bounds)

Apply out-of-bounds handling to `result` based on `mask` (true = in bounds).
"""
function _apply_oob!(result::AbstractVector{Float64}, mask::BitVector, out_of_bounds)
    all(mask) && return
    if out_of_bounds === :error
        n_oob = count(.!mask)
        throw(DomainError(n_oob, "$n_oob target points are outside the source domain"))
    elseif out_of_bounds === :nan
        result[.!mask] .= NaN
    else
        result[.!mask] .= Float64(out_of_bounds)
    end
end

# ── Core interpolation ───────────────────────────────────────────────────

"""
    interpolate_to_grid(source::SpringsteelGrid, target::SpringsteelGrid;
        vars=nothing, out_of_bounds=:nan, coordinate_map=nothing) -> Matrix{Float64}

Evaluate the source grid's spectral representation at the target grid's
physical points. Both grids must have the same geometry and basis types.

The source grid must have valid spectral coefficients — call
`spectralTransform!(source)` before interpolation.

# Arguments
- `source`: Source grid with populated `spectral` array
- `target`: Target grid defining the evaluation points
- `vars`: Variable names to interpolate (default: all common variables)
- `out_of_bounds`: How to handle target points outside the source domain.
  `:nan` (default), `:error`, or a numeric fill value.
- `coordinate_map`: optional function `(target_coords...) -> (source_coords...)`, called
  with the coordinates of one target point (a moved origin, a rotation). The source is then
  evaluated at the mapped points.

# Returns
`Matrix{Float64}` of size `(target_phys_dim, n_target_vars)` with interpolated
function values. Unmatched target variables are filled with `NaN`.

See also: [`interpolate_to_grid!`](@ref), [`grid_from_regular_data`](@ref)
"""
function interpolate_to_grid(source::SpringsteelGrid{G,I,J,K},
                             target::SpringsteelGrid{G,I,J,K};
                             vars=nothing, out_of_bounds=:nan,
                             coordinate_map=nothing) where {G,I,J,K}

    # If a coordinate_map is provided, use the unstructured cross-geometry path
    if coordinate_map !== nothing
        t_pts = getGridpoints(target)
        src_pts = _map_points(coordinate_map, t_pts)
        sgp = source.params; tgp = target.params
        nvars_t = length(tgp.vars)
        phys_dim_t = size(target.physical, 1)
        result = fill(NaN, phys_dim_t, nvars_t)
        matched = _match_vars(sgp.vars, tgp.vars, vars)
        isempty(matched) && return result
        src_var_names = [sname for (sname, _) in matched]
        src_result = evaluate_unstructured(source, src_pts;
                                            vars=src_var_names, out_of_bounds=out_of_bounds)
        for (sname, tname) in matched
            sv = sgp.vars[sname]; tv = tgp.vars[tname]
            result[:, tv] .= src_result[:, sv]
        end
        return result
    end

    sgp = source.params
    tgp = target.params
    nvars_t = length(tgp.vars)
    phys_dim_t = size(target.physical, 1)

    result = fill(NaN, phys_dim_t, nvars_t)
    matched = _match_vars(sgp.vars, tgp.vars, vars)

    if isempty(matched)
        @warn "No matching variables found between source and target grids"
        return result
    end

    # Determine dimensionality
    i_active = !(source.ibasis isa NoBasisArray)
    j_active = !(source.jbasis isa NoBasisArray)
    k_active = !(source.kbasis isa NoBasisArray)

    if i_active && !j_active && !k_active
        _interpolate_1d!(result, source, target, matched, out_of_bounds)
    elseif i_active && j_active && !k_active
        # `_interpolate_2d_ij!` assumes the tensor layout of RR: one i-spline per j-mode and
        # one j-axis for every i. RL and SL have three shared radial splines (each
        # wavenumber's border in the registry) and rings of different length.
        if source.jbasis isa FourierBasisArray
            _interpolate_via_unstructured!(result, source, target, matched, out_of_bounds)
        else
            _interpolate_2d_ij!(result, source, target, matched, out_of_bounds)
        end
    elseif i_active && !j_active && k_active
        # `_interpolate_2d_ik!` is the RZ (Chebyshev k) tensor path. A spline k (RiRk) goes
        # through `evaluate_unstructured`, which carries the RiRk transform's positivity
        # bounds and R1T1X wall data.
        if source.kbasis isa SplineBasisArray
            _interpolate_via_unstructured!(result, source, target, matched, out_of_bounds)
        else
            _interpolate_2d_ik!(result, source, target, matched, out_of_bounds)
        end
    elseif i_active && j_active && k_active
        # `_interpolate_3d!` assumes the RRR (Spline×Spline×Spline) tensor-product
        # spectral layout. Cylindrical / spherical 3D grids (RLZ/SLZ/RLR/SLR)
        # have a Fourier j-direction with z-major × wavenumber-interleaved
        # layout; route those through the unstructured eval path instead.
        if source.jbasis isa FourierBasisArray
            _interpolate_via_unstructured!(result, source, target, matched, out_of_bounds)
        else
            _interpolate_3d!(result, source, target, matched, out_of_bounds)
        end
    else
        throw(ArgumentError("Unsupported grid dimensionality for interpolation"))
    end

    return result
end

# Generic same-geometry interpolation that uses `evaluate_unstructured` on
# the target's mish points. Works for any geometry where evaluate_unstructured
# is implemented (1D/2D/3D Cartesian, RL, SL, RLZ, SLZ, RLR, SLR).
function _interpolate_via_unstructured!(result::Matrix{Float64},
                                         source::SpringsteelGrid,
                                         target::SpringsteelGrid,
                                         matched::Vector{Tuple{String,String}},
                                         out_of_bounds)
    sgp = source.params
    tgp = target.params
    t_pts = getGridpoints(target)
    src_var_names = String[sname for (sname, _) in matched]
    src_result = evaluate_unstructured(source, t_pts;
                                        vars=src_var_names, out_of_bounds=out_of_bounds)
    for (sname, tname) in matched
        sv = sgp.vars[sname]; tv = tgp.vars[tname]
        result[:, tv] .= src_result[:, sv]
    end
    return nothing
end

"""
    interpolate_to_grid!(source::SpringsteelGrid, target::SpringsteelGrid;
        vars=nothing, out_of_bounds=:nan, coordinate_map=nothing) -> SpringsteelGrid

Like [`interpolate_to_grid`](@ref), but writes the interpolated values directly
into `target.physical[:, :, 1]`. Derivative slots for interpolated variables are
filled with `NaN` to indicate they need recomputation via `spectralTransform!`
followed by `gridTransform!`.

Returns the modified `target` grid.
"""
function interpolate_to_grid!(source::SpringsteelGrid{G,I,J,K},
                              target::SpringsteelGrid{G,I,J,K};
                              vars=nothing, out_of_bounds=:nan,
                              coordinate_map=nothing) where {G,I,J,K}

    result = interpolate_to_grid(source, target; vars=vars, out_of_bounds=out_of_bounds,
                                 coordinate_map=coordinate_map)

    # Copy interpolated values into target physical array
    matched = _match_vars(source.params.vars, target.params.vars, vars)
    for (_, tname) in matched
        tv = target.params.vars[tname]
        target.physical[:, tv, 1] .= result[:, tv]
        # Set derivative slots to NaN for recomputation
        for d in 2:size(target.physical, 3)
            target.physical[:, tv, d] .= NaN
        end
    end

    return target
end

# ── 1D interpolation (spline only) ───────────────────────────────────────

function _interpolate_1d!(result::Matrix{Float64},
                          source::SpringsteelGrid, target::SpringsteelGrid,
                          matched::Vector{Tuple{String,String}}, out_of_bounds)

    sgp = source.params
    tgp = target.params

    # Get target evaluation points
    t_pts = collect(Float64, getGridpoints(target))

    # Bounds mask for spline dimension
    mask = _check_bounds_1d(sgp.iMin, sgp.iMax, t_pts)

    # Check for error mode upfront
    if out_of_bounds === :error && !all(mask)
        n_oob = count(.!mask)
        throw(DomainError(n_oob, "$n_oob target points are outside the source domain"))
    end

    # Only evaluate at in-bounds points to avoid spline domain errors
    ib_indices = findall(mask)
    pts_ib = t_pts[ib_indices]

    for (sname, tname) in matched
        sv = sgp.vars[sname]
        tv = tgp.vars[tname]

        sp = source.ibasis.data[1, sv]
        sp.b .= view(source.spectral, :, sv)
        SAtransform!(sp)

        if !isempty(pts_ib)
            u_ib = zeros(Float64, length(pts_ib))
            SItransform(sp, pts_ib, u_ib)
            for (k, idx) in enumerate(ib_indices)
                result[idx, tv] = u_ib[k]
            end
        end

        # Fill OOB values
        if !all(mask)
            fill_val = out_of_bounds === :nan ? NaN : Float64(out_of_bounds)
            for idx in findall(.!mask)
                result[idx, tv] = fill_val
            end
        end
    end
end

# ── 2D interpolation (i + j dimensions) ─────────────────────────────────

function _interpolate_2d_ij!(result::Matrix{Float64},
                             source::SpringsteelGrid, target::SpringsteelGrid,
                             matched::Vector{Tuple{String,String}}, out_of_bounds)

    sgp = source.params
    tgp = target.params
    b_iDim = sgp.b_iDim
    b_jDim = sgp.b_jDim

    # Get target evaluation points per dimension
    t_i_pts = _get_dim_points(target, :i)
    t_j_pts = _get_dim_points(target, :j)
    n_i = length(t_i_pts)
    n_j = length(t_j_pts)

    # Bounds checking for spline dimensions
    i_mask = _check_bounds_1d(sgp.iMin, sgp.iMax, t_i_pts)
    clamp!(t_i_pts, sgp.iMin, sgp.iMax)      # masked points: evaluable, then overwritten
    j_is_spline = source.jbasis isa SplineBasisArray
    j_mask = j_is_spline ? _check_bounds_1d(sgp.jMin, sgp.jMax, t_j_pts) : trues(n_j)
    j_is_spline && clamp!(t_j_pts, sgp.jMin, sgp.jMax)

    for (sname, tname) in matched
        sv = sgp.vars[sname]
        tv = tgp.vars[tname]

        ibuf = zeros(Float64, n_i, b_jDim)

        # Step 1: i-direction evaluation at target i-points for each j-mode
        for l in 1:b_jDim
            r1 = (l - 1) * b_iDim + 1
            r2 = r1 + b_iDim - 1
            sp = source.ibasis.data[_ibasis_index(source, l, sv)...]
            sp.b .= view(source.spectral, r1:r2, sv)
            SAtransform!(sp)
            SItransform(sp, t_i_pts, view(ibuf, :, l))
        end

        # Step 2: j-direction evaluation at target j-points for each i output
        tmp = zeros(Float64, n_j)
        for xi in 1:n_i
            _eval_jdim!(source, ibuf, xi, sv, t_j_pts, tmp)

            flat = (xi - 1) * n_j + 1
            for ji in 1:n_j
                in_bounds = i_mask[xi] && j_mask[ji]
                if in_bounds
                    result[flat + ji - 1, tv] = tmp[ji]
                else
                    _set_oob_val!(result, flat + ji - 1, tv, out_of_bounds)
                end
            end
        end
    end
end

# ── 2D interpolation (i + k dimensions, e.g. RZ) ────────────────────────

function _interpolate_2d_ik!(result::Matrix{Float64},
                             source::SpringsteelGrid, target::SpringsteelGrid,
                             matched::Vector{Tuple{String,String}}, out_of_bounds)

    sgp = source.params
    tgp = target.params
    b_iDim = sgp.b_iDim
    b_kDim = sgp.b_kDim

    t_i_pts = _get_dim_points(target, :i)
    t_k_pts = _get_dim_points(target, :k)
    n_i = length(t_i_pts)
    n_k = length(t_k_pts)

    i_mask = _check_bounds_1d(sgp.iMin, sgp.iMax, t_i_pts)
    clamp!(t_i_pts, sgp.iMin, sgp.iMax)      # masked points: evaluable, then overwritten
    k_mask = _check_bounds_1d(sgp.kMin, sgp.kMax, t_k_pts)
    clamp!(t_k_pts, sgp.kMin, sgp.kMax)

    for (sname, tname) in matched
        sv = sgp.vars[sname]
        tv = tgp.vars[tname]

        ibuf = zeros(Float64, n_i, b_kDim)

        # Step 1: i-direction spline evaluation for each k-mode
        for z in 1:b_kDim
            r1 = (z - 1) * b_iDim + 1
            r2 = r1 + b_iDim - 1
            sp = source.ibasis.data[z, sv]
            sp.b .= view(source.spectral, r1:r2, sv)
            SAtransform!(sp)
            SItransform(sp, t_i_pts, view(ibuf, :, z))
        end

        # Step 2: k-direction Chebyshev evaluation for each i output
        cheb_col = source.kbasis.data[sv]
        tmp = zeros(Float64, n_k)
        for xi in 1:n_i
            # Set Chebyshev b-coefficients from ibuf
            for z in 1:b_kDim
                cheb_col.b[z] = ibuf[xi, z]
            end
            CAtransform!(cheb_col)
            _cheb_eval_pts!(cheb_col, t_k_pts, tmp)

            flat = (xi - 1) * n_k + 1
            for ki in 1:n_k
                in_bounds = i_mask[xi] && k_mask[ki]
                if in_bounds
                    result[flat + ki - 1, tv] = tmp[ki]
                else
                    _set_oob_val!(result, flat + ki - 1, tv, out_of_bounds)
                end
            end
        end
    end
end

# ── 3D interpolation (i + j + k dimensions) ─────────────────────────────

function _interpolate_3d!(result::Matrix{Float64},
                          source::SpringsteelGrid, target::SpringsteelGrid,
                          matched::Vector{Tuple{String,String}}, out_of_bounds)

    sgp = source.params
    tgp = target.params
    b_iDim = sgp.b_iDim
    b_jDim = sgp.b_jDim
    b_kDim = sgp.b_kDim

    t_i_pts = _get_dim_points(target, :i)
    t_j_pts = _get_dim_points(target, :j)
    t_k_pts = _get_dim_points(target, :k)
    n_i = length(t_i_pts)
    n_j = length(t_j_pts)
    n_k = length(t_k_pts)

    i_mask = _check_bounds_1d(sgp.iMin, sgp.iMax, t_i_pts)
    clamp!(t_i_pts, sgp.iMin, sgp.iMax)      # masked points: evaluable, then overwritten
    j_is_spline = source.jbasis isa SplineBasisArray
    j_mask = j_is_spline ? _check_bounds_1d(sgp.jMin, sgp.jMax, t_j_pts) : trues(n_j)
    j_is_spline && clamp!(t_j_pts, sgp.jMin, sgp.jMax)
    k_is_spline = source.kbasis isa SplineBasisArray
    k_mask = k_is_spline ? _check_bounds_1d(sgp.kMin, sgp.kMax, t_k_pts) : trues(n_k)
    k_is_spline && clamp!(t_k_pts, sgp.kMin, sgp.kMax)

    for (sname, tname) in matched
        sv = sgp.vars[sname]
        tv = tgp.vars[tname]

        # Step 1: i-direction evaluation → ibuf[n_i, b_jDim, b_kDim]
        ibuf = zeros(Float64, n_i, b_jDim * b_kDim)
        for jk in 1:(b_jDim * b_kDim)
            r1 = (jk - 1) * b_iDim + 1
            r2 = r1 + b_iDim - 1
            # `jk` counts spectral blocks, j fastest; `_get_ibasis_3d` counts k fastest. Each
            # mode's i-spline carries that mode's own border.
            kz, jl = divrem(jk - 1, b_jDim)
            sp = _get_ibasis_3d(source, jl * b_kDim + kz + 1, sv)
            sp.b .= view(source.spectral, r1:r2, sv)
            SAtransform!(sp)
            SItransform(sp, t_i_pts, view(ibuf, :, jk))
        end

        # Step 2: j-direction evaluation → jbuf[n_i, n_j, b_kDim]
        jbuf = zeros(Float64, n_i, n_j, b_kDim)
        tmp_j = zeros(Float64, n_j)
        j_coeffs = zeros(Float64, b_jDim)
        for xi in 1:n_i
            for kz in 1:b_kDim
                # Extract j-direction coefficients for this (i-point, k-mode)
                for jl in 1:b_jDim
                    jk = (kz - 1) * b_jDim + jl  # spectral layout: k-outer, j-inner
                    j_coeffs[jl] = ibuf[xi, jk]
                end
                _eval_jdim_coeffs!(source, j_coeffs, sv, t_j_pts, tmp_j)
                jbuf[xi, :, kz] .= tmp_j
            end
        end

        # Step 3: k-direction evaluation → result
        tmp_k = zeros(Float64, n_k)
        for xi in 1:n_i
            for ji in 1:n_j
                _eval_kdim_coeffs!(source, view(jbuf, xi, ji, :), sv, t_k_pts, tmp_k)

                for ki in 1:n_k
                    flat = (xi - 1) * n_j * n_k + (ji - 1) * n_k + ki
                    in_bounds = i_mask[xi] && j_mask[ji] && k_mask[ki]
                    if in_bounds
                        result[flat, tv] = tmp_k[ki]
                    else
                        _set_oob_val!(result, flat, tv, out_of_bounds)
                    end
                end
            end
        end
    end
end

# ── Dimension helpers ────────────────────────────────────────────────────

"""Get per-dimension mish points from a target grid."""
function _get_dim_points(grid::SpringsteelGrid, dim::Symbol)
    if dim == :i
        return collect(Float64, grid.ibasis.data[1].mishPoints)
    elseif dim == :j
        return collect(Float64, grid.jbasis.data[1].mishPoints)
    elseif dim == :k
        return collect(Float64, grid.kbasis.data[1].mishPoints)
    end
end

"""Index helper for ibasis arrays (handles different dimensionalities)."""
function _ibasis_index(grid::SpringsteelGrid, l::Int, v::Int)
    if ndims(grid.ibasis.data) == 2
        return (l, v)
    else
        return (l, 1, v)  # 3D: ibasis.data[j_mode, k_mode, var]
    end
end

"""Get i-basis object for 3D grids where ibasis.data[j, k, v]."""
function _get_ibasis_3d(source::SpringsteelGrid, jk::Int, sv::Int)
    if ndims(source.ibasis.data) == 3
        b_kDim = source.params.b_kDim
        jl = div(jk - 1, b_kDim) + 1
        kz = mod(jk - 1, b_kDim) + 1
        return source.ibasis.data[jl, kz, sv]
    else
        return source.ibasis.data[jk, sv]
    end
end

"""Get a scratch Spline1D from jbasis.data, handling 2D and 3D storage."""
function _get_jbasis_scratch(source::SpringsteelGrid, sv::Int)
    if ndims(source.jbasis.data) == 3
        return source.jbasis.data[1, 1, sv]
    else
        return source.jbasis.data[1, sv]
    end
end

"""Get a scratch Spline1D from kbasis.data, handling 2D and 3D storage."""
function _get_kbasis_scratch(source::SpringsteelGrid, sv::Int)
    nd = ndims(source.kbasis.data)
    if nd == 3
        return source.kbasis.data[1, 1, sv]
    elseif nd == 2
        return source.kbasis.data[1, sv]
    else
        # RiRk: one shared k-spline per variable (a Vector); `data[1, sv]` was a
        # BoundsError for every variable but the first.
        return source.kbasis.data[sv]
    end
end

"""Evaluate j-direction from intermediate buffer row."""
function _eval_jdim!(source::SpringsteelGrid, ibuf::Matrix{Float64},
                     xi::Int, sv::Int, t_j_pts::Vector{Float64},
                     out::Vector{Float64})
    if source.jbasis isa SplineBasisArray
        # Spline j-direction: set b-coefficients, B→A, evaluate
        scratch = _get_jbasis_scratch(source, sv)
        b_jDim = source.params.b_jDim
        for l in 1:b_jDim
            scratch.b[l] = ibuf[xi, l]
        end
        SAtransform!(scratch)
        SItransform(scratch, t_j_pts, out)
    elseif source.jbasis isa FourierBasisArray
        # Fourier j-direction: direct series evaluation from b-coefficients
        _fourier_eval_bcoeffs!(source.jbasis.data[1, sv].params,
                               view(ibuf, xi, :), t_j_pts, out)
    end
end

"""Evaluate j-direction from coefficient vector."""
function _eval_jdim_coeffs!(source::SpringsteelGrid, coeffs::Vector{Float64},
                            sv::Int, t_j_pts::Vector{Float64},
                            out::Vector{Float64})
    if source.jbasis isa SplineBasisArray
        scratch = _get_jbasis_scratch(source, sv)
        for l in eachindex(coeffs)
            scratch.b[l] = coeffs[l]
        end
        SAtransform!(scratch)
        SItransform(scratch, t_j_pts, out)
    elseif source.jbasis isa FourierBasisArray
        _fourier_eval_bcoeffs!(source.jbasis.data[1, sv].params,
                               coeffs, t_j_pts, out)
    end
end

"""Evaluate k-direction from coefficient vector."""
function _eval_kdim_coeffs!(source::SpringsteelGrid, coeffs::AbstractVector{Float64},
                            sv::Int, t_k_pts::Vector{Float64},
                            out::Vector{Float64})
    if source.kbasis isa SplineBasisArray
        scratch = _get_kbasis_scratch(source, sv)
        for l in eachindex(coeffs)
            scratch.b[l] = coeffs[l]
        end
        SAtransform!(scratch)
        SItransform(scratch, t_k_pts, out)
    elseif source.kbasis isa ChebyshevBasisArray
        col = source.kbasis.data[sv]
        b_kDim = source.params.b_kDim
        for z in 1:b_kDim
            col.b[z] = coeffs[z]
        end
        CAtransform!(col)
        _cheb_eval_pts!(col, t_k_pts, out)
    end
end

"""Direct Fourier series evaluation from b-coefficients at arbitrary points."""
function _fourier_eval_bcoeffs!(fp::Fourier.FourierParameters,
                                b::AbstractVector{Float64},
                                pts::Vector{Float64},
                                out::Vector{Float64})
    for i in eachindex(pts)
        θ = pts[i]
        val = b[1]
        for k = 1:fp.kmax
            val += 2.0 * b[k+1] * cos(k * θ) - 2.0 * b[fp.bDim-k+1] * sin(k * θ)
        end
        out[i] = val
    end
end

"""Set out-of-bounds value in result matrix."""
function _set_oob_val!(result::Matrix{Float64}, idx::Int, col::Int, out_of_bounds)
    if out_of_bounds === :error
        throw(DomainError(idx, "Target point at index $idx is outside the source domain"))
    elseif out_of_bounds === :nan
        result[idx, col] = NaN
    else
        result[idx, col] = Float64(out_of_bounds)
    end
end


# ════════════════════════════════════════════════════════════════════════════
# Layer 3: Cross-Geometry Interpolation
# ════════════════════════════════════════════════════════════════════════════

# ── Coordinate Mapping Functions ──────────────────────────────────────────

"""
    cartesian_to_cylindrical(x, y) -> (r, λ)

Map 2D Cartesian `(x, y)` to cylindrical `(r, λ)` with `λ ∈ [0, 2π)`.
"""
function cartesian_to_cylindrical(x::Float64, y::Float64)
    r = sqrt(x^2 + y^2)
    λ = mod(atan(y, x), 2π)
    return (r, λ)
end

"""
    cylindrical_to_cartesian(r, λ) -> (x, y)

Map cylindrical `(r, λ)` to 2D Cartesian `(x, y)`.
"""
function cylindrical_to_cartesian(r::Float64, λ::Float64)
    return (r * cos(λ), r * sin(λ))
end

"""
    cartesian_to_cylindrical_3d(x, y, z) -> (r, λ, z)

Map 3D Cartesian `(x, y, z)` to cylindrical `(r, λ, z)` with `λ ∈ [0, 2π)`.
"""
function cartesian_to_cylindrical_3d(x::Float64, y::Float64, z::Float64)
    r, λ = cartesian_to_cylindrical(x, y)
    return (r, λ, z)
end

"""
    cylindrical_to_cartesian_3d(r, λ, z) -> (x, y, z)

Map cylindrical `(r, λ, z)` to 3D Cartesian `(x, y, z)`.
"""
function cylindrical_to_cartesian_3d(r::Float64, λ::Float64, z::Float64)
    x, y = cylindrical_to_cartesian(r, λ)
    return (x, y, z)
end

"""
    cartesian_to_spherical(x, y, z) -> (R, θ, φ)

Map 3D Cartesian `(x, y, z)` to spherical `(R, θ, φ)` where `θ` is colatitude
`[0, π]` and `φ` is azimuth `[0, 2π)`.
"""
function cartesian_to_spherical(x::Float64, y::Float64, z::Float64)
    R = sqrt(x^2 + y^2 + z^2)
    θ = acos(clamp(z / max(R, eps()), -1.0, 1.0))
    φ = mod(atan(y, x), 2π)
    return (R, θ, φ)
end

"""
    spherical_to_cartesian(R, θ, φ) -> (x, y, z)

Map spherical `(R, θ, φ)` to 3D Cartesian `(x, y, z)`.
`θ` is colatitude, `φ` is azimuth.
"""
function spherical_to_cartesian(R::Float64, θ::Float64, φ::Float64)
    x = R * sin(θ) * cos(φ)
    y = R * sin(θ) * sin(φ)
    z = R * cos(θ)
    return (x, y, z)
end

"""
    cylindrical_to_spherical(r, λ, z) -> (R, θ, φ)

Map cylindrical `(r, λ, z)` to spherical `(R, θ, φ)`.
Azimuth is preserved: `φ = λ`.
"""
function cylindrical_to_spherical(r::Float64, λ::Float64, z::Float64)
    R = sqrt(r^2 + z^2)
    θ = acos(clamp(z / max(R, eps()), -1.0, 1.0))
    return (R, θ, λ)
end

"""
    spherical_to_cylindrical(R, θ, φ) -> (r, λ, z)

Map spherical `(R, θ, φ)` to cylindrical `(r, λ, z)`.
Azimuth is preserved: `λ = φ`.
"""
function spherical_to_cylindrical(R::Float64, θ::Float64, φ::Float64)
    r = R * sin(θ)
    z = R * cos(θ)
    return (r, φ, z)
end

# ── Lat/lon convenience functions ─────────────────────────────────────────

"""
    latlon_to_spherical(lon_deg, lat_deg) -> (θ, λ)

Convert geographic `(longitude, latitude)` in degrees to spherical
`(θ colatitude, λ azimuth)` in radians. `θ ∈ [0, π]`, `λ ∈ [0, 2π)`.
"""
function latlon_to_spherical(lon_deg::Float64, lat_deg::Float64)
    θ = deg2rad(90.0 - lat_deg)
    λ = deg2rad(mod(lon_deg, 360.0))
    return (θ, λ)
end

"""
    spherical_to_latlon(θ, λ) -> (lon_deg, lat_deg)

Convert spherical `(θ colatitude, λ azimuth)` in radians to geographic
`(longitude, latitude)` in degrees.
"""
function spherical_to_latlon(θ::Float64, λ::Float64)
    lat_deg = 90.0 - rad2deg(θ)
    lon_deg = rad2deg(λ)
    return (lon_deg, lat_deg)
end

# ── Mapping selection ─────────────────────────────────────────────────────

"""
    _get_cross_geometry_map(source, target, user_map) -> Function

Select the inverse coordinate mapping (target coords → source coords).
Uses `user_map` if provided, otherwise looks up a default based on geometry.
"""
function _get_cross_geometry_map(source::SpringsteelGrid, target::SpringsteelGrid,
                                  user_map)
    user_map !== nothing && return user_map

    SG = typeof(source).parameters[1]   # source geometry type
    TG = typeof(target).parameters[1]   # target geometry type

    s_ndims = _grid_ndims(source)
    t_ndims = _grid_ndims(target)

    # Cart <-> Cyl
    if SG === CartesianGeometry && TG === CylindricalGeometry
        if t_ndims == 2
            return (r, λ) -> cylindrical_to_cartesian(r, λ)
        else
            return (r, λ, z) -> cylindrical_to_cartesian_3d(r, λ, z)
        end
    elseif SG === CylindricalGeometry && TG === CartesianGeometry
        if t_ndims == 2
            return (x, y) -> cartesian_to_cylindrical(x, y)
        else
            return (x, y, z) -> cartesian_to_cylindrical_3d(x, y, z)
        end

    # Cart <-> Sph (3D only has natural default)
    # SLZ coordinate ordering: (θ=colatitude, λ=azimuth, z_R=radius/altitude)
    elseif SG === CartesianGeometry && TG === SphericalGeometry
        if t_ndims == 3
            # target SLZ (θ, λ, z_R) → source Cart (x, y, z)
            return (θ, λ, z_R) -> spherical_to_cartesian(z_R, θ, λ)
        else
            throw(ArgumentError(
                "No default coordinate mapping for 2D Cartesian → Spherical. " *
                "Provide a `coordinate_map` function, e.g. " *
                "`coordinate_map = (θ, λ) -> spherical_to_latlon(θ, λ)` " *
                "for lat/lon source grids."))
        end
    elseif SG === SphericalGeometry && TG === CartesianGeometry
        if s_ndims == 3
            # target Cart (x, y, z) → source SLZ (θ, λ, z_R)
            return (x, y, z) -> begin
                R, θ, φ = cartesian_to_spherical(x, y, z)
                (θ, φ, R)
            end
        else
            throw(ArgumentError(
                "No default coordinate mapping for 2D Spherical → Cartesian. " *
                "Provide a `coordinate_map` function specifying the projection."))
        end

    # Cyl <-> Sph
    elseif SG === CylindricalGeometry && TG === SphericalGeometry
        if t_ndims == 3
            # target SLZ (θ, λ, z_R) → source RLZ (r, λ_cyl, z_cyl)
            return (θ, λ, z_R) -> spherical_to_cylindrical(z_R, θ, λ)
        else
            throw(ArgumentError(
                "No default coordinate mapping for 2D Cylindrical → Spherical. " *
                "Provide a `coordinate_map` function."))
        end
    elseif SG === SphericalGeometry && TG === CylindricalGeometry
        if s_ndims == 3
            # target RLZ (r, λ, z) → source SLZ (θ, λ, z_R)
            return (r, λ, z) -> begin
                R, θ, φ = cylindrical_to_spherical(r, λ, z)
                (θ, φ, R)
            end
        else
            throw(ArgumentError(
                "No default coordinate mapping for 2D Spherical → Cylindrical. " *
                "Provide a `coordinate_map` function."))
        end

    else
        throw(ArgumentError(
            "No coordinate mapping available for $(SG) → $(TG). " *
            "Provide a `coordinate_map` function."))
    end
end

"""Count active dimensions of a grid."""
function _grid_ndims(grid::SpringsteelGrid)
    n = 0
    !(grid.ibasis isa NoBasisArray) && (n += 1)
    !(grid.jbasis isa NoBasisArray) && (n += 1)
    !(grid.kbasis isa NoBasisArray) && (n += 1)
    return n
end

# ── N-dimensional bounds checking ─────────────────────────────────────────

"""
    _check_bounds_nd(source::SpringsteelGrid, pts::AbstractMatrix{Float64}) -> BitVector

Check which points are within the source grid domain. Spline and Chebyshev
dimensions are bounded by `[min, max]`; Fourier dimensions are periodic
(always in bounds).
"""
function _check_bounds_nd(source::SpringsteelGrid, pts::AbstractMatrix{Float64})
    sgp = source.params
    mask = trues(size(pts, 1))
    col = 1

    if !(source.ibasis isa NoBasisArray)
        if source.ibasis isa SplineBasisArray
            mask .&= (pts[:, col] .>= sgp.iMin) .& (pts[:, col] .<= sgp.iMax)
        elseif source.ibasis isa ChebyshevBasisArray
            mask .&= (pts[:, col] .>= sgp.iMin) .& (pts[:, col] .<= sgp.iMax)
        end
        # FourierBasisArray: periodic, always in bounds
        col += 1
    end

    if !(source.jbasis isa NoBasisArray)
        if source.jbasis isa SplineBasisArray
            mask .&= (pts[:, col] .>= sgp.jMin) .& (pts[:, col] .<= sgp.jMax)
        elseif source.jbasis isa ChebyshevBasisArray
            mask .&= (pts[:, col] .>= sgp.jMin) .& (pts[:, col] .<= sgp.jMax)
        end
        col += 1
    end

    if !(source.kbasis isa NoBasisArray)
        if source.kbasis isa SplineBasisArray
            mask .&= (pts[:, col] .>= sgp.kMin) .& (pts[:, col] .<= sgp.kMax)
        elseif source.kbasis isa ChebyshevBasisArray
            mask .&= (pts[:, col] .>= sgp.kMin) .& (pts[:, col] .<= sgp.kMax)
        end
    end

    return mask
end

# ── Point mapping helper ──────────────────────────────────────────────────

"""Apply inverse coordinate mapping to each row of target_pts."""
# The points of a 1-D grid are a vector
_map_points(inv_map, target_pts::AbstractVector{Float64}) = _map_points(inv_map, reshape(target_pts, :, 1))

function _map_points(inv_map, target_pts::AbstractMatrix{Float64})
    npts = size(target_pts, 1)
    ndims = size(target_pts, 2)
    mapped = similar(target_pts)
    for i in 1:npts
        if ndims == 1
            mapped[i, 1] = inv_map(target_pts[i, 1])
        elseif ndims == 2
            c1, c2 = inv_map(target_pts[i, 1], target_pts[i, 2])
            mapped[i, 1] = c1; mapped[i, 2] = c2
        elseif ndims == 3
            c1, c2, c3 = inv_map(target_pts[i, 1], target_pts[i, 2], target_pts[i, 3])
            mapped[i, 1] = c1; mapped[i, 2] = c2; mapped[i, 3] = c3
        end
    end
    return mapped
end

# ── Single-point evaluation helpers ───────────────────────────────────────

"""Evaluate Fourier series at a single point from B-coefficients."""
function _fourier_eval_single(fp::Fourier.FourierParameters,
                               b::AbstractVector{Float64}, θ::Float64)
    val = b[1]
    for k = 1:fp.kmax
        val += 2.0 * b[k+1] * cos(k * θ) - 2.0 * b[fp.bDim-k+1] * sin(k * θ)
    end
    return val
end

"""Evaluate Chebyshev expansion at a single point. `col.a` must be populated via `CAtransform!`."""
function _cheb_eval_single(col::Chebyshev.Chebyshev1D, z::Float64)
    cp = col.params
    N = cp.zDim
    a = col.a
    scale  = -0.5 * (cp.zmax - cp.zmin)
    offset =  0.5 * (cp.zmin + cp.zmax)
    ξ = clamp((z - offset) / scale, -1.0, 1.0)
    t = acos(ξ)
    val = a[1]
    for k in 2:(N - 1)
        val += 2.0 * a[k] * cos((k - 1) * t)
    end
    val += a[N] * cos((N - 1) * t)
    return val
end

"""Evaluate j-basis at a single point from coefficient vector."""
function _eval_single_jdim(source::SpringsteelGrid, coeffs::Vector{Float64},
                            sv::Int, y::Float64)
    if source.jbasis isa SplineBasisArray
        scratch = _get_jbasis_scratch(source, sv)
        for l in eachindex(coeffs)
            scratch.b[l] = coeffs[l]
        end
        SAtransform!(scratch)
        return CubicBSpline.SItransform(scratch.params, scratch.a, y, 0)
    elseif source.jbasis isa FourierBasisArray
        fp = _get_jfourier_params(source, sv)
        return _fourier_eval_single(fp, coeffs, y)
    end
end

"""Evaluate k-basis at a single point from coefficient vector."""
function _eval_single_kdim(source::SpringsteelGrid, coeffs::AbstractVector{Float64},
                            sv::Int, z::Float64)
    if source.kbasis isa SplineBasisArray
        scratch = _get_kbasis_scratch(source, sv)
        for l in eachindex(coeffs)
            scratch.b[l] = coeffs[l]
        end
        # A value evaluation: the k-leg positivity bound applies, as in `gridTransform`.
        SAtransform_bounded!(scratch)
        return CubicBSpline.SItransform(scratch.params, scratch.a, z, 0)
    elseif source.kbasis isa ChebyshevBasisArray
        col = source.kbasis.data[sv]
        b_kDim = source.params.b_kDim
        for l in 1:b_kDim
            col.b[l] = coeffs[l]
        end
        CAtransform!(col)
        return _cheb_eval_single(col, z)
    end
end

"""Get FourierParameters from jbasis, handling 2D and 3D storage."""
function _get_jfourier_params(source::SpringsteelGrid, sv::Int)
    if ndims(source.jbasis.data) == 3
        return source.jbasis.data[1, 1, sv].params
    elseif ndims(source.jbasis.data) == 2
        return source.jbasis.data[1, sv].params
    else
        return source.jbasis.data[1].params
    end
end

# ── Unstructured evaluation: Cartesian grids ──────────────────────────────

"""Evaluate 1D spline grid at arbitrary points."""
function _eval_unstructured_1d_spline(source::SpringsteelGrid, pts_i::Vector{Float64}, sv::Int)
    b_iDim = source.params.b_iDim
    sp = source.ibasis.data[1, sv]
    sp.b .= view(source.spectral, 1:b_iDim, sv)
    SAtransform!(sp)
    u = zeros(Float64, length(pts_i))
    CubicBSpline.SItransform(sp, pts_i, u)
    return u
end

# ── Per-call structure for the Cartesian spline/Chebyshev unstructured paths ──
#
# The i-direction `SAtransform!` (γ-fold + banded solve) of each i-stripe depends
# only on the spectral column, NOT on the output point, so it is hoisted out of
# the per-point loop: do `n_stripes` solves once, batch-evaluate the i-spline at
# all `npts` points into an `[npts, n_stripes]` buffer, then combine the outer
# dimension(s) per point. This drops the solve count from `npts × n_stripes` to
# `n_stripes` and the allocations from ~`npts` to a small constant, with no change
# to the computed values. Same shape as `_interpolate_2d_ij!` and the RL/RLZ
# unstructured helpers.
#
# These use per-CALL buffers (not the objectid-keyed `_AHAT_CACHE` registry that
# RL/RLZ/RLR share with `relocation.jl`): an unstructured eval is typically a one-off
# on a fresh grid, where a cross-call registry keyed by grid would grow unbounded. The
# Fourier-azimuth routines below also allocate per call.

"""Evaluate 2D (i,j) Cartesian grid at unstructured points. Spectral layout: j-major."""
function _eval_unstructured_2d_ij(source::SpringsteelGrid, pts::AbstractMatrix{Float64}, sv::Int)
    sgp = source.params
    b_iDim = sgp.b_iDim
    b_jDim = sgp.b_jDim
    npts = size(pts, 1)
    result = zeros(Float64, npts)
    ibuf = zeros(Float64, npts, b_jDim)
    xi_pts = view(pts, :, 1)

    # Step 1: one i-spline SAtransform per j-mode, batch-evaluated at all points
    for l in 1:b_jDim
        r1 = (l - 1) * b_iDim + 1
        sp = source.ibasis.data[l, sv]
        sp.b .= view(source.spectral, r1:r1 + b_iDim - 1, sv)
        SAtransform!(sp)
        CubicBSpline.SItransform(sp.params, sp.a, xi_pts, view(ibuf, :, l))
    end

    # Step 2: per-point j-direction combination
    j_coeffs = zeros(Float64, b_jDim)
    for n in 1:npts
        for l in 1:b_jDim
            j_coeffs[l] = ibuf[n, l]
        end
        result[n] = _eval_single_jdim(source, j_coeffs, sv, pts[n, 2])
    end
    return result
end

"""Evaluate 2D (i,k) Cartesian grid at unstructured points. Spectral layout: k-major."""
function _eval_unstructured_2d_ik(source::SpringsteelGrid, pts::AbstractMatrix{Float64}, sv::Int)
    sgp = source.params
    b_iDim = sgp.b_iDim
    b_kDim = sgp.b_kDim
    npts = size(pts, 1)
    result = zeros(Float64, npts)
    ibuf = zeros(Float64, npts, b_kDim)
    xi_pts = view(pts, :, 1)

    # Step 1: one i-spline SAtransform per k-mode, batch-evaluated at all points. Bounded
    # as in the RiRk `gridTransform` (a no-op without a positivity bound, and on RZ).
    for z in 1:b_kDim
        r1 = (z - 1) * b_iDim + 1
        sp = source.ibasis.data[z, sv]
        sp.b .= view(source.spectral, r1:r1 + b_iDim - 1, sv)
        SAtransform_bounded!(sp)
        CubicBSpline.SItransform(sp.params, sp.a, xi_pts, view(ibuf, :, z))
    end

    # Step 2: per-point k-direction combination. RiRk with R1T1X: the wall derivative at
    # each point's x is installed first, as `gridTransform` installs each column's.
    xL, xR = _rirk_wall_flags(source, sv)
    stencil = (xL || xR) ? _rirk_wall_stencil(source, xi_pts) : nothing
    k_coeffs = zeros(Float64, b_kDim)
    for n in 1:npts
        for z in 1:b_kDim
            k_coeffs[z] = ibuf[n, z]
        end
        (xL || xR) && _rirk_install_wall!(_get_kbasis_scratch(source, sv), source, stencil,
                                          n, sv, 0, xL, xR)
        result[n] = _eval_single_kdim(source, k_coeffs, sv, pts[n, 2])
    end
    return result
end

"""Evaluate 3D Cartesian grid at unstructured points.
Spectral layout: z-major, then j: idx = (z-1)*b_jDim*b_iDim + (l-1)*b_iDim + 1."""
function _eval_unstructured_3d_ijk(source::SpringsteelGrid, pts::AbstractMatrix{Float64}, sv::Int)
    sgp = source.params
    b_iDim = sgp.b_iDim
    b_jDim = sgp.b_jDim
    b_kDim = sgp.b_kDim
    npts = size(pts, 1)
    result = zeros(Float64, npts)
    ibuf = zeros(Float64, npts, b_jDim, b_kDim)
    j_coeffs = zeros(Float64, b_jDim)
    k_coeffs = zeros(Float64, b_kDim)
    xi_pts = view(pts, :, 1)

    # Step 1: one i-spline SAtransform per (j,k) mode, batch-evaluated at all points
    for z in 1:b_kDim
        for l in 1:b_jDim
            r1 = (z - 1) * b_jDim * b_iDim + (l - 1) * b_iDim + 1
            sp = _get_ibasis_3d(source, (l - 1) * b_kDim + z, sv)
            sp.b .= view(source.spectral, r1:r1 + b_iDim - 1, sv)
            SAtransform!(sp)
            CubicBSpline.SItransform(sp.params, sp.a, xi_pts, view(ibuf, :, l, z))
        end
    end

    # Step 2: per-point j-then-k combination
    for n in 1:npts
        for z in 1:b_kDim
            for l in 1:b_jDim
                j_coeffs[l] = ibuf[n, l, z]
            end
            k_coeffs[z] = _eval_single_jdim(source, j_coeffs, sv, pts[n, 2])
        end
        result[n] = _eval_single_kdim(source, k_coeffs, sv, pts[n, 3])
    end
    return result
end

# ── Cached solved coefficients for the evaluators of the Fourier-azimuth grids ──────
# The radial solve (γ-fold + banded solve) of every wavenumber and vertical mode is kept per
# (grid, variable), so that repeated evaluations of an unchanged grid do not repeat it.
#
# An entry holds a copy of everything the solve read that can change: the spectral column and
# the inhomogeneous border. It is used only if both are still the same bit for
# bit, so no caller has to invalidate anything. (A hash of the spectral column alone, as before
# 1.5.1, does not do: the border is not in it, and `hash` of an array of 8192 elements or more
# reads only a sample of them.) The comparison is one pass over the arrays, without allocating.

struct _AhatCacheEntry
    spectral::Vector{Float64}   # the spectral column of the solve
    border::Matrix{Float64}     # its border (`_copy_border!`)
    a_coeffs::Matrix{Float64}   # (bDim, n_stripes)
end

const _AHAT_CACHE = Dict{Tuple{UInt64, Int}, _AhatCacheEntry}()
const _AHAT_CACHE_LOCK = ReentrantLock()

# Equal bit patterns: a NaN equals itself, and 0.0 is not -0.0.
function _same_bits(a::AbstractArray{Float64}, b::AbstractArray{Float64})
    length(a) == length(b) || return false
    d = zero(UInt64)
    @inbounds @simd for i in 1:length(a)
        d |= reinterpret(UInt64, a[i]) ⊻ reinterpret(UInt64, b[i])
    end
    return d == 0
end

# The border that the solves of variable `sv` read. With a registry matrix `M` it is that
# matrix; without one, the `ahat` of the variable's own radial splines (k = 0, cosine, sine and
# the per-wavenumber ones), one column for each spline whose condition is inhomogeneous.
# `_same_border`: is `border` still that? `_copy_border!`: a copy of it, into `border` if it fits.
_same_border(border::Matrix{Float64}, ::SpringsteelGrid, ::Int, M::Matrix{Float64}) =
    size(border) == size(M) && _same_bits(border, M)
function _same_border(border::Matrix{Float64}, source::SpringsteelGrid, sv::Int, ::Nothing)
    ib = source.ibasis
    n = 0
    for k in 0:size(ib.wn, 2), part in (k == 0 ? (1:3) : (2:3))
        sp = k == 0 ? ib.data[part, sv] : _wn_spline(ib, part, sv, k)
        CubicBSpline._has_ahat(sp) || continue
        n += 1
        n <= size(border, 2) && _same_bits(view(border, :, n), sp.ahat) || return false
    end
    return n == size(border, 2)
end

_copy_border!(border::Matrix{Float64}, ::SpringsteelGrid, ::Int, M::Matrix{Float64}) =
    size(border) == size(M) ? copyto!(border, M) : copy(M)
function _copy_border!(::Matrix{Float64}, source::SpringsteelGrid, sv::Int, ::Nothing)
    ib = source.ibasis
    columns = Vector{Float64}[]
    for k in 0:size(ib.wn, 2), part in (k == 0 ? (1:3) : (2:3))
        sp = k == 0 ? ib.data[part, sv] : _wn_spline(ib, part, sv, k)
        CubicBSpline._has_ahat(sp) && push!(columns, sp.ahat)
    end
    return isempty(columns) ? _NO_BORDER : reduce(hcat, columns)
end
const _NO_BORDER = zeros(Float64, 0, 0)

function _cached_coeffs(source::SpringsteelGrid, sv::Int, M)
    entry = @lock _AHAT_CACHE_LOCK get(_AHAT_CACHE, (objectid(source), sv), nothing)
    entry === nothing && return nothing
    _same_bits(entry.spectral, view(source.spectral, :, sv)) || return nothing
    _same_border(entry.border, source, sv, M) || return nothing
    return entry.a_coeffs
end

# The copies of a stale entry are overwritten, so a grid that changes between evaluations
# (every step of a nested run) does not allocate them again. `a_coeffs` is not reused: a
# caller may still hold the previous one.
function _cache_coeffs!(source::SpringsteelGrid, sv::Int, M, a_coeffs::Matrix{Float64})
    key = (objectid(source), sv)
    column = view(source.spectral, :, sv)
    @lock _AHAT_CACHE_LOCK begin
        old = get(_AHAT_CACHE, key, nothing)
        spectral = old !== nothing && length(old.spectral) == length(column) ?
                   copyto!(old.spectral, column) : Vector{Float64}(column)
        border = _copy_border!(old === nothing ? _NO_BORDER : old.border, source, sv, M)
        _AHAT_CACHE[key] = _AhatCacheEntry(spectral, border, a_coeffs)
    end
    return a_coeffs
end

function _get_ahat_cache_rl(source::SpringsteelGrid, sv::Int)
    gp = source.params
    b_iDim = gp.b_iDim
    kDim = gp.iDim + gp.patchOffsetL
    n_kslots = 1 + 2 * kDim
    M = _wavenumber_ahat_matrix(source, sv)     # the coupled border, or nothing
    cached = _cached_coeffs(source, sv, M)
    cached === nothing || return cached

    # Multi-patch coupling: reload the per-wavenumber border coefficients into
    # the reused splines before each solve (see gridTransform(_RLGrid)).
    a_cache = zeros(Float64, b_iDim, n_kslots)
    sp0 = source.ibasis.data[1, sv]
    sp0.b .= view(source.spectral, 1:b_iDim, sv)
    _load_slot_ahat!(sp0, M, 0)
    SAtransform!(sp0)
    a_cache[:, 1] .= sp0.a

    for k in 1:kDim
        p = k * 2
        p1c = (p - 1) * b_iDim + 1;  p2c = p * b_iDim
        p1s = p * b_iDim + 1;        p2s = (p + 1) * b_iDim

        spc = _wn_spline(source.ibasis, 2, sv, k)
        spc.b .= view(source.spectral, p1c:p2c, sv)
        _load_slot_ahat!(spc, M, p)
        SAtransform!(spc)
        a_cache[:, 2k] .= spc.a

        sps = _wn_spline(source.ibasis, 3, sv, k)
        sps.b .= view(source.spectral, p1s:p2s, sv)
        _load_slot_ahat!(sps, M, p + 1)
        SAtransform!(sps)
        a_cache[:, 2k + 1] .= sps.a
    end

    return _cache_coeffs!(source, sv, M, a_cache)
end

function _get_ahat_cache_rlz(source::SpringsteelGrid, sv::Int)
    gp = source.params
    b_iDim = gp.b_iDim
    b_kDim = gp.b_kDim
    kDim_wn = gp.iDim + gp.patchOffsetL
    n_kslots = 1 + 2 * kDim_wn
    total_stripes = b_kDim * n_kslots
    M = _wavenumber_ahat_matrix(source, sv)     # the coupled border, or nothing
    cached = _cached_coeffs(source, sv, M)
    cached === nothing || return cached

    a_cache = zeros(Float64, b_iDim, total_stripes)

    # Multi-patch coupling: reload the per-wavenumber border coefficients into
    # the reused splines before each solve, exactly as gridTransform(_RLRGrid)
    # does (slots z_slot_base + 0 / 1+p / 2+p with p = (k-1)*2). Without the
    # reload, collar/unstructured evaluation of a coupled patch pins its R3X
    # borders to zero.
    for z_b in 1:b_kDim
        r1_base = (z_b - 1) * b_iDim * (1 + kDim_wn * 2) + 1
        r2_base = r1_base + b_iDim - 1
        stripe_offset = (z_b - 1) * n_kslots

        sp0 = source.ibasis.data[1, sv]
        sp0.b .= view(source.spectral, r1_base:r2_base, sv)
        _load_slot_ahat!(sp0, M, stripe_offset + 0)
        SAtransform!(sp0)
        a_cache[:, stripe_offset + 1] .= sp0.a

        for k in 1:kDim_wn
            p = (k - 1) * 2
            p1 = r2_base + 1 + p * b_iDim;  p2 = p1 + b_iDim - 1

            spc = _wn_spline(source.ibasis, 2, sv, k)
            spc.b .= view(source.spectral, p1:p2, sv)
            _load_slot_ahat!(spc, M, stripe_offset + 1 + p)
            SAtransform!(spc)
            a_cache[:, stripe_offset + 2k] .= spc.a

            p1 = p2 + 1;  p2 = p1 + b_iDim - 1
            sps = _wn_spline(source.ibasis, 3, sv, k)
            sps.b .= view(source.spectral, p1:p2, sv)
            _load_slot_ahat!(sps, M, stripe_offset + 2 + p)
            SAtransform!(sps)
            a_cache[:, stripe_offset + 2k + 1] .= sps.a
        end
    end

    return _cache_coeffs!(source, sv, M, a_cache)
end

function _clear_ahat_cache!()
    lock(_AHAT_CACHE_LOCK) do
        empty!(_AHAT_CACHE)
    end
end

# ── Scratch buffers for RL/RLZ unstructured eval ────────────────────────────

# ── Per-point evaluation of the Fourier-azimuth grids (RL, RLZ, RLR; SL, SLZ, SLR) ──────
#
# At a point the radial splines of every wavenumber slot (and, in 3-D, every vertical
# stripe) are summed at the point's radius, the azimuthal series at its azimuth, and in 3-D
# the vertical column at its height. Two things are shared and computed once:
#
#   * the radial B-spline weights. A point's radius selects the same (up to) four cubic
#     B-splines and weights for every slot and stripe, so they are computed once per radius
#     (`_si_weights`) and applied to every coefficient column (`_si_apply`): the same terms
#     in the same order as the scalar `CubicBSpline.SItransform` (accumulated into 0.0), so
#     the values are bitwise those of one SItransform per column.
#   * the column (3-D). Points with bitwise-equal radius and azimuth (a vertical column, as
#     every grid-to-grid and relocation target has) share the Fourier sums and the vertical
#     transform (CAtransform! / SAtransform! of the column's B-coefficients); each point then
#     only evaluates the column at its own height. Points are grouped by the bit patterns of
#     (r, λ) in a hash table, whatever their order, and every result is written to its own
#     row, so the output order is the input order. The column's coefficients are the ones
#     a per-point evaluation computes (same inputs, same operations), so the values are
#     bitwise the per-point ones. A scattered point is a column of one.
#
# Nothing of size points × slots is allocated: per call, the result vector and the grouping
# arrays (3-D) are O(points), the azimuthal cos/sin tables O(wavenumbers).

# Weights (or their `derivative`) of the cubic B-splines m = xm, …, xm + 3 at x, as the
# scalar SItransform computes them (a spline outside -1 … num_cells + 1 does not exist and
# contributes nothing).
@inline function _si_weights(sp::CubicBSpline.SplineParameters, x::Float64, derivative::Int = 0)
    xm = ceil(Int, (x - sp.xmin - (2.0 * sp.DX)) * sp.DXrecip)
    hi = sp.num_cells + 1
    e1 = (xm >= -1) && (xm <= hi)
    e2 = (xm + 1 >= -1) && (xm + 1 <= hi)
    e3 = (xm + 2 >= -1) && (xm + 2 <= hi)
    e4 = (xm + 3 >= -1) && (xm + 3 <= hi)
    w1 = e1 ? CubicBSpline.basis(sp, xm, x, derivative) : 0.0
    w2 = e2 ? CubicBSpline.basis(sp, xm + 1, x, derivative) : 0.0
    w3 = e3 ? CubicBSpline.basis(sp, xm + 2, x, derivative) : 0.0
    w4 = e4 ? CubicBSpline.basis(sp, xm + 3, x, derivative) : 0.0
    return (xm, e1, e2, e3, e4, w1, w2, w3, w4)
end

# Σ weight × coefficient over the existing splines, for coefficient column `c` of `A`.
@inline function _si_apply(A::AbstractMatrix{Float64}, c::Int, W)
    xm, e1, e2, e3, e4, w1, w2, w3, w4 = W
    u = 0.0
    e1 && (u += w1 * A[xm + 2, c])
    e2 && (u += w2 * A[xm + 3, c])
    e3 && (u += w3 * A[xm + 4, c])
    e4 && (u += w4 * A[xm + 5, c])
    return u
end

# Σ_k 2(a_k cos kλ − b_k sin kλ) + a_0 over the slots of stripe `off` (FFTW halfcomplex:
# the "imag" slot holds MINUS the sine amplitude, so the sine term is subtracted).
@inline function _fourier_sum(A::AbstractMatrix{Float64}, off::Int, W, K::Int,
                              cs::Vector{Float64}, sn::Vector{Float64})
    val = _si_apply(A, off + 1, W)
    for k in 1:K
        val += 2.0 * (_si_apply(A, off + 2k, W) * cs[k] - _si_apply(A, off + 2k + 1, W) * sn[k])
    end
    return val
end

@inline function _fill_cos_sin!(cs::Vector{Float64}, sn::Vector{Float64}, λ::Float64, K::Int)
    for k in 1:K
        cs[k] = cos(k * λ)
        sn[k] = sin(k * λ)
    end
    return nothing
end

# Group the rows of `pts` by the bit patterns of (r, λ). Returns `order` (the rows sorted by
# column, stable: a column's rows in input order) and `starts` (column c's rows are
# order[starts[c]:starts[c + 1] - 1]); columns are numbered in order of first appearance.
function _group_columns(pts::AbstractMatrix{Float64})
    npts = size(pts, 1)
    ids = Dict{NTuple{2,UInt64},Int}()
    sizehint!(ids, npts)
    col = Vector{Int}(undef, npts)
    for n in 1:npts
        key = (reinterpret(UInt64, pts[n, 1]), reinterpret(UInt64, pts[n, 2]))
        col[n] = get!(ids, key, length(ids) + 1)
    end
    ncol = length(ids)
    starts = zeros(Int, ncol + 1)
    for n in 1:npts
        starts[col[n] + 1] += 1
    end
    starts[1] = 1
    for c in 1:ncol
        starts[c + 1] += starts[c]
    end
    next = starts[1:ncol]
    order = Vector{Int}(undef, npts)
    for n in 1:npts
        c = col[n]
        order[next[c]] = n
        next[c] += 1
    end
    return order, starts
end

"""
Evaluate a 2-D Spline+Fourier grid (RL or SL) at unstructured points.

RL/SL spectral layout: wavenumber-interleaved (flat), p = k*2 (see TRAP-1).
- k=0: spectral[1:b_iDim]
- k≥1 cos: spectral[(2k-1)*b_iDim+1 : 2k*b_iDim]
- k≥1 sin: spectral[2k*b_iDim+1 : (2k+1)*b_iDim]
"""
function _eval_unstructured_rl(source::SpringsteelGrid, pts::AbstractMatrix{Float64}, sv::Int)
    gp = source.params
    K = gp.iDim + gp.patchOffsetL
    npts = size(pts, 1)
    A = _get_ahat_cache_rl(source, sv)
    spp = source.ibasis.data[1, sv].params
    cs = Vector{Float64}(undef, K)
    sn = Vector{Float64}(undef, K)
    result = Vector{Float64}(undef, npts)
    for n in 1:npts
        W = _si_weights(spp, pts[n, 1])
        _fill_cos_sin!(cs, sn, pts[n, 2], K)
        result[n] = _fourier_sum(A, 0, W, K, cs, sn)
    end
    return result
end

"""
Evaluate a 3-D Spline+Fourier+Chebyshev grid (RLZ or SLZ) at unstructured points.

RLZ/SLZ spectral layout: z-major, then wavenumber-interleaved.
Within each z-level block (TRAP-1: p = (k-1)*2 for k≥1):
- k=0: first b_iDim rows
- k≥1 cos: b_iDim + (k-1)*2*b_iDim + 1
- k≥1 sin: b_iDim + ((k-1)*2+1)*b_iDim + 1
"""
function _eval_unstructured_rlz(source::SpringsteelGrid, pts::AbstractMatrix{Float64}, sv::Int)
    return _eval_unstructured_fourier_3d(source, pts, sv, source.kbasis.data[sv])
end

# RLR / SLR: the same layout with a cubic B-spline vertical. The column's B-coefficients
# go through SAtransform! (vertical BCs and filter) and the spline is read at each height.
function _eval_unstructured_rlr(source::SpringsteelGrid, pts::AbstractMatrix{Float64}, sv::Int)
    return _eval_unstructured_fourier_3d(source, pts, sv, source.kbasis.data[sv])
end

_vertical_coeffs!(col::Chebyshev.Chebyshev1D) = CAtransform!(col)
_vertical_coeffs!(col::CubicBSpline.Spline1D) = SAtransform!(col)
_vertical_at(col::Chebyshev.Chebyshev1D, z::Float64) = _cheb_eval_single(col, z)
_vertical_at(col::CubicBSpline.Spline1D, z::Float64) = CubicBSpline.SItransform(col.params, col.a, z, 0)

# Function barrier on the vertical column type (the basis containers are abstractly typed).
function _eval_unstructured_fourier_3d(source::SpringsteelGrid, pts::AbstractMatrix{Float64},
                                       sv::Int, vcol)
    gp = source.params
    b_kDim = gp.b_kDim
    K = gp.iDim + gp.patchOffsetL
    nk = 1 + 2K
    npts = size(pts, 1)
    A = _get_ahat_cache_rlz(source, sv)
    spp = source.ibasis.data[1, sv].params
    cs = Vector{Float64}(undef, K)
    sn = Vector{Float64}(undef, K)
    result = Vector{Float64}(undef, npts)
    order, starts = _group_columns(pts)
    for c in 1:(length(starts) - 1)
        first_row = order[starts[c]]
        W = _si_weights(spp, pts[first_row, 1])
        _fill_cos_sin!(cs, sn, pts[first_row, 2], K)
        for z_b in 1:b_kDim
            vcol.b[z_b] = _fourier_sum(A, (z_b - 1) * nk, W, K, cs, sn)
        end
        _vertical_coeffs!(vcol)
        for j in starts[c]:(starts[c + 1] - 1)
            n = order[j]
            result[n] = _vertical_at(vcol, pts[n, 3])
        end
    end
    return result
end

# ── Unified unstructured evaluation dispatch ──────────────────────────────

"""
    evaluate_unstructured(source::SpringsteelGrid, pts::AbstractMatrix{Float64};
        vars=nothing, out_of_bounds=:nan) -> Matrix{Float64}

Evaluate the source grid's spectral representation at arbitrary points `pts`.

`pts` is `(N, ndims)` where columns are in `(i, j, k)` order matching the
source grid's coordinate system. The source grid must have valid spectral
coefficients — call `spectralTransform!` before evaluation.

# Arguments
- `vars`: variable names to evaluate (default: all)
- `out_of_bounds`: `:nan` (default), `:error`, or a numeric fill value

# Returns
`Matrix{Float64}` of size `(N, nvars)` with interpolated function values.

See also: [`interpolate_to_grid`](@ref), [`regularGridTransform`](@ref)
"""
function evaluate_unstructured(source::SpringsteelGrid, pts::AbstractMatrix{Float64};
                                vars=nothing, out_of_bounds=:nan)
    sgp = source.params
    nvars = length(sgp.vars)
    npts = size(pts, 1)
    result = fill(NaN, npts, nvars)

    # Variable selection
    if vars === nothing
        var_list = sort(collect(keys(sgp.vars)))
    else
        var_list = intersect(vars, keys(sgp.vars))
    end

    # Bounds checking
    mask = _check_bounds_nd(source, pts)
    if out_of_bounds === :error && !all(mask)
        n_oob = count(.!mask)
        throw(DomainError(n_oob, "$n_oob points are outside the source domain"))
    end

    ib_indices = findall(mask)
    isempty(ib_indices) && return result

    pts_ib = pts[ib_indices, :]

    # Determine grid type and dispatch
    i_active = !(source.ibasis isa NoBasisArray)
    j_active = !(source.jbasis isa NoBasisArray)
    k_active = !(source.kbasis isa NoBasisArray)

    i_spline  = source.ibasis isa SplineBasisArray
    j_spline  = source.jbasis isa SplineBasisArray
    j_fourier = source.jbasis isa FourierBasisArray
    k_cheb    = source.kbasis isa ChebyshevBasisArray
    k_spline  = source.kbasis isa SplineBasisArray

    for vname in var_list
        sv = sgp.vars[vname]

        vals = if i_active && !j_active && !k_active
            # 1D: R, Z, or L
            if i_spline
                _eval_unstructured_1d_spline(source, pts_ib[:, 1], sv)
            else
                error("Unstructured evaluation not implemented for this 1D basis type")
            end

        elseif i_active && j_active && !k_active
            # 2D: RR, RL, SL
            if i_spline && j_fourier
                _eval_unstructured_rl(source, pts_ib, sv)
            elseif i_spline && j_spline
                _eval_unstructured_2d_ij(source, pts_ib, sv)
            else
                error("Unstructured evaluation not implemented for this 2D basis combination")
            end

        elseif i_active && !j_active && k_active
            # 2D: RZ
            _eval_unstructured_2d_ik(source, pts_ib, sv)

        elseif i_active && j_active && k_active
            # 3D: RRR, RLZ, SLZ, RLR, SLR
            if i_spline && j_fourier && k_cheb
                _eval_unstructured_rlz(source, pts_ib, sv)
            elseif i_spline && j_fourier && k_spline
                _eval_unstructured_rlr(source, pts_ib, sv)
            elseif i_spline && j_spline && k_spline
                _eval_unstructured_3d_ijk(source, pts_ib, sv)
            else
                error("Unstructured evaluation not implemented for this 3D basis combination")
            end

        else
            error("Unsupported grid dimensionality for unstructured evaluation")
        end

        # Write in-bounds values to result
        for (k, idx) in enumerate(ib_indices)
            result[idx, sv] = vals[k]
        end

        # Fill OOB values
        if !all(mask) && out_of_bounds !== :nan
            fill_val = Float64(out_of_bounds)
            for idx in findall(.!mask)
                result[idx, sv] = fill_val
            end
        end
    end

    return result
end

# ── Cross-geometry interpolate_to_grid ────────────────────────────────────

"""
    interpolate_to_grid(source::SpringsteelGrid{G1,I1,J1,K1},
                        target::SpringsteelGrid{G2,I2,J2,K2};
                        vars=nothing, out_of_bounds=:nan,
                        coordinate_map=nothing) -> Matrix{Float64}

Cross-geometry interpolation. Maps target gridpoints to source coordinates
and evaluates the source spectral representation at those points.

Both grids may have different geometry types and basis types. The source grid
must have valid spectral coefficients.

# Arguments
- `coordinate_map`: function `(target_coords...) -> (source_coords...)`.
  If not provided, selects a default based on the geometry pair. Required for
  pairs without a natural default (e.g., 2D Cartesian → Spherical).
- `vars`: variable names to interpolate (default: all common variables)
- `out_of_bounds`: `:nan` (default), `:error`, or a numeric fill value

See also: [`evaluate_unstructured`](@ref), [`interpolate_to_grid!`](@ref)
"""
function interpolate_to_grid(source::SpringsteelGrid{G1,I1,J1,K1},
                             target::SpringsteelGrid{G2,I2,J2,K2};
                             vars=nothing, out_of_bounds=:nan,
                             coordinate_map=nothing) where {G1,I1,J1,K1,G2,I2,J2,K2}

    # Guard: if types match exactly, redirect to same-geometry method
    if G1 === G2 && I1 === I2 && J1 === J2 && K1 === K2
        return interpolate_to_grid(
            source::SpringsteelGrid{G1,I1,J1,K1},
            target::SpringsteelGrid{G1,I1,J1,K1};
            vars=vars, out_of_bounds=out_of_bounds, coordinate_map=coordinate_map)
    end

    sgp = source.params
    tgp = target.params
    nvars_t = length(tgp.vars)
    phys_dim_t = size(target.physical, 1)

    result = fill(NaN, phys_dim_t, nvars_t)
    matched = _match_vars(sgp.vars, tgp.vars, vars)
    isempty(matched) && return result

    # 1. Get target gridpoints (in target coordinate system)
    t_pts = getGridpoints(target)

    # 2. Select coordinate mapping
    inv_map = _get_cross_geometry_map(source, target, coordinate_map)

    # 3. Map target points to source coordinates
    src_pts = _map_points(inv_map, t_pts)

    # 4. Evaluate source at mapped points
    src_var_names = [sname for (sname, _) in matched]
    src_result = evaluate_unstructured(source, src_pts;
                                        vars=src_var_names, out_of_bounds=out_of_bounds)

    # 5. Copy to result with correct variable mapping
    for (sname, tname) in matched
        sv = sgp.vars[sname]
        tv = tgp.vars[tname]
        result[:, tv] .= src_result[:, sv]
    end

    return result
end

"""
    interpolate_to_grid!(source::SpringsteelGrid{G1,I1,J1,K1},
                         target::SpringsteelGrid{G2,I2,J2,K2};
                         vars=nothing, out_of_bounds=:nan,
                         coordinate_map=nothing) -> SpringsteelGrid

Cross-geometry in-place interpolation. Writes results to `target.physical[:, :, 1]`
and fills derivative slots with `NaN`.
"""
function interpolate_to_grid!(source::SpringsteelGrid{G1,I1,J1,K1},
                              target::SpringsteelGrid{G2,I2,J2,K2};
                              vars=nothing, out_of_bounds=:nan,
                              coordinate_map=nothing) where {G1,I1,J1,K1,G2,I2,J2,K2}

    # Guard: if types match exactly, redirect to same-geometry method
    if G1 === G2 && I1 === I2 && J1 === J2 && K1 === K2
        return interpolate_to_grid!(
            source::SpringsteelGrid{G1,I1,J1,K1},
            target::SpringsteelGrid{G1,I1,J1,K1};
            vars=vars, out_of_bounds=out_of_bounds, coordinate_map=coordinate_map)
    end

    result = interpolate_to_grid(source, target;
                                  vars=vars, out_of_bounds=out_of_bounds,
                                  coordinate_map=coordinate_map)
    target.physical[:, :, 1] .= result
    for d in 2:size(target.physical, 3)
        target.physical[:, :, d] .= NaN
    end
    return target
end

# ────────────────────────────────────────────────────────────────────────────
# R3X grid-level boundary interface
# ────────────────────────────────────────────────────────────────────────────

"""
    set_boundary_values!(grid::R_Grid, side::Symbol, var::String,
                         u0::Real, u1::Real, u2::Real)

Set inhomogeneous R3X boundary conditions on a 1D R grid.

# Arguments
- `grid`: 1D spline grid with R3X boundary condition
- `side`: `:left` or `:right`
- `var`: Variable name
- `u0, u1, u2`: Desired value, first derivative, and second derivative at the boundary

See also: `CubicBSpline.R3X`, `CubicBSpline.set_ahat_r3x!`
"""
function set_boundary_values!(grid::R_Grid, side::Symbol, var::String,
                              u0::Real, u1::Real, u2::Real)
    v = grid.params.vars[var]
    CubicBSpline.set_ahat_r3x!(grid.ibasis.data[1, v], u0, u1, u2, side)
end

"""
    set_boundary_values!(grid::RR_Grid, side::Symbol, var::String,
                         u0::AbstractVector, u1::AbstractVector, u2::AbstractVector)

Set inhomogeneous R3X boundary conditions on a 2D RR grid (Spline×Spline).

Accepts physical-space arrays along the j-boundary, transforms them to j-spectral
space, and sets per-mode ahat on each i-spline.

# Arguments
- `grid`: 2D RR grid with R3X boundary condition on the i-dimension
- `side`: `:left` or `:right` (i-dimension boundary)
- `var`: Variable name
- `u0, u1, u2`: Vectors of length `jDim` with boundary values along the j-direction

See also: `CubicBSpline.R3X`
"""
function set_boundary_values!(grid::RR_Grid, side::Symbol, var::String,
                              u0::AbstractVector, u1::AbstractVector, u2::AbstractVector)
    v = grid.params.vars[var]
    b_jDim = size(grid.ibasis.data, 1)  # number of j spectral modes

    # Transform each BC array (u0, u1, u2) to j-spectral space using first j-spline
    bc_spectral = zeros(3, b_jDim)
    scratch_j = grid.jbasis.data[1, v]

    for (idx, bc_phys) in enumerate([u0, u1, u2])
        scratch_j.uMish .= bc_phys
        # The i-spline of mode l carries the j-spline's B-coefficient b_l (spectralTransform
        # stores SBtransform output; gridTransform feeds it back as `b` before SA), so the
        # border trio is the SB projection of the border profiles, not the SA output.
        CubicBSpline.SBtransform!(scratch_j)
        bc_spectral[idx, :] .= scratch_j.b[1:b_jDim]
    end

    # Set per-mode ahat on each i-spline
    for l in 1:b_jDim
        CubicBSpline.set_ahat_r3x!(grid.ibasis.data[l, v],
                                    bc_spectral[1,l], bc_spectral[2,l], bc_spectral[3,l], side)
    end
end

"""
    set_boundary_values!(grid::RZ_Grid, side::Symbol, var::String,
                         u0::AbstractVector, u1::AbstractVector, u2::AbstractVector)

Set inhomogeneous R3X boundary conditions on a 2D RZ grid (Spline×Chebyshev, i-dim only).

Accepts physical-space arrays along the k-boundary, transforms them to Chebyshev
spectral space, and sets per-mode ahat on each i-spline.

# Arguments
- `grid`: 2D RZ grid with R3X boundary condition on the i-dimension
- `side`: `:left` or `:right` (i-dimension boundary)
- `var`: Variable name
- `u0, u1, u2`: Vectors of length `kDim` with boundary values along the k-direction

See also: `CubicBSpline.R3X`
"""
function set_boundary_values!(grid::RZ_Grid, side::Symbol, var::String,
                              u0::AbstractVector, u1::AbstractVector, u2::AbstractVector)
    v = grid.params.vars[var]
    b_kDim = size(grid.ibasis.data, 1)  # number of Chebyshev spectral modes
    cheb = grid.kbasis.data[v]

    # Transform each BC array (u0, u1, u2) to Chebyshev spectral space
    bc_spectral = zeros(3, b_kDim)
    for (idx, bc_phys) in enumerate([u0, u1, u2])
        cheb.uMish .= bc_phys
        # The modes carry the Chebyshev B-coefficients (CBtransform output; gridTransform
        # applies CAtransform after the i-evaluation), so the trio is taken from `b`. Up to
        # v1.5.0 this used `a`, equal to the padded `b` only for R0/R0.
        Chebyshev.CBtransform!(cheb)
        bc_spectral[idx, :] .= cheb.b[1:b_kDim]
    end

    # Set per-mode ahat on each i-spline
    for k in 1:b_kDim
        CubicBSpline.set_ahat_r3x!(grid.ibasis.data[k, v],
                                    bc_spectral[1,k], bc_spectral[2,k], bc_spectral[3,k], side)
    end
end

"""
    set_boundary_values!(grid::RiRk_Grid, side::Symbol, var::String,
                         u0::AbstractVector, u1::AbstractVector, u2::AbstractVector)

Set inhomogeneous R3X boundary conditions on a 2D RiRk grid (Spline×Spline-in-k,
i-dim only). Mirrors the RZ method, but the k-direction is a cubic B-spline, so
the boundary arrays are transformed to k-spline spectral space with
`SBtransform!` (the B-coefficients the modes carry) rather than the Chebyshev transform.

# Arguments
- `grid`: 2D RiRk grid with R3X boundary condition on the i-dimension
- `side`: `:left` or `:right` (i-dimension boundary)
- `var`: Variable name
- `u0, u1, u2`: Vectors of length `kDim` with boundary values along the k-direction

See also: `CubicBSpline.R3X`
"""
function set_boundary_values!(grid::RiRk_Grid, side::Symbol, var::String,
                              u0::AbstractVector, u1::AbstractVector, u2::AbstractVector)
    v = grid.params.vars[var]
    b_kDim = size(grid.ibasis.data, 1)  # number of k-spline spectral modes
    kspl = grid.kbasis.data[v]

    # Transform each BC array (u0, u1, u2) to k-spline spectral space
    bc_spectral = zeros(3, b_kDim)
    for (idx, bc_phys) in enumerate([u0, u1, u2])
        kspl.uMish .= bc_phys
        # The modes carry the k-spline's B-coefficients (SBtransform output; gridTransform
        # feeds them back as `b` before SA), so the trio is the SB projection of the
        # profiles. Up to v1.5.0 this used the SA output `a` (wrong space).
        CubicBSpline.SBtransform!(kspl)
        bc_spectral[idx, :] .= kspl.b[1:b_kDim]
    end

    # Set per-mode ahat on each i-spline
    for k in 1:b_kDim
        CubicBSpline.set_ahat_r3x!(grid.ibasis.data[k, v],
                                    bc_spectral[1,k], bc_spectral[2,k], bc_spectral[3,k], side)
    end
end

# ────────────────────────────────────────────────────────────────────────────
# R1T1X vertical-wall interface (inhomogeneous Neumann in the k-direction)
# ────────────────────────────────────────────────────────────────────────────

"""
    set_wall_derivatives!(grid::RiRk_Grid, side::Symbol, var::String,
                          du::AbstractVector)

Prescribe the vertical wall derivative `∂u/∂z` of `var` at `side` (`:bottom` or
`:top`), one value per radial column, for a k-basis declared
[`CubicBSpline.R1T1X`](@ref). The values are stored in
`grid.kbasis.wall_du` and installed into the shared column spline's `ahat`
inside [`gridTransform!`](@ref), immediately before each column's SA solve.

This is the k-direction counterpart of [`set_boundary_values!`](@ref)'s R3X path.
The difference is structural: in the i-direction every spectral mode owns its own
spline and can hold its own `ahat`, whereas the k-direction has ONE spline per
variable shared by every column, so per-column data cannot live on the spline.

Call it whenever the wall data changes — it is a store, not a fit. `du` must have
one entry per radial gridpoint (`iDim`).

# Example — a rigid wall in a compressible atmosphere

`w ≡ 0` at the ground makes `∂p'/∂z = -g ρ_t'` an exact identity there:

```julia
set_wall_derivatives!(grid, :bottom, "p", -gravity .* rho_t_prime_at_ground)
```

See also: [`CubicBSpline.R1T1X`](@ref), [`CubicBSpline.set_ahat_neumann!`](@ref)
"""
function set_wall_derivatives!(grid::RiRk_Grid, side::Symbol, var::String,
                               du::AbstractVector)
    v = grid.params.vars[var]
    wall_du = grid.kbasis.wall_du
    isempty(wall_du) && throw(ArgumentError(
        "this grid's k-basis carries no wall_du storage"))
    length(du) == size(wall_du, 1) || throw(DimensionMismatch(
        "du has $(length(du)) entries, expected $(size(wall_du, 1)) (iDim)"))
    s = side === :bottom ? 1 : side === :top ? 2 :
        throw(ArgumentError("side must be :bottom or :top, got :$side"))
    kcol = grid.kbasis.data[v]
    haskey(s == 1 ? kcol.params.BCL : kcol.params.BCR, "X1") || throw(ArgumentError(
        "variable \"$var\" does not declare R1T1X at the $side wall; " *
        "setting a derivative there would be silently ignored"))
    @inbounds for r in eachindex(du)
        wall_du[r, v, s, 1] = du[r]
    end
    # Fill the i-derivative levels. The 2-D transform takes the i-derivative
    # BEFORE fitting in k, so its dr = 1 / dr = 2 passes need d(du)/di and
    # d2(du)/di2 as their `ahat`; leaving those at the value would assert
    # dg/di = g and corrupt the i-derivative slots in the boundary cell.
    # Differentiated through the variable's OWN i-basis, so it is the same
    # discrete operator the transform applies to everything else.
    isp = grid.ibasis.data[1, v]
    @inbounds for r in eachindex(du)
        isp.uMish[r] = du[r]
    end
    CubicBSpline.SBtransform!(isp)
    CubicBSpline.SAtransform!(isp)
    d1 = CubicBSpline.SIxtransform(isp)
    d2 = CubicBSpline.SIxxtransform(isp)
    @inbounds for r in eachindex(du)
        wall_du[r, v, s, 2] = d1[r]
        wall_du[r, v, s, 3] = d2[r]
    end
    return grid
end
