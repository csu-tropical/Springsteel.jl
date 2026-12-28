```@meta
CurrentModule = Springsteel
```

# SpringsteelGrid

The `SpringsteelGrid` type is the unified parametric grid struct that supports multiple basis functions and geometries.

## Grid Struct and Aliases

```@docs
SpringsteelGrid
```
## Grid Parameters

```@docs
SpringsteelGridParameters
```

### Sizing spline axes

Each cubic B-spline direction is defined by its **cell count**: `num_cells_i` (an alias
for `num_cells`), `num_cells_j`, and `num_cells_k`, giving `Dim = cells * mubar` physical
gridpoints and `bDim = cells + 3` spectral coefficients. Supplying the gridpoint count
(`iDim`/`jDim`/`kDim`) instead back-derives the cell count; supplying both is fine when
they agree and an `ArgumentError` when they do not. An unspecified Cartesian j/k axis
defaults to uniform nodal spacing with the i-direction. See
[Sizing a Spline Direction in 2-D and 3-D](cubicbspline.md#Sizing-a-Spline-Direction-in-2-D-and-3-D)
for the full rules.

### Positivity constraints

The `positivity` field opts individual variables into a lower-bounded spline fit, keyed by
variable name and then by direction:

```julia
positivity = Dict("qr" => Dict(:i => 0.0, :k => 0.0))
```

Constrained variables are fitted with `SAtransform_bounded!` instead of `SAtransform!` on
the named legs; every other variable is untouched. Because the B-spline basis is
non-negative, bounding the coefficients bounds the reconstruction *everywhere*, not just at
the mish points. See [Positivity-Constrained Fits](cubicbspline.md#Positivity-Constrained-Fits)
for which legs to bound and which configurations are rejected.

### Axis treatment on the Fourier-azimuth cylinders (RL, RLZ, RLR)

Ring `i` (global index `i' = i + patchOffsetL`) carries the azimuthal wavenumbers
`k ≤ min(max_wavenumber, i')`, and each wavenumber has its own radial spline fit (a cosine and a
sine part). Three opt-in keys change those fits; left unset they are bitwise the transform
without them, and every other geometry refuses them.

```julia
gp = SpringsteelGridParameters(geometry = "RL", iMin = 0.0, iMax = 24.0e3, num_cells = 16,
    vars = Dict("u" => 1, "v" => 2, "h" => 3),
    BCL = Dict("default" => NaturalBC()), BCR = Dict("default" => NaturalBC()),
    wavenumber_cut  = Dict("default" => :ring_zeros),
    axis_regularity = Dict("u" => :vector, "v" => :vector, "h" => :scalar))
```

- `wavenumber_cut = Dict(var => :ring_zeros)` constrains wavenumber `k`'s radial spline to
  vanish (to rounding) at the ring radii that cannot carry `k` (the default, `:none`, fits them
  as zeros but leaves the spline nonzero there and the inverse discards it). Then every
  off-grid evaluation (`regularGridTransform`, `evaluate_unstructured`) agrees with the grid at
  every ring, and the radial flux divergence of a product, summed over the rings that carry each
  wavenumber, telescopes to the wall values (to rounding when the quadrature integrates it
  exactly, `mubar ≥ 4`). The global accuracy is today's; within the first cells of each `k ≥ 3`
  the spline lags its data. The solve stays banded with a ≤ 3-dimensional dense head per
  wavenumber; per-wavenumber splines share their variable's buffers. Underneath it is
  `CubicBSpline.SplineParameters(zero_mish_left = n)`.
- `BCL_wavenumber = Dict(var => Dict(m => BC, ...))` sets the left (axis) BC by wavenumber: an
  entry `m` applies from `m` up to the next key, and wavenumbers below the smallest key keep the
  variable's `BCL`; `m = 0` replaces the wavenumber-0 spline's BC. Values are homogeneous BCs in
  either spelling.
- `axis_regularity = Dict(var => :scalar | :vector)` is the regularity table at `r = 0`. A
  scalar behaves as `r^|m|`: `m = 0` zero slope (R1T1), `m = 1` zero value (R1T0), `|m| ≥ 2`
  zero value and slope (R2T10). A polar vector component (`u_r`, `u_λ`) behaves as
  `r^(|m|-1)`: `m = 0` zero value, `|m| = 1` zero slope and a free value (flow across the
  axis), `|m| ≥ 2` zero value. The exact `|m| = 1` condition also ties `u_r` to `u_λ`, which a
  per-variable BC cannot express. A Dirichlet `u`, `v` for every wavenumber blocks a uniform
  cross-axis flow (an error of 0.69 `U`); `:vector` reproduces it to rounding.

A variable sets `axis_regularity` or `BCL_wavenumber`, not both, and neither key combines with
an inhomogeneous `BCL` (R3X, R1T1X); `:ring_zeros` additionally refuses constrained rings that
reach the cells of an inhomogeneous right BC. Tiles and sub-grids carry the keys; the
multipatch builders give them to the first patch only (the one whose left edge is the user's
`BCL`). Checkpoints store B-vectors, which none of the keys change.

### Capped azimuthal rings on the Fourier-azimuth cylinders (RL, RLZ, RLR)

By default ring `i'` has `N = 4 + 4i'` equally spaced points, the first at `λ = π(i' - 1)/N`,
and carries the wavenumbers `k ≤ N/4 - 1 = i'` (a product of three carried fields is
alias-free on the ring). `max_ring_points` separates the point count from the ring index far
from the axis; `capped_ring_layout` places the capped rings' points. Left at `0` the cap is
bitwise today's grid.

```julia
gp = SpringsteelGridParameters(geometry = "RLR", iMin = 0.0, iMax = 150.0e3, num_cells = 60,
    kMin = 0.0, kMax = 20.0e3, num_cells_k = 20, vars = Dict("u" => 1),
    max_ring_points = 128,               # rings beyond i' = 31 keep 128 points, k ≤ 31
    capped_ring_layout = :cell_stagger,  # the default when a cap is given
    max_wavenumber = Dict("default" => 15))   # optional further truncation
```

- `max_ring_points = N_cap` (a multiple of 4, at least 8) gives ring `i'`
  `N = min(4 + 4i', N_cap)` points and the wavenumbers `k ≤ N/4 - 1`; `max_wavenumber`
  truncates further, `k ≤ min(N/4 - 1, max_wavenumber)`. Every ring inside the cap radius is
  today's ring; the first ring with `N_cap` points, `i'_c = N_cap/4 - 1`, is an ordinary ring.
- `capped_ring_layout` sets the first-point offset of the rings beyond `i'_c`:
  `:cell_stagger` (default) — the rings of one radial spline cell (`(i' - 1) ÷ mubar`) share
  azimuths, consecutive cells are shifted by half a sector `π/N_cap`, and the cell holding
  `i'_c` shares its azimuths; `:aligned` — every ring with `N_cap` points sits on ring `i'_c`'s
  azimuths; `:ring_stagger` — the present half-sector advance per ring, `λ_1 = π(i' - 1)/N_cap`.
  Whatever the offset, the phase filter refers every ring's coefficients to `λ = 0`.
- The spectral array keeps its shape (`b_iDim (1 + 2 kDim)` per vertical mode,
  `kDim = iDim + patchOffsetL`); the wavenumbers above the cap hold zeros, and an inverse
  transform never puts a wavenumber on a ring that does not carry it. The radial spline stage
  still runs over every wavenumber block, so a cap reduces the physical points and the FFTs,
  not the spline-stage cost.
- The layouts are defined on the global ring index, so tiles and multipatch patches
  (`patchOffsetL ≠ 0`) carry exactly the points of the single patch; `createMultiGrid` takes
  `:max_ring_points` and `:capped_ring_layout` as one value for every patch or one value per
  patch (see [Per-patch ring caps](@ref per-patch-ring-caps)). `:ring_zeros` constrains the
  wavenumbers some ring carries, as without a cap; the wavenumbers no ring carries take no
  constraint.

## Geometry Types

```@docs
AbstractGeometry
CartesianGeometry
CylindricalGeometry
SphericalGeometry
```

## Basis Array Types

```@docs
SplineBasisArray
FourierBasisArray
ChebyshevBasisArray
NoBasisArray
```

### Basis type sentinels

```@docs
AbstractBasisType
SplineBasisType
FourierBasisType
ChebyshevBasisType
NoBasisType
```

### Basis interface methods

```@docs
gridpoints
spectral_dim
physical_dim
```

## Grid Factory

```@docs
createGrid
parse_geometry
compute_derived_params
num_deriv_slots
```

## Transforms

```@docs
spectralTransform!
spectralTransform
gridTransform!
gridTransform
```

## Tiling

!!! note "`num_columns` semantics"
    For every grid with a vertical dimension, `num_columns` is the number of **physical,
    z-fastest columns** a driver can advance one at a time, striding by `kDim` — `iDim`
    for `RZ`/`RiRk`, `jDim` for `RLZ`/`RLR`/`SLZ`/`SLR`, and `iDim * jDim` for `RRR`. It
    is never a spectral block count. (`RRR` returned `b_jDim * b_kDim` before v1.1.)

```@docs
calcTileSizes
calcPatchMap
calcPatchMap_multidim
calcHaloMap
calcHaloMap_multidim
allocateSplineBuffer
num_columns
sumSpectralTile!
setSpectralTile!
sumSpectralTile
setSpectralTile
getBorderSpectral
sumSharedSpectral
splineTransform!
tileTransform!
```

## Basis template cache

Every `SpringsteelGrid` construction shares immutable basis state (parameters,
quadrature points, `gammaBC` matrices, FFT plans, etc.) through per-basis
global template caches. Construction is sub-millisecond warm for typical
grid sizes.

```@docs
basis_cache_sizes
clear_basis_caches!
```

## I/O

```@docs
getGridpoints
getRegularGridpoints
regularGridTransform
write_grid
read_physical_grid
check_grid_dims
save_grid
load_grid
grid_border_status
read_netcdf
write_netcdf
```

## Grid Type Reference

The table below lists every grid type available in Springsteel together with its
canonical `geometry` string, descriptive alias strings, and the corresponding
`SpringsteelGrid` type alias.

### Spline-based grids

| Canonical `geometry` | Basis (i × j × k) | Primary type alias | Descriptive aliases |
|:-------------------- |:------------------ |:------------------ |:------------------- |
| `"R"` | Spline | `R_Grid` | `Spline1D_Grid` |
| `"RZ"` | Spline × Chebyshev | `RZ_Grid` | — |
| `"RL"` | Spline × Fourier (cyl.) | `RL_Grid` | `Polar_Grid` |
| `"RR"` | Spline × Spline | `RR_Grid` | `Spline2D_Grid`, `RiRj` |
| `"RiRk"` | Spline × Spline (vertical in k) | `RiRk_Grid` | — |
| `"RLZ"` | Spline × Fourier × Chebyshev (cyl.) | `RLZ_Grid` | `Cylindrical_Grid` |
| `"RRR"` | Spline × Spline × Spline | `RRR_Grid` | `Spline3D_Grid`, `Samurai_Grid` |
| `"RLR"` | Spline × Fourier × Spline (cyl.) | `RLR_Grid` | — |
| `"SL"` | Spline × Fourier (sph.) | `SL_Grid` | `SphericalShell_Grid` |
| `"SLZ"` | Spline × Fourier × Chebyshev (sph.) | `SLZ_Grid` | `Sphere_Grid` |
| `"SLR"` | Spline × Fourier × Spline (sph.) | `SLR_Grid` | — |

### Fourier-based grids

| Canonical `geometry` | Basis (i × j × k) | Primary type alias | Descriptive aliases |
|:-------------------- |:------------------ |:------------------ |:------------------- |
| `"L"` | Fourier | `L_Grid` | `Ring1D_Grid` |
| `"LL"` | Fourier × Fourier | `LL_Grid` | `Ring2D_Grid` |
| `"LLZ"` | Fourier × Fourier × Chebyshev | `LLZ_Grid` | `DoublyPeriodic_Grid` |

### Chebyshev-based grids

| Canonical `geometry` | Basis (i × j × k) | Primary type alias | Descriptive aliases |
|:-------------------- |:------------------ |:------------------ |:------------------- |
| `"Z"` | Chebyshev | `Z_Grid` | `Column1D_Grid` |
| `"ZZ"` | Chebyshev × Chebyshev | `ZZ_Grid` | `Column2D_Grid` |
| `"ZZZ"` | Chebyshev × Chebyshev × Chebyshev | `ZZZ_Grid` | `Column3D_Grid` |

### Alias naming convention

All geometry strings are normalised though a two-step look-up:

1. **Descriptive aliases** (right-hand column in the tables above) are defined in
   `_GEOMETRY_ALIASES` and map to the **canonical** short code on the left.
2. The canonical code then determines which creation function is called.

The rule is: *the more descriptive name is always the alias; the short code is
always the canonical target.*  For example, `"Ring1D"` → `"L"`,
`"DoublyPeriodic"` → `"LLZ"`, `"Polar"` → `"RL"`.

```@docs
R_Grid
RR_Grid
RiRj_Grid
RZ_Grid
RL_Grid
RLZ_Grid
RRR_Grid
RLR_Grid
RiRk_Grid
SL_Grid
SLZ_Grid
SLR_Grid
Spline1D_Grid
Spline2D_Grid
Spline3D_Grid
Polar_Grid
Cylindrical_Grid
Samurai_Grid
SphericalShell_Grid
Sphere_Grid
L_Grid
LL_Grid
LLZ_Grid
Ring1D_Grid
Ring2D_Grid
DoublyPeriodic_Grid
Z_Grid
ZZ_Grid
ZZZ_Grid
Column1D_Grid
Column2D_Grid
Column3D_Grid
```
