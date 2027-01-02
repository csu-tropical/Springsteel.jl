# Changelog

All notable changes to Springsteel.jl are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.5.2] - 2027-01-01

### Fixed

- **The values and the slope of a `hydrostatic = true` reference pressure disagreed on B-spline
  columns** (`calculate_pressure_reference_state`, `exact_pressure_reference_state`). The slope is
  set to `-g*rho_tbar`; the values are its antiderivative, which was taken with `IInttransform` on
  the column itself, filter included. The filter weight `(l_q*DX/2pi)^6` is made for a fit of
  values. In the matrix of the integral it has to be measured against a derivative inner product,
  and the result depends on the unit of length: in metres, at DX = 500 m and l_q = 2, the integral
  of a wave of 12.5 km comes out at 0.60 of its size, and that of 6 km at 0.08. On 50 cells over
  25 km with a tropical sounding the stored pressure was wrong by +217 Pa near 2 km, and its
  derivative differed from the stored slope by up to 3.5 % below 20 km and 27 % near the lid. A model
  that reads the slope in one equation and differentiates the values in another gets a spurious
  source proportional to the vertical velocity.
  - The pressure is now integrated in units of the cell and without a filter, in both builders and in
    the fixed-point sweep. Same column: value error 0.14 Pa, slope difference below 0.06 % everywhere.
    The values converge to the analytic pressure at second order. (Dropping the filter alone would
    leave an error of 1 Pa at 50 cells that doubles with the number of cells, from the
    regularisation of the same matrix.)
  - `dp/dz = -g*rho_tbar` in the stored profile is exact, as before.
  - The 1 % acceptance check compares with a correct integral now. Profiles that are hydrostatic but
    were refused on coarse columns (an isothermal layer on 50 cells, 1.3 %) are accepted.
  - **Who is affected:** references built with `hydrostatic = true` on a spline column. The pressure
    changes by up to 205 Pa on 50 cells over 25 km and 8 Pa on 100 cells (tropical sounding); the sounding
    builder's densities, temperature, energy, supersaturation density and sound speed follow it.
    Results seeded from such a reference have to be made again, and a run should not be continued from a
    checkpoint of perturbations about the old one.
  - Unchanged: `hydrostatic = false`, the entropy-based references and `IInttransform` itself
    (bitwise); Chebyshev columns (to rounding, see the next entry).
- **`calculate_pressure_reference_state(...; hydrostatic = true)` failed on coarse or deep columns**
  with `DomainError: Exponentiation yielding a complex result` (three points per cell, 25 km: 26
  cells or fewer with a midlatitude squall-line sounding, 22 or fewer with a tropical one; one point
  per cell: up to 100 cells; 35 km and higher: every column tried, up to 160 cells). The fixed point on
  the pressure alternates around the solution and amplifies the error of its start by the depth of
  the column in scale heights. The start was a log-pressure march that uses the temperature of the
  level below and is too high by an amount proportional to the level spacing, so on a coarse column
  the next pressure was negative. The sweep now starts from the Exner function, in which hydrostatic
  balance is a single integral.
  - Columns that converged before converge to the same state: 22 columns compared, pressure equal to
    3e-13 and every profile to 1.1e-12, relative. `hydrostatic = false` keeps its start and its five
    sweeps, bitwise.
  - Where no positive pressure is found (a column deeper than the atmosphere of the sounding, or too
    coarse for its depth) the error gives the cells and levels of the column and the remedy, for
    `hydrostatic = false` too. The 1 % acceptance check names them as well.

## [1.5.1] - 2026-12-20

### Fixed

- **`save_grid` / `load_grid` lost the border of a nested child.** The boundary data of an
  inhomogeneous condition is kept outside `params`, `spectral` and `physical`, and none of it
  was written: the R3X border coefficients of a child patch or of `set_boundary_values!` (each
  i-spline's `ahat` on R, RR, RZ, RiRk, RRR; the per-wavenumber registry on RL, RLZ, RLR, SL,
  SLZ, SLR), the R1T1X wall derivatives of `set_wall_derivatives!` (RiRk), inhomogeneous j- and
  k-splines, and coefficient lower bounds set at run time (`set_lower_bound!`). The stored arrays
  were right, but every transform, interpolation or regular-grid output of the RELOADED grid used
  a zero border (6.8 m/s error in u near the border of a nested RLR vortex child). All of it is
  now saved and restored, and the reloaded grid transforms bitwise as the saved one (same
  process; another process may choose other FFTW plans). Grids without such data are bitwise
  unchanged. New test file `save_load_border.jl` (group `multipatch`).
  - The centre of a relocated patch (`grid_center`; RL, RLZ, RLR) was lost in the same way: a
    moved patch came back at `(0.0, 0.0)`. It is saved and restored too, and the next
    `relocate_grid!` accumulates on it. No transform reads the centre.
  - File format 1.2: the 1.1 contents plus the groups `border` and `bounds` and the key
    `grid_center`. Older Springsteel versions read a new file as they read their own (the
    additions are ignored: zero border, no warning).
  - Files of format 1.0/1.1 still load. They cannot say what the border was: if the grid has an
    R3X or R1T1X condition, `load_grid` warns and leaves it zero, to be set again from the parent.
    The new `grid_border_status(filename)` returns `:stored`, `:homogeneous` (nothing to store),
    `:unset` (the condition exists but no data had been given when the grid was saved) or
    `:unknown` (an older file of such a grid). Run-time bounds missing from an older file are not
    detectable, nor is a lost centre: it loads as `(0.0, 0.0)`, without a warning.
- **The registries of per-grid state can be read while another task writes them.** The
  per-wavenumber borders and the centres were kept in plain `Dict`s without a lock: loading,
  coupling or relocating one grid in a task while another task transformed a different
  Fourier-azimuth grid could miss a border or crash. They are now copy-on-write: lookups take
  one atomic load, no lock and no allocation, and only adding or removing a grid's entry copies
  the table. One grid still belongs to one task at a time.
- **`relocate_grid!` of a multigrid with `embedded_in` did not record the move of its outermost
  patch**, whose `grid_center` stayed `(0.0, 0.0)` while the other patches' moved.
- **`evaluate_unstructured`, `evaluate_grid_points` and `interpolate_to_grid` could return old
  values** on RL, RLZ, RLR, SL, SLZ and SLR. Their radial solves are cached per grid and
  variable, and the cache was validated by a hash of the spectral column alone. Two changes went
  unseen:
  - a changed border (a payload applied to a coupled child, its removal, or `ahat` set on the
    splines) with the same spectral coefficients: the evaluation used the old border (0.0015
    instead of 0.60 near the border of an RL child). `gridTransform!` was right;
  - a changed spectral coefficient of a column of 8192 or more, coupled or not: Base's `hash`
    reads only a sample of such an array (on an RLR grid with 18 239 coefficients, 191 of 286
    single-coefficient changes tried were missed). A transform that changes every coefficient was
    always seen.

  An entry now keeps the spectral column and the border it was solved from and is used only while
  both are the same bit for bit. Nothing has to be invalidated by the caller. Evaluations of an
  unchanged grid allocate as before and find their entry 3 to 7 times faster on grids of up to
  50 000 coefficients per variable (the same at 670 000). New test file
  `evaluate_border_cache.jl` (group `multipatch`).
- **`splineTransform!` on a coupled (R3X) RLZ, SL, SLZ or SLR patch ignored each wavenumber's
  border.** The B to A step of the tiled path solved every wavenumber and vertical level with
  whatever `ahat` the shared radial spline last held; `tileTransform!` then gave fields that differed
  from `gridTransform!` by up to the size of the field. Both methods (whole patch, patch and tile)
  now load the border of each slot, as those of RL and RLR have done since 1.1, with one lookup per
  call and no new allocation. RL, RLR and patches without a border are bitwise unchanged. New test
  file `coupled_spline_transform.jl` (group `multipatch`).
- **`interpolate_to_grid` / `interpolate_to_grid!` between two grids of the same geometry, without a
  `coordinate_map`:**
  - RL to RL and SL to SL threw a `BoundsError` (they were sent to the RR path); they now go through
    `evaluate_unstructured`, as RLZ, RLR, SLZ and SLR do, and see a coupled source's border;
  - RRR to RRR read the radial splines with the j and k modes exchanged: wrong for a source with an
    inhomogeneous border (error of 224 on a field of size 13), unnoticed without one;
  - RR, RZ and RRR threw a `DomainError` for a target that reaches past the source, whatever
    `out_of_bounds` said; the documented `NaN` or fill value is now returned.

  Other results are bitwise unchanged. New test file `same_geometry_interpolation.jl` (group
  `interpolation`).
- **`SpringsteelProblem` with an inhomogeneous border (R3X) on Cartesian grids:**
  - the workspace kept the border of the moment it was built: `solve!` / `solve` after a new
    `set_boundary_values!` or interface payload used the old one. The border is now compared at every
    solve and its corrections are recomputed when it changed; an unchanged one costs a comparison,
    without allocating;
  - on RR, RiRk and RRR the border was put into the system in the wrong space (the
    B-coefficients that the modes carry, where the operator matrices take A-coefficients): errors of
    the size of the field from the first solve. In 1.5.0 this affected borders coupled from a parent
    patch; `set_boundary_values!` on RR and RiRk had the opposite error (see below), and the two
    cancelled. RZ with a non-R0 vertical condition now applies that condition to the border as
    `gridTransform!` does.

  R grids, RZ grids with R0 verticals and every problem without such a border are bitwise unchanged
  while the border stays the same. New test file `solver_border.jl` (group `solver_problem`).
  - an R3X border on RZ together with a non-zero Chebyshev wall value or slope: the wall value was
    imposed on top of the border's own, wrong near the border (0.64 on a field of 10);
  - R3X and R1T1X data on the j and k splines (RR, RiRk, RRR) was ignored: solved as the homogeneous
    condition, an error of up to the size of the field. It is now read at every solve, like a border
    in i. Block systems, which cannot use it, throw an `ArgumentError` when they are solved with
    non-zero data.
- **`SpringsteelProblem` took ordinary points for wall points.** The rows that hold a Chebyshev wall
  condition were found by comparing each row of the operator with the same product computed another way,
  to the last bit. Whether the two agree depends on the processor and the size of the matrix. Where they
  did not, the equation of that point was solved with a right-hand side of zero, without an error. Seen
  on RR and RiRk on x86-64 (1 to 7 % of the points; an error 6 to 9 times the right one) and on RRR
  on x86-64 and Apple arm64 (6 to 45 % of the points; an error 11 times the right one). The rows are now
  recorded where the condition is imposed. This also imposes a homogeneous Dirichlet condition whose row is
  the same as the operator's (`1.0 * ∂ᵢ^0 * u => f` with `u = 0` at the walls gave `u = f` there).
- **`SpringsteelProblem` refuses RL, RLZ, RLR, SL, SLZ and SLR grids** with an `ArgumentError`, as does
  `assemble_operator`. Their rings differ from radius to radius, and the solver took the first one for
  all: a problem of 756 points was solved for 144, without an error. `operator_matrix` still works.
- **`solve(prob).grid` can be passed to `gridTransform!`, as documented.** Its `spectral` held the
  operator's coefficients in the operator's order, not the grid's B-coefficients, and the transform gave
  a field of another size altogether; the border and wall data were missing too. `sol.coefficients` and
  `sol.physical` are the same numbers as before, except that `sol.coefficients` on a grid with
  `b_kDim < kDim` is no longer cut short. Code that read the operator's coefficients from
  `sol.grid.spectral` has to read `sol.coefficients`. New test file `solution_grid.jl` (group
  `solver_problem`).
- **Tiles of SL, SLZ and SLR patches sit on the patch's rings.** Every tile but the last had fewer points
  per ring than the patch and every tile but the first had other azimuths, so the tiles did not sum to the
  patch's coefficients (7.6e-4 on 0.24). Results of tiled spherical runs change: more points in the inner
  tiles, and `patchOffsetL` of a spherical tile is now such that `iDim + patchOffsetL` is the patch's
  number of latitudes. Untiled patches and the cylindrical grids are bitwise unchanged. New test file
  `spherical_tiles.jl` (group `tiling`).
- **`interpolate_to_grid!` between two grids of one geometry takes `coordinate_map`**, as
  `interpolate_to_grid` does, and a map between two R grids no longer throws. The guide's example of a map
  used a matrix of points; a map takes the coordinates of one point.
- **Output only: `regularGridTransform` of a coupled (R3X-pinned) patch on RL, RLZ, RLR, SL,
  SLZ, SLR ignored each wavenumber's border coefficients.** These grids solve every
  wavenumber (and every vertical level) of a variable on the same few radial splines, so a
  child patch keeps each wavenumber's border trio in the per-wavenumber registry, and
  `gridTransform!`, `evaluate_unstructured` and `evaluate_grid_points` load that slot into the
  spline before each solve. `regularGridTransform` did not: every wavenumber was solved with
  whatever `ahat` the shared spline last held, so the regular-grid output of a nested child
  was wrong within a few cells of its pinned border (on a 2:1 RL nest the wavenumber-2
  amplitude at the child's border radius came out 0 against 0.268; values off by up to 0.47
  at the border, 0.02 three cells in). It now loads the registry slot exactly as
  `gridTransform!` does, and agrees with `evaluate_unstructured` / `evaluate_grid_points` to
  rounding in every output slot. Only the regular-grid output changes, including the
  regular-grid files of `write_grid` and `write_netcdf`: the model state, `gridTransform!`
  and the interface payloads were already right. Grids without a registry entry (every
  unpinned grid) are bitwise unchanged. New test file `regular_grid_border.jl` (group
  `multipatch`).
- **Output only: the RiRk off-mish evaluators ignored positivity bounds.** `gridTransform!` on
  RiRk fits the i-leg with `SAtransform_bounded!` on every derivative pass and the k-leg on the
  value pass; `regularGridTransform`, `evaluate_grid_ipoints!` (the two-way nesting feedback
  primitive) and `evaluate_unstructured` used the unbounded `SAtransform!`. On a variable with a
  positivity bound their output went negative where the model state is non-negative (a narrow
  rain shaft: minimum -3.1e-2 against 0, up to 36% of the peak different, on most points of the
  grid). They now bound exactly where `gridTransform!` does and reproduce it at the mish in
  every slot. Unbounded variables are bitwise unchanged.
- **Output only: R1T1X wall data in the RiRk off-mish evaluators.** `gridTransform!` installs
  each column's stored wall derivative (`wall_du`, set by `set_wall_derivatives!`) into the
  shared k-spline's `ahat` before that column's solve. `regularGridTransform`,
  `evaluate_grid_ipoints!` and `evaluate_unstructured` did not: every output column was solved
  with whatever `ahat` the shared spline last held, so near an R1T1X wall their output was wrong
  (at the wall, the value off by up to 22% of its maximum and the vertical derivative by 7x)
  and depended on what had been transformed before. They now install the stored wall data
  interpolated to the evaluation point's x by 4-point Lagrange interpolation through the
  i-mish columns (each stored level separately, so the caller's x-derivative levels are used
  as stored; one-sided at the patch ends, wrapped on a periodic i). The interpolant returns the
  stored value at a mish column, so the evaluators reproduce `gridTransform!` there in every
  slot; between columns the error is that of the native field (O(DX^4) for the wall data
  itself). `gridTransform!` and `set_wall_derivatives!` are unchanged; grids and variables
  without R1T1X wall data are bitwise unchanged.
- **`evaluate_unstructured` on RiRk threw a `BoundsError` for every variable but the first**
  (the k scratch spline was indexed `[1, v]` on the one-dimensional RiRk k-basis).
- **`interpolate_to_grid` (and `interpolate_to_grid!`) from RiRk to RiRk threw a
  `MethodError`**: the same-geometry (i, k) path assumed a Chebyshev k. A spline k now goes
  through `evaluate_unstructured` on the target's mish points; RZ is unchanged.
- New test file `regular_grid_rirk_native.jl` (group `multipatch`) for the four RiRk items above.
- **Chebyshev columns: derivatives, integral, solver matrices and boundary conditions were
  inconsistent with the expansion they hold. RESULTS CHANGE for every Chebyshev column with a
  non-R0 boundary condition (RZ, RLZ, SLZ, Z, ZZ, ZZZ, LLZ verticals).** A column holds
  `u = a₁ + 2 Σ a_k T_{k-1} + a_N T_{N-1}` (half weight on the first and last coefficients).
  `CIxcoefficients` gave the last coefficient full weight and left `ax[N]` unset: `d/dz` was
  off by `a_N T'_{N-1}/scale` (zero at interior nodes, `(N-1)² |a_N| / |scale|` at the two end
  levels), `d²/dz²` at every level, and the four-argument `CIxtransform` returned the caller's
  stale `ax[N]`. The solver's `dct_1st_derivative` / `dct_2nd_derivative` had the same error in
  their last column. The Neumann (`R1T1`) `gammaBC` enforced that full-weight slope, so a
  Neumann column reported a zero wall slope its polynomial did not have, and the two-sided
  combinations with a Neumann wall (`R1T1/R1T1`, `R1T0/R1T1`, `R1T1/R1T0`) enforced neither
  wall's condition for general input. `CIIntcoefficients` was exact only when the top two
  coefficients vanished. All are now exact for the represented polynomial. Every combination
  with a Neumann wall is one joint projection onto the TRUE wall value/slope, along the Wang
  et al. (1993) correction directions for a Neumann wall (`1/c` bottom, `(-1)ⁿ/c` top, flat
  across the modes) and the existing directions for a Dirichlet wall; both walls are enforced
  for every combination and size. `R0`, `R1T0` alone, `R0/R1T0` and `R1T0/R1T0` are bitwise
  unchanged. (The least-change direction in the trapezoid-weighted nodal norm, `∝ n²` for a
  slope, was measured as the alternative: in a compressible-model RZ test it first failed at
  step 107 against 190 for v1.5.0 and 213 for the Wang direction in an explicit density
  current, and at 797 against 806 / 806 in a semi-implicit run near its limit.) The off-mish
  evaluators use closed forms at the end levels. Since `a_N` comes from the boundary-condition
  correction (the transform's filter / truncation leaves it ~0 otherwise), `R0/R0` columns change
  only by rounding at the end levels of the regular-grid derivative output. New test file
  `chebyshev_calculus.jl`. Fixture `ring_rule_default.jld2`: the RLZ case's regular-grid
  z-derivatives at the two end levels were amended (83 sampled entries, max change 1.2e-7,
  3e-9 relative); everything else recorded there is bitwise unchanged.
- **`set_boundary_values!` (RR, RZ, RiRk) built the R3X border trio from the secondary
  direction's A-coefficients**, while each mode's i-spline carries its B-coefficient: the pinned
  border carried the wrong profile (native field off by 40 to 430 against an analytic field with
  a 1e-3 representation error on a 10 x 16 child; RZ was right only for R0/R0). Now from `b`.
  Coupled patches using `PatchInterface` / `compute_interface_payload` were not affected. New
  test file `set_boundary_values_space.jl`.
- **`gridTransform!` on a `Z` grid with an odd `iDim` threw "FFTW plan applied to output with
  wrong memory alignment"**: the in-place `CIxtransform` / `CIxxtransform` (and `FIxtransform` /
  `FIxxtransform`) applied an FFTW plan directly into an odd-length column view of the physical
  array, 8 bytes off the plan's alignment. Such buffers are now filled through the basis's own
  scratch vector (same values). New test file `odd_length_views.jl`.

### Performance

- **Transforms of a coupled Fourier-azimuth patch look its border up once per call**, not once per
  wavenumber and level. Each lookup cost about 0.4 µs, half the time of `splineTransform!` on a
  coupled child. Minimum times on RL and RLR children of 16 radial cells: `splineTransform!` 36 to
  48 % shorter, `apply_interface_payload!` 15 to 18 times faster (RLR: 1.5 ms to 0.09 ms),
  `gridTransform!` about 10 % on RLR. Results are bitwise unchanged, and so are uncoupled grids and
  the Cartesian ones. A patch first coupled, or cleared, by another task while one of its
  transforms runs keeps the state it had when the call began (one patch per task, as before).

## [1.5.0] - 2026-12-13

### Added

- **Capped azimuthal rings on RL, RLZ, RLR: `SpringsteelGridParameters.max_ring_points` and
  `capped_ring_layout`.** `max_ring_points = N_cap` (0, the default, is the present rule,
  bitwise) gives ring `i'` `N = min(4 + 4i', N_cap)` points and `k ≤ N/4 - 1` wavenumbers, the
  present dealiasing relation; `max_wavenumber` truncates further on every ring. Beyond the cap
  the first-point offsets follow `capped_ring_layout`: `:cell_stagger` (default; one set of
  azimuths per radial spline cell, half a sector between cells), `:aligned`, or `:ring_stagger`
  (the present per-ring half-sector advance at fixed `N`). The ring point counts, offsets and
  wavenumber limits are now read from each ring's `FourierParameters` everywhere (transforms,
  tiles, tile sizing, the RLR k-filter, relocation, scratch sizing) instead of `4 + 4i'` and
  `k ≤ i'`; the spectral layout is unchanged. Carried by tiles, `_update_gp`, sub-grids,
  `save_grid`/`load_grid` and `createMultiGrid` (`:max_ring_points`, `:capped_ring_layout`).
  New test group `capped_rings`, including a check of the default grids, transforms and tiles
  against the outputs recorded on the commit before the option: on every platform the
  default and its equivalent spellings (cap 0, a cap no ring reaches, every layout) are
  bitwise equal to each other and the ring table, azimuths and gridpoints equal the
  recording exactly; the transform outputs equal the recorded bits on the recording platform
  and the recorded values elsewhere (to 1e-13 spectral, 1e-10 outputs; measured 2e-16 and
  4e-13 across Julia 1.10–1.13 on aarch64 and x86_64).
- **Per-patch ring caps on multigrids (stepped nests).** `createMultiGrid` takes
  `:max_ring_points` and `:capped_ring_layout` either as one value for every patch (the
  previous behaviour, bitwise) or as one value per patch, in patch order (a vector or tuple;
  `0` = no cap for that patch); lengths and values are checked, and a bad entry names its
  patch. Each patch applies its own cap to its own global ring index, so annuli whose first
  ring is already at the cap hold a constant ring count, and caps doubling outward give a
  stepped nest (azimuthal spacing within ~2× in each annulus, conformal rings in each
  patch). At an interface whose sides carry different top wavenumbers `K_p` (primary) and
  `K_s` (secondary), `PatchInterface` now couples `k ≤ min(kDim_p, kDim_s, K_s)`: a
  secondary keeps no border data for a wavenumber none of its rings carries. Before, such
  borders (from a primary with a larger cap) stayed in the secondary's wavenumber registry:
  invisible on its rings but summed by `evaluate_grid_points` and relocation (measured 0.11
  to 0.28 of the field at the secondary's own ring points, and 5.1e-3 relative aliased back
  onto its rings by a zero-shift relocation when the caps differ by 4×). Wavenumbers the
  secondary carries but the primary does not (`K_p < k ≤ K_s`) receive the primary's zero
  border, as on uncapped chains, so the secondary holds them at zero at that interface.
  Tested on RL, RLZ and RLR for chains, coarse-fine-coarse chains and embedded nests with
  caps doubling and quadrupling outward, decreasing outward, and capped next to uncapped
  patches: exact (≤ 2.8e-14 relative) for fields each patch can hold whose wavenumbers above
  a primary's `K_p` vanish to third order at that primary's interface, C² continuous across
  every interface, ring-consistent, and round-tripped by zero-shift relocation, tiles and
  `save_grid`/`load_grid`. With one cap for the whole radius no primary carries more than
  its secondary, so the wavenumbers no longer sent had exact-zero borders: scalar-cap and
  uncapped multigrids are bitwise unchanged (asserted in the tests; also checked against the
  previous commit on 120 configurations including payloads, `evaluate_grid_points` and
  relocation). New file `test/capped_rings_multipatch.jl` in the `capped_rings` group.
- **Relocation of RLR grids** (spline radius × Fourier azimuth × spline vertical):
  `relocate_grid` and `relocate_grid!` accept RLR grids, which used to throw
  `ArgumentError` (and `grid_center`, which had no RLR method), with the RL/RLZ API
  unchanged: every boundary option (`:nan`,
  `:nearest`, `:azimuthal_mean` and `:bc_respecting` through the per-point path),
  `taper_width`, and multigrid `relocate_grid!` on RLR chains, including offset patches and
  an `embedded_in` outer grid (an RRR outer grid is read in `(x, y, z)`). The fast path is
  the RLZ one with a B-spline vertical: the Fourier sum of the source's radial splines gives
  each shifted column's vertical B-coefficients, `SAtransform!` applies the vertical BCs and
  `l_q` filter, and the column is read at the vertical mish points; ring point counts and
  azimuths are read from the target's ring objects. All variables and all seven physical
  slots are filled by the grid's own refit. Measured: a zero shift equals one transform round
  trip in every slot to 1e-10 (also with `wavenumber_cut = :ring_zeros`, `axis_regularity`
  and `max_wavenumber`); a separable field `f(x, y)·g(z)` relocates to the RL relocation of
  `f` times `g` after one more vertical round trip, to 1e-12, for every boundary option,
  with a taper, and on single and embedded chains; on a 20-cell grid shifted by
  `(0.7, −0.4)` and `(−0.5, 0.9)`, fields odd in `y` and non-separable in `z` are within
  3× the error of a direct fit of the exact shifted values in value, ∂r, ∂λ and ∂z, and the
  fast path agrees with the per-point path to 1.3e-6. The per-point path's out-of-bounds
  wavenumber-0 fill and taper now evaluate a B-spline vertical as well as a Chebyshev one
  (bitwise unchanged on RLZ). Cost per horizontal point is one Fourier sum over the vertical
  B-coefficients, one banded vertical solve and one mish evaluation; 1.4 s for a 354,240-point
  grid, where RLZ takes 2.1 s at the same size.
- **The secondary's free-fit border payload: `compute_free_border_payload` and
  `compute_free_border_payload!`.** The mirror of `compute_interface_payload` for the other
  end of an interface: for every slot the parent's payload fills (and in its layout, slot
  order and normalisation), the border trio the secondary's own fit of its B-vector would
  have with the interface side's R3X constraint removed (R0 there; every other spline
  parameter, the other side's BC and border data, per-wavenumber axis BCs and ring-zero
  constraints the secondary's). A caller can blend `(1 - a) P + a F` elementwise and apply it
  with `apply_interface_payload!` to relax a child's border toward its parent instead of
  resetting it; since the R3X fit is affine in the border data, the result is the same blend
  of the pinned and the free fits. Every scheme (`:per_mode` R, RZ, RR, RiRk, RRR;
  `:reused_2d` RL, SL; `:reused_3d` RLZ, RLR, SLZ, SLR), ring caps including unequal
  per-patch caps (the coupled range `k ≤ min(kDim_p, kDim_s, K_s)`), two-sided secondaries
  (`free_sides = (:left, :right)` frees both), and an explicit B array (`spectral`, for
  callers whose `secondary.spectral` holds A-coefficients). Computed on the secondary's own
  splines through the border Schur complement (no new spline is built), reading only: neither
  patch is modified, and nothing else changes when it is not called. Measured (test file
  `test/free_border_payload.jl`, `multipatch` group, aarch64, Julia 1.12): against an R0
  clone of the secondary built by `createGrid`, ≤ 8.3e-15 relative; for a field both patches
  represent exactly, F = P to ≤ 5.2e-14; feeding F back reproduces the free fit to ≤ 4.5e-15
  per slot and ≤ 2.1e-13 through `gridTransform!`; the blend to ≤ 1.9e-15 per slot.

### Changed

- **Faster per-point evaluation on the Fourier-azimuth grids, bitwise unchanged.**
  `evaluate_unstructured` on RL, RLZ, RLR, SL, SLZ and SLR (and so the per-point
  relocation path behind `:bc_respecting`, the out-of-bounds lookup of an embedded
  multigrid, and `interpolate_to_grid` from these grids) computes a point's four radial
  B-spline weights once and applies them to every wavenumber slot and vertical stripe
  instead of calling `basis` again for each, and in 3-D evaluates points that share their
  radius and azimuth (bit-for-bit, in any order) as one column: one Fourier sum and one
  vertical transform per column, then the column at each point's height. The terms and
  their order are those of the per-point evaluation, so every value is bitwise identical
  (checked against the previous implementation on 1.04 million points: structured,
  shuffled, random and repeated-column sets with cell edges, domain boundaries and
  out-of-range points, coupled, capped and `:ring_zeros` grids, all six geometries). The
  routines no longer allocate a points × stripes × slots scratch array (11 GB for 100,000
  points on a 60 × 20-cell RLZ grid) nor keep it per grid. Measured on one thread, 60 radial
  × 20 vertical cells, 100,000 points: RLR 37 s → 2.1 s scattered, 0.11 s in columns; RLZ
  49 s → 3.9 s and 0.23 s; RL 1.0 s → 0.27 s. A per-point (`_relocate_core!`) relocation of
  that RLR grid (4.0 million points), not feasible before, takes 3.8 s (RLZ 7.4 s).
  `evaluate_grid_points` (the collar primitive of radially nested models) shares the radial
  weights in the same way on RL and computes cos kλ, sin kλ once per column instead of once
  per vertical stripe on RLR, also bitwise: a 2-ring × 400-point collar on a 60 × 20-cell
  grid with 3 variables takes 53 → 10 ms (RL) and 172 → 58 ms (RLR, 60 heights).

### Fixed

- **Behaviour correction: the fast relocation paths of RL and RLZ (`relocate_grid`,
  `relocate_grid!`, and the patches of a multigrid `relocate_grid!` that have no outer
  environment) mirrored every odd-in-λ component of the source.** Their per-ring Fourier
  synthesis added the half-complex sine slot, which holds minus the sine amplitude, so the
  source was read at `(x, −y)` instead of `(x, y)`: the same sign error that 1.4.0 fixed in
  `regularGridTransform`. Measured on a 10-cell RL grid of radius 10 holding
  `1 + 0.3x − 0.2y + 0.02xy`: a zero-shift relocation erred by 5.1 (it now equals one transform
  round trip of the grid to 1e-10), and a shift of `(0.7, −0.4)` by 3.4 against the shifted
  analytic field. On a Gaussian-weighted version of that field the fast path now agrees with
  the `evaluate_unstructured` path (the one `boundary = :bc_respecting` takes) to 1e-6, the
  difference being their out-of-bounds fill radius. Fields even in `y` were unaffected,
  which is why the axisymmetric and `x`-shift tests passed. Relocated asymmetric fields change
  accordingly. The `:bc_respecting` path, the out-of-bounds lookup of an embedded multigrid's
  outer patch, `evaluate_unstructured`, `evaluate_grid_points` and `regularGridTransform`
  already used the right sign.
- **The RLZ fast relocation path filled out-of-bounds points with 0 under `:azimuthal_mean`
  and `:nearest`.** It evaluated the radial splines only at in-bounds points (whenever a ring
  had any out-of-bounds point), so the fill read zeros where the RL path reads the source at
  the clamped source radius: the wavenumber-0 value for `:azimuthal_mean`, the full sum for
  `:nearest`. It now evaluates every point at its clamped radius unless the strategy is
  `:nan`, and an RLZ relocation of a field linear in `z` equals the RL relocation of its
  horizontal part at every level, for every boundary option and with a taper, to 9e-15
  (it was off by 1.7 under `:azimuthal_mean` and 6.6 under `:nearest` on a 10-cell grid
  shifted by `(3, −2)`).
- **Wrong parent-to-child payload from the middle patch of a 3+ patch chain on the
  Fourier-azimuth grids (RL, RLZ, RLR, SL, SLZ, SLR).** `compute_interface_payload!`
  (and so `update_interface!` and `multiGridTransform!`) solved every wavenumber and
  vertical level of the sending patch on the shared radial splines without restoring that
  slot's coupled-border `ahat` from the registry, so a patch that is itself an R3X child
  sent its own child border data solved with the `ahat` of whichever slot was solved last
  (after `gridTransform!`, the last level and wavenumber). The kernels now restore the slot
  before each solve, as `gridTransform` does. Measured on 8-cell patches with wavenumbers
  0-3: the middle patch's payload was off by 3e-4 to 2e-3 of its magnitude (RL, RLZ, RLR,
  SL, SLZ, SLR) and is now at rounding; the innermost patch's field moves by 2e-4 to 1.2e-3
  relative (RL, RLZ, RLR, SLR). The outermost parent's payload
  and every 2-patch single-sided chain are bitwise unchanged, as are the per-mode grids
  (R, RR, RRR, RZ, RiRk).
- **A child that receives R3X data on both sides (embedded nest, or the fine middle patch
  of a coarse-fine-coarse chain) on those grids lost the first side's border trio in every
  registry slot but the last.** `apply_interface_payload!` copied the shared spline's whole
  `ahat` into each slot, so the second side's apply wrote the first side's trio of the last
  slot into all of them. The apply now loads the slot before writing its trio (once the grid
  has a registry entry; the first apply builds the registry exactly as before). Measured:
  the fine middle patch's error against the exact field fell from 0.44 to 7.0e-4 (RL) and
  from 1.03 to 4.0e-3 (RLR) relative. Single-sided children are bitwise unchanged.
- **Relocating a patch that receives border data from a parent read its coupled borders as
  zero (RL, RLZ, RLR; capped or not).** Every relocation path (`relocate_grid`,
  `relocate_grid!` and the patches of a multigrid `relocate_grid!`; the fast paths, the
  per-point path behind `:bc_respecting` and the outermost patch of an `embedded_in`
  multigrid) reads the source through an evaluation grid, a fresh
  `createGrid(source.params)` holding a snapshot of the spectral data. A fresh grid has no wavenumber-registry entry, so the per-slot `ahat` that an
  R3X child holds after `update_interface!`/`multiGridTransform!` was not restored before the
  radial solves and the child's borders were evaluated with `ahat = 0`. The evaluation grid
  now carries a deep copy of the source's registry entry for the duration of the relocation,
  removed afterwards together with the evaluation grid's ahat-cache entries (also when the
  relocation throws); the source's entry is not touched. The per-point path's wavenumber-0
  out-of-bounds fill and taper now restore each vertical stripe's k = 0 slot before their
  solve as well. Measured: a zero-shift `relocate_grid!` of a coupled multigrid (3-patch
  chain, coarse-fine-coarse and embedded; RL, RLZ, RLR; capped and uncapped) erred by
  3.0e-2 to 5.3e-2 of the field on every registry-carrying child and now equals one
  transform round trip of each patch to 1.4e-15; the fast and per-point paths agree with a
  taper, and the per-point wavenumber-0 fill equals the azimuthal mean of the coupled
  source. Uncoupled grids (no registry entry) are bitwise unchanged. Relocated coupled
  children change accordingly. Not fixed: the non-mutating `relocate_grid` of a child
  returns a fresh grid with no registry entry, whose own refit applies the R3X BCs without
  the parent's border data (0.5 to 1.0 relative at zero shift; recorded as `@test_broken`);
  relocate the child in place or the whole multigrid.

## [1.4.0] - 2026-12-04

### Added

- **Radially weighted Galerkin spline transform: `SplineParameters.weight` and
  `SpringsteelGridParameters.i_weight`** (`:none`, the default, or `:radial`). `:radial`
  reads the spline coordinate as a radius and fits in the cylindrical metric, minimising
  `Σ W r (u − f)² + ε_q ∫ r (u‴)² dr`, so with the test function `ψ = 1` (in the space
  under R0, R1T1, R1T2) the transform preserves `∫ f r dr` exactly. Unweighted, that
  needs `ψ = r` in the space, which a zero-gradient (R1T1) axis or wall removes: the old
  fit did not conserve the mass of a cylinder. The weight enters the SB projection and the
  `(P + Q)` Gram (so the R3X/R1T1X `ahat` path and the positivity limiter's mass weights
  follow); the evaluation and the integration operators are unchanged.
  `i_weight` is accepted on the R, RZ and RiRk grids (an axisymmetric cylinder read off a
  Cartesian spline-i grid) and on the Fourier-azimuth cylinders RL, RLZ and RLR, where
  every radial spline takes it: wavenumber 0 and the cosine and sine parts of every `k`.
  By ring Parseval the fit in the cylindrical metric decouples into one radial fit per
  wavenumber and part with the same weight, so the refit is one projection, self-adjoint
  in `Σ W r (2π/N) f g`; wavenumber 0 carries `∫ f r dr dλ`. It is carried by tiles,
  `_update_gp` and sub-grids. The spherical and the Cartesian 2-D/3-D spline grids refuse
  it, as do periodic BCs and `xmin < 0`. `:none` is bitwise the old transform on every
  grid, and its parameter hash is unchanged.

- **Wavenumber cut of the cylinder radial fits: `wavenumber_cut = Dict(var => :ring_zeros)`**
  (RL, RLZ, RLR; per variable with a `"default"` key; `:none`, the default, is the old
  transform). Ring `i` carries the wavenumbers `k ≤ patchOffsetL + i`, but wavenumber `k`'s
  radial spline was nonzero at the rings that cannot carry it, so the ring-summed radial flux
  divergence of a product did not telescope and the regular-grid / unstructured evaluation
  disagreed with the grid at the inner rings. `:ring_zeros` constrains that spline to vanish
  (to rounding) at exactly those ring radii. Measured: the flux divergence of a product
  telescopes to 1e-15 at `mubar = 4` (1e-5 … 5e-9 without; at `mubar = 3` the Gauss-3 defect
  remains, up to 2.9× today's), off-grid evaluation agrees with the grid to 1e-12
  at every ring, the global error of `r^k cos kλ` fields (k = 0 … 8) and of a displaced
  Gaussian is today's, and within the first cells of each `k ≥ 3` the spline lags its data
  (near-axis error up to 75× today's on the tiny `r^k` amplitude there). Implemented as
  `CubicBSpline.SplineParameters(zero_mish_left = n)`: an equality-constrained fit whose solve
  stays banded (the banded factor of the reversed open-form matrix, shared by every `n`, plus a
  dense head of at most 3 × 3); each wavenumber's spline shares Γ, the `(P + Q)` matrix and its
  variable's working buffers, so a 300-cell RL grid with ragged truncation takes 3.5 MiB of
  i-basis instead of 1.7 MiB (the `:ring_knot` prototype took 946 MB), and `gridTransform!`
  costs the same. B-vectors, halos and checkpoints are unchanged. Refused on other geometries,
  with an inhomogeneous left BC, and when the constrained rings reach the cells of an
  inhomogeneous right BC.
- **Per-wavenumber axis boundary condition on RL, RLZ, RLR: `BCL_wavenumber` and
  `axis_regularity`.** The left BC of a variable was applied to every wavenumber's radial
  spline. `BCL_wavenumber = Dict(var => Dict(m => BC, ...))` sets it by wavenumber (entry `m`
  applies from `m` up to the next key; below the smallest key the variable's `BCL` stays; `m = 0`
  replaces the wavenumber-0 spline's BC), and `axis_regularity = Dict(var => :scalar | :vector)`
  is the regularity table at `r = 0`: a scalar `m = 0` zero slope, `m = 1` zero value, `|m| ≥ 2`
  zero value and slope (R2T10); a polar vector component `m = 0` zero value, `|m| = 1` zero slope
  with a free value, `|m| ≥ 2` zero value. The exact `|m| = 1` vector condition also couples
  `u_r` and `u_λ`, which a per-variable BC cannot express. Measured on RL, RLZ, RLR (16 and 32
  cells, both weights): a uniform flow across the axis, lost under a Dirichlet `u, v` (error
  0.64–1.0 `U`), is reproduced to 4e-15 `U` with `:vector`; `r cos λ` under a Neumann scalar BC
  (error 4e-3–2e-2) to 3e-15 with `:scalar`. Combined with `:ring_zeros`, a
  scalar's `|m| ≥ 2` R2T10 plus the ring zeros over-constrain the first cell and cost near-axis
  accuracy (O(Δ²), 28× at `m = 2`). Memory: one extra spline template per extra BC class
  (6.4 MiB of i-basis instead of 1.7 MiB at 300 cells for a vector and a scalar variable).
  Homogeneous BCs only; refused with an inhomogeneous `BCL`. A variable sets one of the two keys.
- All three keys are carried by tiles, `_update_gp` and sub-grids; the multipatch builders give
  them to the first patch (whose left edge is the user's `BCL`), since the interface BC of every
  other patch is inhomogeneous. Left unset, every transform, regular-grid and unstructured
  evaluation and tile path is bitwise the one before them (checked over 112 arrays on all 11
  spline grids against ecc2f1b).

### Fixed

- **Behaviour correction: `regularGridTransform` on RL, RLZ, RLR (and SL, SLZ, SLR) mirrored
  every odd-in-λ component.** The ring transform is FFTW half-complex, whose imaginary slot
  holds minus the sine amplitude; the analytic reconstruction added it, so the regular-grid
  output (values and every derivative slot) was `f(r, −λ)` instead of `f(r, λ)`: an error of
  1.08 for `(r/R) sin λ`, 2.0 on the sphere. `evaluate_unstructured` and the ring inverse were
  already correct. Regular-grid NetCDF output of asymmetric fields changes accordingly; output
  written before is the mirror image (`f_old(λ) = f_new(−λ)`, bitwise). No existing test
  encoded the wrong sign (they used cosine-only fields or `λ = 0`).

## [1.3.1] - 2026-11-28

### Changed

- **Faster inverse spline transforms at the mish, bitwise unchanged.** `SItransform!`,
  `SItransform(spline, u)`, `SIxtransform` / `SIxxtransform` (allocating and in-place),
  the explicit-points forms when the points are the spline's own `mishPoints` (checked by
  identity), and `SIInttransform!` now read basis weights tabulated once per spline
  template instead of calling `basis` four times per point on every call. The weights
  are produced by `basis` and summed in the same order, so results are bitwise identical
  to v1.3.0 for every boundary condition, cell count and quadrature (tested over a
  sweep). Calls at any other points are unchanged. About 20x faster per call (150
  points: 3.3 µs → 0.18 µs), and every grid or tile transform that evaluates splines at
  the mish benefits. Memory: about 17 kB per distinct `SplineParameters` at 50 cells,
  shared like `mishPoints`. `Spline1D` has one new private field.

- **`tileTransform!` on `RiRk` and `RRR` tiles is multithreaded over variables.** One
  contiguous chunk of variables per thread of the default pool, each with its own
  scratch; the output is bitwise identical to v1.3.0 and independent of the thread
  count, and nesting inside a caller's threaded loop over distinct tiles is safe. With
  one thread the call is serial and allocation-free as before; with several it allocates
  only the task objects (~6 kB per call at 8 threads) and keeps one scratch copy per
  thread (about 65 kB for a 150×150 RiRk tile, 0.65 MB for a 60×60×150 RRR tile).
  Together with the faster SI, a 150-column × 150-level × 24-variable RiRk tile goes
  from 80 ms to 15 ms on one thread and 2.8 ms on eight; a 3,600-column RRR tile from
  3.0 s to 0.75 s and 0.13 s.

- **`tileTransform!` on `RLR` tiles is multithreaded over variables and allocation-free.**
  The azimuthal rings `jbasis.data[r, z]` are shared by all variables, so each chunk of
  variables works on private copies of the ring buffers and only reads the rings' FFT
  plans and phase filters. Bitwise identical to v1.3.0 and independent of the thread
  count. Per call it previously allocated 0.2–1 GB; now nothing on one thread (Julia
  ≥ 1.11). Per-thread scratch is about 0.5 MB (rlr_60km, 30 radii), 1.3 MB (TC inner
  patch, 48 radii) or 3 MB (TC outer patch, radii 37–84), at 50 vertical cells.
  24-variable tiles, 1 → 6 threads (v1.3.0 in brackets): 30 radii 0.30 → 0.07 s (1.5 s);
  48 radii 0.96 → 0.14 s (3.8 s); 48 radii offset 36 2.4 → 0.50 s (9.6 s).
  Behaviour change: the rings' buffers are no longer written by this call, so they no
  longer hold the last variable's azimuthal coefficients afterwards (they are scratch
  for every transform, which writes them before reading). `RLZ`, `SLZ`, `SLR`, `RL`,
  `SL` and `RZ` tile transforms are not threaded by this release (they get the
  faster SI).

- **`SAtransform!` no longer looks up the BC Dicts on every call.** Whether a spline
  carries inhomogeneous boundary data in `ahat` (R3X, R1T1X) is recorded when it is
  built (a private `Spline1D` field); the BC set is fixed for a spline's life, and
  `ahat` values set through `set_ahat_r3x!` / `set_ahat_neumann!` are still read live.
  Bitwise unchanged; saves ~50–80 ns of a 0.4–1.7 µs solve.

### Fixed

- **Degenerate cubic-spline boundary-condition sets are rejected at construction.**
  With too few cells for the BCs, fewer free coefficients remain than the BCs are
  expressed in; such a spline used to construct and then write out of bounds in the
  `@inbounds` Γ apply on the first SA/SIInt call (memory corruption), or fail later
  with an unrelated error. `Spline1D` now throws an `ArgumentError` naming the BCs, the
  cell count and the minimum, `max(1, rows + rankL + rankR - 3)` cells, where the ranks
  are R0 0, R1T* 1, R2T* 2, R3/R3X 3, PERIODIC 1 (left) / 2 (right), and `rows` is the
  larger of the two sides' Γ rows (R1T* 2, R2T* 1, PERIODIC 1 left / 2 right,
  R0/R3/R3X 0). Every set with enough cells constructs exactly as before.

## [1.3.0] - 2026-11-04

### Added

- **i-tiling for the 3-D Cartesian box (`_3DCartesianRRR`).** `calcPatchMap`, `calcHaloMap`,
  the 2- and 3-argument `splineTransform!` on a shared array, and `tileTransform!` now have
  `RRR` methods, so a box can be time-stepped across workers (and on one worker, which goes
  through the same path). Previously the two transforms were `MethodError`s and the maps fell
  to the generic RiRk-era methods, which mark only the first i-block of the spectral array.
  The box is decomposed in i only; its spectral array holds `b_jDim * b_kDim` consecutive
  i-blocks of `b_iDim` rows (block `q = (z - 1) * b_jDim + l`), and the new maps mark the
  inner rows and the 3-row halos of every block. `tileTransform!` is the box's
  `gridTransform!` started from the A coefficients. Tested on 1, 2 and 3 tiles over all seven
  slots against `gridTransform!` to 1e-12 (`test/tiling.jl`). Additive: no other geometry's
  methods changed, and the `RRR` constructor is untouched (it still drops `gp.positivity`;
  a caller needing a bound on a box variable must refuse the configuration).

## [1.2.0] - 2026-09-09

### Added

- **A one-time warning for calls whose meaning changed with the `samples` default.**
  Omitting `samples` warns only where the flip is silent: no `num_cells`, and every
  coordinate length divisible by `mubar`. Those calls succeeded under the old
  midpoint convention and now return a different grid. Where a length was not
  divisible the old code raised an `ArgumentError`, so the change there is
  error-to-success and no warning is issued.

- **`samples` and `num_cells` keywords on `grid_from_regular_data`.** `samples` selects
  the coordinate convention (`:nodal` or `:midpoint`); `num_cells` (and `num_cells_i` /
  `num_cells_j` / `num_cells_k` for 2-D and 3-D) sets the grid resolution independently
  of the input resolution. Because values are projected rather than assigned, the input
  length no longer has to be divisible by `mubar` under `:nodal`.

- **Ice thermodynamic primitives, for the ISHMAEL microphysics port.** `L_f0`
  (3.34e5 J/kg; Rogers & Yau 1989, Pruppacher & Klett 1997) and `L_s0`, defined as
  `L_v0 + L_f0` so that Kirchhoff's identity `L_s = L_v + L_f` is exact by construction
  rather than approximate. `L_s(T)` and `L_f(T)` are linear with the matching Kirchhoff
  slopes `Cpv - Ci` and `Cl - Ci`; those sum to `L_v`'s `Cpv - Cl`, so the identity holds
  at every temperature and not just at `T_0`. Also adds `sat_pressure_ice_buck_dT`, the
  analytic temperature derivative of the Buck (1981) ice saturation vapor pressure
  (verified against a central finite difference to `rtol=1e-6`), and `rho_i_sat`,
  mirroring the existing `rho_v_sat`. All are exported from `Springsteel.Thermodynamics`.

### Changed

- **`grid_from_regular_data` now reads coordinates as cell boundaries (`:nodal`) by
  default, not cell midpoints.** This is a behaviour change to exported API: callers
  whose coordinates really are midpoints must pass `samples = :midpoint`, which
  preserves the old behaviour exactly, or they will get a domain shifted by half a
  spacing and a different cell count. `:nodal` is the layout of most gridded datasets
  and of everything `write_netcdf` writes, which is why it becomes the default.

### Fixed

- **`write_netcdf` output now round-trips through `grid_from_netcdf` for every cell
  count** ([#24](https://github.com/csu-tropical/Springsteel.jl/issues/24)). The issue
  reported that two out of every three cell counts failed with an `ArgumentError`.
  Reproducing it showed the remaining third was worse: it did not throw, but silently
  returned the wrong grid — `num_cells = 11` on `[0, 10]` came back as `num_cells = 4`
  on `[-0.4545, 10.4545]`. The two defects had one root cause: `write_netcdf` emits
  endpoint-inclusive nodes while the factory assumed cell midpoints.

  The deeper finding is that the problem was not well posed. Loading regular data onto
  the quadrature mish *always* requires interpolation — with `mubar = 1` the mish sits
  on cell midpoints, and with `mubar ≥ 2` the `:gauss` mish is not uniformly spaced, so
  no combination of input length and `mubar` ever makes it an assignment. The
  divisibility rule was never buying correctness. Values are now projected onto the
  mish by fitting a cubic B-spline whose own quadrature points are the input
  coordinates, which converges at cubic order and is substantially more accurate than
  linear interpolation.

  Under `:nodal` the input points become the cell boundaries, so a `write_netcdf` file
  reads back with its geometry, cell count and domain recovered **exactly**, for any
  cell count and any `mubar`. Field values are interpolated rather than bit-exact —
  `save_grid`/`load_grid` remain the exact path. `write_netcdf` itself is unchanged, so
  existing files and downstream readers are unaffected.

  Some related work is deferred and tracked separately.

- **`grid_from_netcdf` now handles a CF time axis**
  ([#22](https://github.com/csu-tropical/Springsteel.jl/issues/22)). Reproducing the issue
  turned up four distinct defects, one of them silent:
  - A CF time axis decoded to `DateTime` and raised
    `MethodError: no method matching Float64(::DateTime)` — including on files written by
    `write_netcdf(grid; time=t)`.
  - The documented workaround did not work. The data-variable inference excluded only the
    dimensions the *caller* named, so `time` was adopted as a data variable and hit the
    same conversion; the exclusion is now built from the file's own coordinate variables,
    matching what `read_netcdf` already did. Passing `dim_names` alone is now sufficient.
  - **Silent, and not in the issue:** a time axis carrying no CF `units` decoded to
    `Float64` and was adopted as a *spatial* dimension, fitting a cubic spline **through
    time** with no error or warning. Such an axis is now excluded, with a warning.
  - Multi-timestep files could not be loaded at all. A new `time_index` keyword selects
    the step; omitting it on a file with more than one step raises an `ArgumentError`
    naming the variable and the valid range, so a slice is never chosen silently.

  Detection uses the CF signals (`units` of the form `"<unit> since <origin>"`,
  `standard_name = "time"`, `axis = "T"`) as well as the decoded element type. `units` is
  deliberately first-class: Springsteel's own files carry no `standard_name` or `axis`, so
  a detector keyed on those alone would miss them.

- **A `_FillValue` no longer breaks `grid_from_netcdf`.** `write_netcdf` writes
  `fillvalue = NaN` on every data variable, so NCDatasets decodes its own output back as
  `Union{Missing,Float64}` and the unconditional `Float64.(...)` threw. Fill values now
  decode to `NaN`.

- **Data variables are no longer silently transposed.** The variable's own dimension order
  is now consulted, so a field stored `(y, x)` and requested as `dim_names = ["x", "y"]` is
  reordered rather than transposed. The documentation already promised this. Reordering is
  a no-op when the orders already agree, so files that loaded correctly are unaffected.

- **`grid_mapping` scalars are no longer imported as fields.** A 0-dimensional `crs`
  variable (written by `write_netcdf`'s `grid_mapping` option) and non-numeric metadata
  variables are skipped by the data-variable inference.

- **Documented `grid_from_netcdf` call in the tutorial was not runnable.**
  `docs/src/tutorial.md` passed `dim_names` as a `Tuple`, which raises a `TypeError` — the
  signature takes a `Vector{String}`. The parallel example in `docs/src/interpolation.md`
  was corrected in 1.1.0; this copy was missed.

- **`[compat] julia` corrected from `"1.9"` to `"1.10"` — it was never satisfiable.**
  `Krylov = "0.10.6"` requires `julia >= 1.10`, so `Pkg.add("Springsteel")` on Julia 1.9
  failed with `Unsatisfiable requirements detected for package Krylov`. The declared
  floor has been wrong for the whole v1.x line (v1.0.0 carries the same
  `Krylov = "0.10.6 - 0.10"` bound), so this drops no support that ever worked — it makes
  the manifest honest about what already resolved. Found by General's AutoMerge, which
  resolves on the lowest compatible version; nothing in this repo was testing the floor.
- **FFTW plans are now built with `FFTW.ESTIMATE` rather than `FFTW.PATIENT`, so the plan
  choice is reproducible run to run.** `PATIENT` and `MEASURE` select an algorithm by
  timing candidate plans, so two identical runs on a differently loaded machine could get
  different plans, and therefore a different floating-point summation order in every
  Fourier and Chebyshev transform of the run. `ESTIMATE` chooses by a fixed heuristic.
  Measured on Scythe's `bf02_dry` quick RZ benchmark (Chebyshev vertical), two `ESTIMATE`
  runs are bitwise identical to each other and to the two `PATIENT` runs made just before
  — at these sizes the heuristic picks the same plan, so this is a guarantee rather than
  an answer change. Planning is also cheaper, and the spline-only RiRk grid has no FFTW
  leg and is unaffected either way.

### Maintenance

- **CI now exercises the compat floor.** A `minimum-julia` job resolves, loads, and runs
  the full suite on the lowest supported Julia. The rest of the matrix runs on `'1'`
  (latest stable), so the declared lower bound was previously a claim nothing checked —
  which is exactly how the unsatisfiable `julia = "1.9"` above survived two releases.
  Because `Manifest.toml` is gitignored, `Pkg.instantiate()` resolves from scratch in that
  job, so the resolve itself is the test. It is one job rather than a second pass over all
  23 groups, and is deliberately not gated on `parity-check` so a group-name typo cannot
  hide a dependency-resolution regression.
- **Three test-suite portability problems, found by that new job on its first run.** The
  package itself is fine on Julia 1.10; the suite was not:
  - `test/operator_algebra.jl` did `const OperatorTerm = Springsteel.OperatorTerm`, but
    `OperatorTerm` is exported, so `using Springsteel` already bound it. Rebinding an
    imported name is an error on 1.10 (`cannot assign a value to imported variable`). The
    redundant `const` is removed; `_lower`, which really is unexported, stays.
  - `test/grids.jl` used `Base.infer_return_type`, which is Julia 1.11+. It now falls back
    to `Base.return_types` on older versions.
  - `test/basis.jl` asserted `(@allocations Chebyshev.Ixtransform(col, buf)) == 0`. Julia
    1.11+ elides that last allocation but 1.10 does not, so the strict zero is now pinned
    only where it holds, with a `<= 1` bound on 1.10 that still catches a regression into
    per-element allocation. Note this qualifies the v1.1.0 claim that the generic in-place
    `Ix`/`Ixx` forms "allocate nothing once warm" — true on 1.11+, one allocation on 1.10.

## [1.1.0] - 2026-08-01

`v1.0.0 → v1.1.0` is a MINOR bump: every change is a backward-compatible addition
(new geometries, two new submodules, new boundary-condition and constrained-fit
families, new transform/tiling/nesting methods, performance) or a fix. No public API
was removed or changed in a breaking way.

Two fixes **change results** for code that was already exercising the affected paths,
and are called out inline below: unstructured evaluation of azimuthally asymmetric
`RL`/`RLZ`/`RLR` fields (a sine-sign error), and `num_columns(::RRR_Grid)` (which
returned a spectral block count rather than physical columns).

### Added

#### Geometries, sizing, and grid transforms

- **First-class grid transforms for six previously solver-only geometries** —
  `Z`, `ZZ`, `ZZZ` (pure-Chebyshev Cartesian) and `L`, `LL`, `LLZ` (Fourier, and
  Fourier × Fourier × Chebyshev). Each gains the full transform surface
  (`getGridpoints`, `spectralTransform`/`spectralTransform!`,
  `gridTransform`/`gridTransform!`, `getRegularGridpoints`, and both
  `regularGridTransform` overloads). These grids now round-trip and emit
  regular-grid output like the spline families; previously they raised
  `MethodError` for every transform entry point and only worked through the solver
  assembly path.
- **RiRk geometry** — a 2-D Cartesian grid with a cubic-B-spline vertical
  (`Spline-i × Spline-k`; exports `RiRk_Grid`, and `RiRj_Grid` as an alias of
  `RR`). Full support: forward/inverse transforms, tiling, regular-grid output
  (`getRegularGridpoints`/`regularGridTransform`), NetCDF/CSV IO, and inhomogeneous
  R3X boundary conditions (`set_boundary_values!`). Transforms are zero-allocation.
- **Explicit cell counts for every cubic B-spline direction.**
  `SpringsteelGridParameters` gains `num_cells_i` (an alias for `num_cells`),
  `num_cells_j`, and `num_cells_k`. A spline axis is defined by its cell count
  (`Dim = cells * mubar`, `bDim = cells + 3`), so this lets the j- and k-directions of
  `RR`, `RRR`, `RiRk`, `RLR`, and `SLR` be specified exactly, the way `num_cells` already
  specified the i-direction. The resolved counts are stored on the returned parameters.
- **`iDim`-only "reverse mode" now works** for spline-i geometries: supplying `iDim`
  without a cell count back-derives `num_cells = iDim ÷ mubar` and rebuilds `b_iDim`,
  `spectralIndexR`, and `patchOffsetR`. Previously this produced a malformed grid that
  failed with a `PosDefException` inside a factorization.
- Documented the previously implicit sizing rules: the spline `Dim`/`bDim` formulas, and
  the j/k auto-default (uniform nodal spacing with the i-direction, rounded up).
- **Geometry-aware regular-output sizing** — regular-grid output dimensions are now
  derived per geometry and preserve explicitly-provided values.

#### Boundary conditions and constrained fits

- **`CubicBSpline.R1T1X` — rank-1 inhomogeneous Neumann carried in the affine `ahat`
  offset.** A rigid wall in a compressible atmosphere needs a state-dependent pressure
  condition (`w` Dirichlet at the wall ⟹ `dp′/dz = −g·ρ_t′` there exactly) that no
  homogeneous BC supplies, but the semi-implicit acoustic solve eliminates `w` and so
  needs the `R1T1` subspace to stay operator-consistent. `R1T1X` uses the **same**
  `gammaBC` as `R1T1` — hence the same admissible subspace and solver stability — with
  the boundary derivative carried in `ahat`. `du = 0` reproduces the homogeneous fit
  bitwise, so nothing that does not opt in can change. Adds `set_ahat_neumann!`,
  `set_wall_derivatives!`, and `_has_ahat` (formerly `_has_r3x`, now covering both
  inhomogeneous families). `SplineBasisArray` gains `wall_du`, indexed
  `[column, variable, side, dr+1]`: a k-basis shares one spline across every column, so
  the per-column wall data cannot live on the spline and is installed inside the
  transform's column loop (both the `RiRk` `gridTransform` and `tileTransform`). The `dr`
  axis is load-bearing — a 2-D transform differentiates in `i` *before* fitting in `k`,
  so the `dr = 1/2` passes need `d(wall)/di` and `d²(wall)/di²`. New `test/r1t1x.jl`,
  run under the existing `r3x` group.

- **Positivity-constrained cubic-B-spline fits for positive-definite fields.**
  `SAtransform_bounded!` imposes a per-coefficient lower bound on the SA solve, selected
  per variable and per leg through the new `SpringsteelGridParameters.positivity` field
  (e.g. `positivity = Dict("q" => Dict(:k => 0.0))`). Because the B-spline basis is
  non-negative, a componentwise bound on the coefficients bounds the *reconstruction*
  everywhere by the convex-hull property — not merely at the mish points. The clip is
  conservative: the mass a column must shed is redistributed within that column, and
  anything that cannot be placed is accumulated into `bound_shortfall` rather than
  silently created.

  Two rules govern which legs to bound. **Sufficiency** — bounding the *last* leg puts
  the field above the bound everywhere the model evaluates it, since every earlier
  direction has already been collapsed to a physical coordinate. **Feasibility** —
  bounding the *earlier* legs is what keeps the last one solvable: `Σₘ bₘ = ∫u` by
  partition of unity and `Σₘ aₘwₘ = ∫u` because the `l_q` penalty has zero third
  derivative, so a componentwise non-negative `b` entering a leg guarantees that leg's
  column mass is non-negative and hence always conservatively fixable.

  Supporting API: `basis_integrals`, `bound_shortfall`, `set_lower_bound!`,
  `clear_lower_bound!`, `set_lower_bound_from_profile!`, and a `lower` keyword on
  `Spline1D`. Constraints are rejected rather than mis-applied where the box cannot
  express positivity: `R1T0`/`R3` boundary conditions (a slaved coefficient is not in the
  box), R3X borders (the trio is pinned to the parent's donated `ahat`), Fourier and
  Chebyshev directions (no convex-hull property), and a *nonzero* `:i` bound on an
  intermediate leg (which fits inner products, not the field, so only a zero bound
  carries through unchanged).

#### Tiling, multipatch, and nesting

- **RZ tiling transforms** — tiled transform support for the `RZ`
  (Spline × Chebyshev) geometry.
- **Tiled `splineTransform!` for the `RLR` and `SLR` geometries.** The 3-argument
  `(sharedSpectral, patch, tile)` form existed for `RZ`/`RiRk`, `RL`, `SL`, `RLZ`, and
  `SLZ` but not `RLR`/`SLR`, so any distributed run on those geometries failed with a
  `MethodError` at the first spectral sync. Both use the `RLZ` per-`z_b` block layout
  (k = 0 block, then real/imag pairs per azimuthal wavenumber) over the spline vertical's
  `b_kDim` blocks.
- **`createMultiGrid` now supports i-direction multipatch for `RR`, `RRR`, and `RiRk`.**
  It previously advertised `RR`/`RRR` but never plumbed their spline j/k axes, so an `RR`
  patch silently inherited the `@kwdef` `jMax = 2π` with periodic Fourier BCs on a cubic
  B-spline j-axis. The shared spline axes are now threaded through `_create_chain` and
  `_create_embedded` (only `i` is decomposed, so j/k are read once and copied into every
  patch) and are *required* by `_validate_multigrid_config`, since a spline axis has no
  sensible default domain; `BCU`/`BCD`/`BCB`/`BCT` default to natural. 2-D/3-D patch
  decomposition remains deferred.
- **Temporal-nesting support for two-way nested models** (DeMaria et al. 1992;
  Ooyama 2001):
  - **`lerp_payload!(dest, p0, p1, θ)`** linearly interpolates two
    [`InterfacePayload`]s in time, bitwise-exact at the endpoints. A subcycling
    child patch applies the interpolated parent trio at each of its substeps
    between the parent's bracketing steps.
  - **`evaluate_grid_ipoints(grid, xq)`** (and the in-place `!` form) evaluates a
    grid's spectral representation at arbitrary i-direction points with the same
    variable/derivative-slice layout as `grid.physical` (1-D spline `R` and
    `RiRk` grids). This is the fine→coarse feedback primitive: the coarse patch's
    collar quadrature points are evaluated on the fine grid and injected into the
    coarse Galerkin loads, per DeMaria et al. (1992) eq. 2.22 — feedback through
    the tendencies, not through a boundary condition.
  - **Collar interfaces** — a parent patch extended one cell past the nominal
    junction into the child's domain, so the trio the child's R3X boundary reads
    consists of interior, freely-fitted parent amplitudes — are covered by the
    existing `PatchInterface(...; is_stacked=true)` path; the new
    `test/nesting_support.jl` suite documents the construction and adds an
    anti-freeze regression against BC-based (dual-R3X) feedback, which is
    degenerate (a rank-3 spline's border trio is identically its `ahat`).
  - **`evaluate_grid_points(grid::RL_Grid, pts; kmax)`** — values plus
    ∂r/∂²r/∂λ/∂²λ at arbitrary `(r, λ)` points for radially-nested RL models,
    with an optional per-point wavenumber truncation (the azimuthal analogue of
    ring transmissibility: injected values must not exceed the target ring's
    supported wavenumbers). Registry-aware via `_get_ahat_cache_rl`.
  - **Nest-annulus grids**: an RL patch may set `patchOffsetL` explicitly (with
    `spectralIndexL` left patch-relative) so its ring point counts and
    wavenumber support follow the global ring numbering, and
    `_create_tile_from_patch` now composes the patch's own `patchOffsetL` into
    its tiles (identity for ordinary patches).
- **`evaluate_grid_points(grid::RLR_Grid, pts, zq; kmax)`** — the fine→coarse collar
  primitive for radially-nested `RLR` models. Evaluates whole vertical columns at
  arbitrary `(r, λ)` locations and arbitrary `z`, returning the 7-slice physical layout
  z-fastest per column, with optional per-column azimuthal transmissibility truncation.
  Radial spline evaluations are deduped per distinct radius, and each column pays one
  z-solve per horizontal-derivative family. `RLR` and `SLR` are also added to
  `_CYLINDRICAL_GEOMETRIES` for the `createMultiGrid` offset path.

#### Thermodynamics and reference states

- **`Thermodynamics` submodule** — basis-agnostic atmospheric thermodynamics
  (physical equation of state + diagnostics), shared by Springsteel-grid clients;
  imported explicitly, e.g. `using Springsteel.Thermodynamics`.
- **Hydrostatic reference-state module** — physical-density reference (base) state
  types and builders: `AbstractReferenceState`, `DryReferenceState`,
  `MoistReferenceState`, `CondensateReferenceState`, with hydrostatic builders and
  a physical-format exact reference builder (including condensate).
- **`PressureReferenceState`** — a pressure-based hydrostatic reference for total-energy
  equation sets, storing `p` [Pa], partial and total densities, and derived temperature
  (EOS), total energy density `E_t = ρ_d·e_i + ρ_t·g·z` (BF02 internal energy), and
  supersaturation density `Q_ss = ρ_v − ρ_v,sat(T, p)`. Balance is the direct
  `dp/dz = −ρ_t·g`, so no entropy/log-density refinement is needed. Builders
  `exact_pressure_reference_state` (reads `z p ρ_d ρ_v ρ_c`; saturated input columns give
  `Q_ssbar ≡ 0`) and `calculate_pressure_reference_state` (sounding path, spectral
  fixed-point integration of `dp/dz = −g·ρ_t`); accessors `ref_pressure`, `ref_rho_t`,
  `ref_total_energy`, `ref_qss`; new thermodynamics helpers `rho_v_sat(Tk, phPa)` and
  `internal_energy_bf02(Tk, q_v, q_l)`.
- **`sigmabar` — the entropy-density (`ρ_d·s`) profile** — added to the dry, moist, and
  condensate reference states with a `ref_sigma` accessor, supporting entropy-density
  equation sets.
- **`Thermodynamics.potential_temperature(p_Pa, rho_d)`** — a new two-argument method giving the
  dry potential temperature from the `(p, ρ_d)` pair, `θ_d ≡ (p₀^κ/R_d)·p^(1−κ)/ρ_d`. It is the
  same quantity as the existing `potential_temperature(s, rho_d, q_v)`, but needs no entropy
  inversion, so total-energy equation sets that carry pressure prognostically can diagnose θ
  without a spectral transform. Purely additive: a new signature on an existing generic, with no
  change to the three-argument method. Note `p_Pa` is in **pascals** (matching
  `PressureReferenceState.pbar`), not the hPa used by the saturation functions.

#### Transform surface

- **Generic in-place `Ixtransform`/`Ixxtransform`.** The basis-native in-place derivative
  evaluations existed on both bases, but the cross-basis generic surface offered only the
  allocating 1-argument forms, so per-column hot paths allocated a fresh derivative vector
  on every call. Adds the Chebyshev generic in-place `Ixxtransform` wrapper and the
  two-argument top-level delegations for both bases; tests assert the in-place forms match
  the allocating ones bit-for-bit and allocate nothing once warm.

#### Tests

- **Chebyshev solver parity test** — the unified solver is checked against the
  legacy `Chebyshev.bvp` reference; documentation grid-type tables and the v1.1
  roadmap were refreshed (RiRk documented; "available but untested" grid claims
  corrected).
- **New test groups:** `thermodynamics`, `reference_state`, `cell_counts`,
  `nesting_support`, and `positivity` (all added to the suite and the CI matrix).

### Changed

- **Six of the `Dict` fields on `SpringsteelGridParameters` are now concretely typed.**
  `vars` becomes `Dict{String,Int64}`, `l_q` becomes `Dict{String,Float64}`,
  `max_wavenumber` becomes `Dict{String,Int64}`, `fourier_filter` and `chebyshev_filter`
  become `Dict{String,AbstractFilter}`, and `spline_filter` becomes
  `Dict{String,Dict{Symbol,AbstractFilter}}`. They were previously declared as a bare
  `Dict`, i.e. `Dict{Any,Any}` at the type level.

  The one that matters is `vars`. Because it was abstract, `vars["p"]` returned `Any`, so
  every slot index a downstream model pulled out of it was boxed and every array access
  built from that index was type-unstable. The declaration is the only thing that was ever
  abstract — at runtime the dict was already `Dict{String,Int64}` on every path — so
  narrowing it de-boxes those lookups without changing a single value.

  **This is not a breaking change.** Every construction site already infers the narrowed
  type, and anything wider (`Dict{String,Any}`, an empty `Dict()`, an `Int` where a
  `Float64` is wanted) is coerced by `convert` at construction exactly as before. Archives
  written before this change load unchanged: JLD2 narrows each field as it rebuilds the
  struct. A `test/fixtures/widened_dicts_grid.jld2` fixture — written while the fields were
  still untyped, and deliberately holding `Dict{String,Any}` values — pins that behaviour,
  and `test/fixtures/make_fixtures.jl` now documents how the fixtures are produced.

  The six boundary-condition fields (`BCL`, `BCR`, `BCU`, `BCD`, `BCB`, `BCT`) are
  **deliberately left as a bare `Dict`**. They must accept both the legacy Dict-valued BC
  constants (`CubicBSpline.R0` is a `Dict{String,Int64}`, `R1T0` a `Dict{String,Float64}`)
  and the newer `BoundaryConditions` struct; those have no common supertype but `Any`, so
  no concrete value type can hold them. They are read at grid-construction time only and so
  carry none of the performance payoff.
- `_validate_spline_filter` no longer hand-checks the *shape* of a `spline_filter` — that a
  key is a `String`, that the inner value is a `Dict`, that the leaf is an `AbstractFilter`.
  The field's declared type now enforces all three, so malformed input is rejected at
  construction as a `MethodError`/`InexactError` rather than reaching the validator and
  raising an `ArgumentError`. The *semantic* checks are unchanged and still raise
  `ArgumentError`: unknown variable name, invalid direction, a `SpectralFilter` on a spline
  direction, or a direction that is not a spline in the given geometry.
- A spline `iDim`/`jDim`/`kDim` that is not a multiple of `mubar` now raises an
  `ArgumentError` naming the field, `mubar`, and the nearest valid cell counts. It
  previously raised `InexactError: Int64(16.666666666666668)`, naming nothing. Chebyshev
  and Fourier axes are unaffected.
- Supplying contradictory cell/gridpoint counts for the same axis (e.g. `num_cells_j=7`
  with `jDim=20`) is now an `ArgumentError` rather than being silently resolved.
- The j/k auto-default emits a warning when the domain length is not an integer multiple
  of the i-cell width, since the rounding then leaves `DX_j != DX_i`. Commensurate
  domains — the overwhelmingly common case — stay silent.
- `save_grid` stamps `format_version = "1.1"` into the archive. Archives written before the
  new parameter fields existed are still upgraded on load. Note that this upgrade is driven
  by *type dispatch*, not by the version tag: `save_grid` serialises the whole `params`
  struct, so when a field is missing from an archive JLD2 hands back a reconstructed type,
  and `_upgrade_params` rebuilds it through the keyword constructor, letting the new fields
  take their defaults. `load_grid` does not read `format_version` at all — it is written for
  forensics and for future use, and nothing currently branches on it.

### Performance

- **Batched Cartesian unstructured evaluation** — `evaluate_unstructured` on the
  `RR`, `RZ`, `RiRk`, and `RRR` spline grids now hoists the per-stripe
  `SAtransform!` out of the per-output-point loop and batch-evaluates into a
  per-call buffer. Allocation count is now constant in the number of query points
  (was ~2 per point), removing a multi-threaded GC-pressure hazard. Roughly
  **17–21× faster** for `RR`/`RZ` and **~12×** for `RRR` at 1000 query points.
  Results are unchanged.

### Fixed

#### Unstructured evaluation and coefficient caches

- **Unstructured RL/RLZ evaluation flipped every sine (odd-in-λ) component.**
  `_eval_unstructured_rl`/`_eval_unstructured_rlz` (behind `evaluate_unstructured`,
  `interpolate_to_grid`, and grid relocation) synthesized the Fourier series with
  `+ aI·sin(kλ)`, but the FFTW halfcomplex "imag" slots hold the **negative**
  sine sums — so any azimuthally-asymmetric field was evaluated as its mirror
  image. The synthesis now subtracts the sine term, matching the `HC2R` inverse
  used by `FItransform!`; a new mish-point test pins the convention against
  `gridTransform!` (the existing interpolation/relocation tests passed under
  either sign and never caught this). **This changes results** for any consumer
  that evaluated asymmetric RL/RLZ fields at unstructured points.
- **Unstructured `RLR` evaluation flipped every sine (odd-in-λ) component.**
  `_eval_unstructured_rlr` had the same defect, and was invisible to the existing
  axisymmetric test. **This changes results** for any consumer that evaluated
  azimuthally asymmetric `RLR` fields at unstructured points.
- **`_get_ahat_cache_rlz` never reloaded the per-wavenumber coupled-border registry**, so
  unstructured and collar evaluation of a nested patch pinned its R3X borders to zero. It
  now mirrors `gridTransform(_RLRGrid)`'s registry loads.

#### Tiled transforms

- **The tiled RL b→a solves now reload the coupled per-wavenumber border.**
  The 2- and 3-argument `splineTransform!(…, ::RL_Grid)` reused the three
  k0/real/imag spline objects across all wavenumbers without reloading their
  `ahat` from the multi-patch registry, so an R3X-coupled RL patch carried the
  *last-applied* wavenumber's border on every mode (only k=0 was right). Both
  methods — and the `_get_ahat_cache_rl` coefficient cache behind the
  unstructured evaluators — now mirror `gridTransform`'s per-wavenumber registry
  loads.
- **The tiled `RLR` `splineTransform!` ignored the R3X per-wavenumber `ahat` registry.**
  Both `RLR` methods (single-tile 2-argument and patch/tile 3-argument) solved every
  `(z_b, k)` block without reloading the per-wavenumber coupled-border coefficients that
  `apply_interface_payload!` registers, so a nested `RLR` patch's R3X borders were
  silently ignored on every worker-loop solve — the RL tiled-transform bug reincarnated on
  the `RLR` path. Field evidence: a 2-patch nested `RLR` run diverged from its
  bitwise-matched nested-axisymmetric twin by O(1) relative within 300 s, while the
  single-grid control matched to 1e-10 over the same integration. Both methods now reload
  slots `z_slot_base + 0 / 1+p / 2+p` (`p = (k−1)*2`), matching `gridTransform(_RLRGrid)`.
- **The out-of-place `SAtransform(spline, b)` now honors the R3X `ahat`.** This
  allocating form is what every 3-argument (tiled) `splineTransform!` method uses
  for the b→a solve on the patch splines, and it ignored `spline.ahat` — so a
  rank-3-coupled (R3X) patch lost its donated border trio on the distributed tile
  path, with the border silently pinned to zero while the in-place `SAtransform!`
  honored the coupling. The rank-3 inhomogeneous path now matches `SAtransform!`
  exactly; a regression test asserts allocating == in-place for an R3X spline
  with nonzero `ahat`.
- **The tiled 3-D `splineTransform!` used the wrong patch stride on inner tiles.** The
  3-argument method for the z-major 3-D layouts (`RLZ`/`SLZ`, and the newly added `RLR`)
  computed the *patch* z-level base index with the *tile's* wavenumber block count.
  Sub-blocks are aligned by wavenumber, but an inner tile carries fewer wavenumbers than
  the patch (its `kDim` follows its outermost ring), so every z level past the first read
  the wrong shared rows on inner tiles. Single-tile runs (tile = patch) are unchanged —
  the strides coincide. A multi-tile b→a round-trip test for `RLZ`/`RLR`/`SLR` seeds
  wavenumber-1 content and reconstructs the physical field on every tile of a 3-way
  radial decomposition; it was verified to fail against the pre-fix stride math.
- `_create_tile_from_patch` did not propagate a patch's spline j/k cell counts, so a tile
  re-derived them from its own narrower i-domain. This was latent (the auto-default is
  tile-invariant) but would have produced mismatched coefficient-array shapes across
  tiles as soon as a patch set `num_cells_j` explicitly.

#### Multipatch coupling and column semantics

- **`num_columns(::RRR_Grid)` returned a spectral block count, not physical columns.** It
  returned `b_jDim * b_kDim`, while every other grid with a vertical dimension returns the
  number of physical z-fastest columns (`iDim` for `RZ`/`RiRk`, `jDim` for
  `RLZ`/`RLR`/`SLZ`/`SLR`). Model drivers advance the state one vertical column at a time
  and stride by `kDim`, so the `RRR` value must be `iDim * jDim`. No caller used the old
  value.
- RZ tiling: restored physical-column `num_columns` semantics.
- **The `RRR` `:per_mode` inter-patch coupling only coupled `b_jDim` of `b_jDim*b_kDim`
  i-splines.** The fill/apply kernels iterated `size(ibasis.data, 1)` modes and indexed
  `data[l, v]`, which for a 3-D `RRR` `ibasis` (`b_jDim, b_kDim, nvars`) misses the
  `b_kDim` factor and collapses onto the `k = 1` slice via partial linear indexing. The
  kernels now use `n_modes = length(ibasis.data) ÷ nvars` with
  `reshape(ibasis.data, :, nvars)`, so `RR` (2-D) and `RRR` (3-D) share one index —
  column-major order makes the flattened index exact. This was structurally broken
  independent of `createMultiGrid`. The test helper `_snapshot_patch` collapsed the same
  way and so never checked `RRR`'s `k > 1` modes in the round trip; it is fixed, and an
  explicit per-k-plane coupling assertion was added.

#### Integration and reference states

- **The generic `IInttransform` was mis-anchored on spline columns.** The basis-agnostic
  `IInttransform(spline, [uMish,] C0)` wrappers delegated to `SIInttransform`, whose
  Ooyama (2002) antiderivative coefficients carry their own gauge (zero near the domain
  center) with `C0` added uniformly, while the Chebyshev `IInttransform` anchors the result
  to `C0` at `zmin`. Cross-basis callers meaning "`C0` = value at the bottom" — the
  hydrostatic reference-state integrations, and boundary-layer `w`-from-divergence — got a
  silently mis-anchored profile: on a 20 km column,
  `calculate_pressure_reference_state` returned a 2247 hPa surface pressure from a
  1014.8 hPa sounding. The generic wrappers now evaluate the antiderivative at `xmin` and
  shift so the result equals `C0` there, matching Chebyshev. The spline-native
  `SIInttransform`/`SIInttransform!` keep their original gauge and are untouched.
- **The hydrostatic reference-state sweep did not converge, and the pressure
  antiderivative was thrown away.** Both defects are behind `hydrostatic = true` and
  bitwise inert when off.
  - The fixed-point sweep in `calculate_pressure_reference_state` *oscillates* before it
    settles, and a hard-coded `for _ in 1:5` stopped it mid-swing. On a 50-cell / 25 km TC
    grid with the Dunion moist-tropical sounding the lid pressure ran
    1912 → 4010 → 1512 → 3550 → 2273 → … → 2707 Pa, so the returned `p` was 16% below
    convergence and the returned `(p, ρ_d)` pair was mutually inconsistent by 27%. The
    sweep now iterates to 1e-12 or throws.
  - `_pressure_reference` built `p` by `IInttransform` of the fitted `−g·ρ_t` and then
    discarded that spline, re-fitting its *values*. A 0.03% value-fit error on 1e5 Pa is
    ~30 Pa, which across a 500 m cell is ~0.06 Pa/m — 10–17% of `g·ρ_t` where `p` is
    small. `_hydrostatic_pressure_profile` now keeps the antiderivative for the value slot
    and snaps the derivative slots to `−g·ρ_tbar`, so discrete hydrostatic balance is
    exact. Measured on the TC grid, `−(dp/dz + g·ρ_t)/ρ_t` went from −2.0e−01 at 0.06 km /
    +1.67e+00 at 22.6 km to 0.0 at every level. Since `_pressure_reference` is the shared
    entry point for both the calculate and exact builders, the values-only `.ref` round
    trip now carries a balanced reference with no file-format change: `p` is re-integrated
    from `ρ_t`, and the file's pressure is only the anchor and the accuracy check
    (rejected above 1%).
- Reference-state builder: copy the `Itransform!` result and recompute saturation
  pressure (correctness fix in the new reference-state path).

#### IO and grid construction

- **`read_netcdf` threw on files with a CF time coordinate.** A time axis
  written by `write_netcdf(...; time=t)` (units `"seconds since ..."`, a
  `calendar`) is decoded by NCDatasets to `DateTime`, which the reader tried to
  store in a `Dict{String, Vector{Float64}}` — a `convert` error. The
  `"coordinates"`/`"variables"` containers are now `Any`-valued, so the decoded
  time is preserved (`data["coordinates"]["time"]::Vector{DateTime}`) alongside
  the `Float64` spatial coordinates.
- **`grid_from_regular_data` (and `grid_from_netcdf`, which forwards to it) never accepted
  `BoundaryConditions` structs.** Its BC keyword arguments were annotated `::Dict`, so a bare
  `DirichletBC()` — which is not a `Dict` — raised a `MethodError`. The struct-BC API simply
  never reached these entry points, and the calls documented in `docs/src/tutorial.md` and
  `docs/src/interpolation.md` did not run. The BC arguments now take the new `BCSpec` union
  (`Union{Dict, BoundaryConditions}`), and a bare struct BC is broadcast across all variables
  exactly as a bare legacy constant already was. Both spellings work on every axis of the 1D,
  2D, and 3D methods; legacy `Dict` callers are unaffected.
- `grid_from_regular_data` now accepts single-variable `data` as a plain vector, reshaping it
  to `(total_points, 1)`. Only an `AbstractMatrix` method existed, so the vector form shown in
  the documentation raised a `MethodError` regardless of which BC spelling was used.
- Corrected the `grid_from_regular_data` examples in `docs/src/tutorial.md` and
  `docs/src/interpolation.md`, which additionally passed `vars` as a `Dict("u" => 1)` where the
  signature takes a `Vector{String}`. All three documented examples now execute verbatim.

#### Test-suite hygiene

- An operator-algebra testset titled "ZZ grid" actually constructed a `ZZZ` grid — title
  corrected.

### Maintenance

- CI: added the `reference_state`, `thermodynamics`, `cell_counts`, `nesting_support`,
  and `positivity` test groups to the matrix; TagBot now receives the token and SSH key.
- CI gained a `parity-check` job (`.github/scripts/check_test_group_parity.jl`) that the
  test matrix `needs:`, so a group wired into `test/runtests.jl` but missing from the
  `CI.yml` matrix fails fast with a named diff instead of silently going unrun.
- Removed stale top-level dev scripts (`test_ci.sh`, `test_regular_grid.jl`,
  `.actrc`).

### Documentation

- **New page: Thermodynamics & Reference States.** The `Thermodynamics` submodule and the
  reference-state module had no documentation page at all; `Thermodynamics` is now also in
  `makedocs(modules=...)`, so its docstrings appear in the manual.
- The `R3X`/`R1T1X` inhomogeneous boundary families, positivity-constrained fits, and
  two-way nesting (subcycling, collar interfaces, the fine→coarse evaluators) are now
  documented narratively, not just in docstrings.
- `RLR`, `SLR`, `RiRk`, and `RiRj_Grid` were missing from the grid-type reference table.
- **`load_grid`'s docstring was never attached to `load_grid`.** It was separated from the
  function by the `_upgrade_params` definitions, so Julia bound it to `_upgrade_params` —
  an internal function — and the text rendered nowhere. `SVDLinearBackend` and `BCSpec`
  had docstrings but no `@docs` block. The manual now has no missing-docs, unresolved
  cross-reference, or unincluded-docstring warnings.
- The docs `size_threshold` was raised from 300 KB to 512 KB. `springsteel_grid.md`
  renders to ~285 KB, so the old ceiling was 15 KB from failing the build outright.
- Corrected the `grid_from_netcdf` example in `docs/src/interpolation.md`, which passed
  `dim_names` as a tuple where the signature takes a `Vector{String}` — the documented
  call raised a `TypeError`.

### Known limitations

Both are pre-existing (not v1.1 regressions) and both fail loudly. Their status as of
this release is recorded below; see `[Unreleased]` for what has since been fixed.

- **`grid_from_netcdf` does not support a time axis**
  ([#22](https://github.com/csu-tropical/Springsteel.jl/issues/22)). It builds a single
  spatial grid and has no notion of a time dimension. A CF time axis is decoded to
  `DateTime` and raises `MethodError: no method matching Float64(::DateTime)` — including
  on files written by `write_netcdf(grid; time=t)`. Passing `dim_names` alone does not
  work around it: the data-variable inference excludes only the caller's chosen dims, so
  the time variable is picked up as a data variable and hits the same conversion. Both
  `dim_names` and `var_names` must be given. A time axis carrying no CF `units` attribute
  decodes to `Float64` and is **silently adopted as a spatial dimension**, fitting a
  spline through time with no error or warning. Multi-timestep files cannot be loaded at
  all. `read_netcdf` handles CF time correctly and is the workaround for reading such
  files. **Fixed after this release.**
- **`write_netcdf` output does not round-trip through `grid_from_netcdf` for most cell
  counts** ([#24](https://github.com/csu-tropical/Springsteel.jl/issues/24)).
  `write_netcdf` emits `num_cells + 1` regular gridpoints, while `grid_from_regular_data`
  requires the coordinate length be a multiple of `mubar`; with the default `mubar = 3`
  those agree only when `num_cells ≡ 2 (mod 3)`. Setting `i_regular_out` (and the j/k
  equivalents) to a multiple of `mubar` produces readable output. **Fixed after this
  release.**

## [1.0.0] - 2025

Initial stable release: the unified `SpringsteelGrid{G, I, J, K}` type system over
mixed CubicBSpline / Fourier / Chebyshev bases, the solver framework, grid-to-grid
interpolation, spectral filtering, multi-patch grid connections, basis-template
caching, and grid relocation. See the Git tag history for releases prior to 1.1.0.

[Unreleased]: https://github.com/csu-tropical/Springsteel.jl/compare/v1.5.2...HEAD
[1.5.2]: https://github.com/csu-tropical/Springsteel.jl/compare/v1.5.1...v1.5.2
[1.5.1]: https://github.com/csu-tropical/Springsteel.jl/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/csu-tropical/Springsteel.jl/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/csu-tropical/Springsteel.jl/compare/v1.3.1...v1.4.0
[1.3.1]: https://github.com/csu-tropical/Springsteel.jl/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/csu-tropical/Springsteel.jl/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/csu-tropical/Springsteel.jl/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/csu-tropical/Springsteel.jl/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/csu-tropical/Springsteel.jl/releases/tag/v1.0.0
