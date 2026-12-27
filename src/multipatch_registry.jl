# ────────────────────────────────────────────────────────────────────────────
# Per-wavenumber ahat registry for multi-patch coupling
# ────────────────────────────────────────────────────────────────────────────
#
# RL, RLZ, SL, SLZ grids reuse 3 spline objects (k=0, k-real, k-imag) for ALL
# wavenumbers during gridTransform.  The standard spline.ahat is shared across
# wavenumbers, but multi-patch coupling requires per-wavenumber ahat values.
#
# This registry stores per-wavenumber ahat buffers keyed by grid identity.
# update_interface! (in multipatch.jl) populates it; gridTransform (in
# transforms_cylindrical.jl etc.) reads from it; multiGridTransform! clears it.
# save_grid / load_grid (io.jl) store and restore a grid's entry.
#
# Layout: _WN_AHAT_REGISTRY[objectid(grid)] = Dict(v => Matrix(ahat_len, n_slots))
# where n_slots = 1 + 2*kDim, column 1 = k=0, columns 2k..2k+1 = k real/imag.
#
# Threads. Every transform of a Fourier-azimuth grid looks its entry up, while another task may
# be registering a DIFFERENT grid (a nested child being loaded, coupled or relocated). A plain
# `Dict` must not be read during an insertion: the lookup can miss the entry (a zero border,
# silently) or crash. The registry is therefore copy-on-write: a table, once published, is never
# changed. A writer copies it under the lock, changes the copy and publishes that; a reader takes
# the current table with one atomic load, without a lock, a wait or an allocation. Entries come
# and go only when a grid is first coupled, loaded, relocated or cleared, so the copies are rare.
#
# `splineTransform!` and `gridTransform!` look their grid up once, at the start of the call, and
# use that entry to the end (`_slot_borders`): whatever is registered or removed meanwhile, for
# this or another grid, takes effect at the next call.
#
# What this does not cover: the MATRIX of a grid's border is written in place, and so are its
# splines' work arrays. One grid belongs to one task at a time: do not apply a payload to,
# relocate or save a grid while another task transforms that same grid.

"""
    _GridRegistry{V}()

A table `objectid(grid) => V` that any task may read while another adds or removes entries.
Reads (`get`, `getindex`, `haskey`, `length`) take no lock and do not allocate; writes
(`setindex!`, `delete!`, `_modify!`) copy the table under a lock.
"""
mutable struct _GridRegistry{V}
    @atomic table::Dict{UInt, V}     # never mutated once stored here
    const lock::ReentrantLock
end
_GridRegistry{V}() where {V} = _GridRegistry{V}(Dict{UInt, V}(), ReentrantLock())

@inline _table(r::_GridRegistry) = @atomic :acquire r.table

@inline Base.get(r::_GridRegistry, id::UInt, default) = get(_table(r), id, default)
@inline Base.getindex(r::_GridRegistry, id::UInt)     = _table(r)[id]
@inline Base.haskey(r::_GridRegistry, id::UInt)       = haskey(_table(r), id)
Base.length(r::_GridRegistry) = length(_table(r))

# `f!(d)` edits a private copy of the table, which then replaces it: several edits, one copy.
function _modify!(f!, r::_GridRegistry)
    lock(r.lock) do
        d = copy(_table(r))
        f!(d)
        @atomic :release r.table = d
    end
    return r
end
Base.setindex!(r::_GridRegistry, x, id::UInt) = _modify!(d -> (d[id] = x), r)
Base.delete!(r::_GridRegistry, id::UInt) = haskey(r, id) ? _modify!(d -> delete!(d, id), r) : r

const _WN_AHAT_REGISTRY = _GridRegistry{Dict{Int, Matrix{Float64}}}()

"""
    _has_wavenumber_ahat(grid) -> Bool

Check if per-wavenumber ahat data exists for this grid in the registry.
"""
_has_wavenumber_ahat(grid::SpringsteelGrid) = haskey(_WN_AHAT_REGISTRY, objectid(grid))

"""
    _get_wavenumber_ahat(grid, v, slot) -> Vector{Float64}

Retrieve per-wavenumber ahat for variable `v` at spectral slot `slot`.
Slot 0 = k=0; for RL: slot 2k = wavenumber k real, slot 2k+1 = wavenumber k imag.
"""
function _get_wavenumber_ahat(grid::SpringsteelGrid, v::Int, slot::Int)
    return view(_WN_AHAT_REGISTRY[objectid(grid)][v], :, slot + 1)
end

"""
    _set_wavenumber_ahat!(grid, v, slot, ahat_vals, n_slots)

Store per-wavenumber ahat for variable `v` at spectral slot `slot`.
Creates the buffer with `n_slots` columns if it doesn't exist yet.

For RL: `n_slots = 2 + 2*kDim` (max slot = 2*kDim+1).
For RLZ: `n_slots = b_kDim * (1 + 2*kDim)` (Chebyshev levels × wavenumber slots).
"""
function _set_wavenumber_ahat!(grid::SpringsteelGrid, v::Int, slot::Int,
                               ahat_vals::AbstractVector{Float64}, n_slots::Int)
    M = _wavenumber_ahat_matrix(grid, v)
    M === nothing && (M = _add_wavenumber_ahat!(grid, v, length(ahat_vals), n_slots))
    @inbounds for i in eachindex(ahat_vals)
        M[i, slot + 1] = ahat_vals[i]
    end
end

# A zero matrix for variable `v` of `grid`, registered. The inner Dict is part of the published
# table: replaced, not extended.
function _add_wavenumber_ahat!(grid::SpringsteelGrid, v::Int, ahat_len::Int, n_slots::Int)
    id = objectid(grid)
    M = zeros(Float64, ahat_len, n_slots)
    _modify!(_WN_AHAT_REGISTRY) do d
        buf = haskey(d, id) ? copy(d[id]) : Dict{Int, Matrix{Float64}}()
        buf[v] = M
        d[id] = buf
    end
    return M
end

"""
    _wavenumber_ahat_matrix(grid, v) -> Union{Matrix{Float64}, Nothing}

The registry matrix of variable `v` of `grid` (one column per slot), or `nothing` when the
grid has none. The payload kernels look it up once per variable.
"""
@inline function _wavenumber_ahat_matrix(grid::SpringsteelGrid, v::Int)
    buf = get(_WN_AHAT_REGISTRY, objectid(grid), nothing)
    buf === nothing && return nothing
    return get(buf, v, nothing)
end

"""
    _slot_borders(grid) -> Union{Dict{Int, Matrix{Float64}}, Nothing}
    _slot_border(borders, v) -> Union{Matrix{Float64}, Nothing}

The border matrices of all of `grid`'s variables (`nothing` when the grid has none), and the one
of variable `v`. A transform looks the grid up ONCE, before its variable loop, and hands each
variable's matrix to [`_load_slot_ahat!`](@ref): a lookup costs about 0.4 µs (it hashes the grid
struct), which per wavenumber and level was half the time of `splineTransform!`.
"""
@inline _slot_borders(grid::SpringsteelGrid) = get(_WN_AHAT_REGISTRY, objectid(grid), nothing)
@inline _slot_border(borders::Dict{Int, Matrix{Float64}}, v::Int) = borders[v]
@inline _slot_border(::Nothing, ::Int) = nothing

"""
    _load_slot_ahat!(spline, M, slot)

Copy registry column `slot` (0-based) of `M` into `spline.ahat`: the restore that
`gridTransform` performs before every solve on a reused spline. A no-op when `M` is
`nothing` (the grid has no registry entry, so the spline's own `ahat` is the grid's, as in
`gridTransform`).
"""
@inline function _load_slot_ahat!(spline::CubicBSpline.Spline1D, M::Matrix{Float64}, slot::Int)
    n = length(spline.ahat)
    copyto!(spline.ahat, 1, M, slot * n + 1, n)
    return spline
end
@inline _load_slot_ahat!(spline::CubicBSpline.Spline1D, ::Nothing, ::Int) = spline

# The reverse: write `spline.ahat` into registry column `slot` (0-based) of `W`.
@inline function _store_slot_ahat!(W::Matrix{Float64}, slot::Int, spline::CubicBSpline.Spline1D)
    n = length(spline.ahat)
    copyto!(W, slot * n + 1, spline.ahat, 1, n)
    return W
end

"""
    _clear_wavenumber_ahat!(grid)

Remove per-wavenumber ahat data for this grid from the registry.
"""
_clear_wavenumber_ahat!(grid::SpringsteelGrid) = delete!(_WN_AHAT_REGISTRY, objectid(grid))
