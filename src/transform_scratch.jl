# ────────────────────────────────────────────────────────────────────────────
# Per-grid scratch buffer registry for transform inner loops
# ────────────────────────────────────────────────────────────────────────────
#
# `gridTransform!` and `spectralTransform!` need a handful of small loop-
# invariant scratch buffers (splineBuffer, ringBuffer, spline_scratch, tempcb,
# etc.) sized only by grid params. Allocating these at function entry costs
# 5–7 small allocations per call across the 3D geometries.
#
# This module caches them in a per-grid registry keyed by `objectid(grid)`,
# mirroring the existing `_WN_AHAT_REGISTRY` pattern. Each call to
# `gridTransform!` does a Dict lookup, returns a pre-built typed scratch
# struct, and uses its fields directly.
#
# Lifetime: cache entries persist for the lifetime of the grid and are not
# automatically freed when the grid is GC'd. Long-running programs that create
# many transient grids should call `_clear_transform_scratch!(grid)` manually.

const _TRANSFORM_SCRATCH = Dict{UInt, Any}()
const _TRANSFORM_SCRATCH_LOCK = ReentrantLock()

# ── Per-geometry typed scratch structs ─────────────────────────────────────

# 2D Cartesian Spline×Spline (RR)
struct _ScratchRR
    splineBuffer::Matrix{Float64}     # [iDim, b_jDim]
    spline_scratch::Vector{Float64}   # [iDim] — for SI*xtransform writes
    tempsb::Matrix{Float64}           # [b_jDim, iDim] — spectralTransform stage 1
end

# 2D Cartesian Spline×Chebyshev (RZ)
struct _ScratchRZ
    splineBuffer::Matrix{Float64}     # [iDim, b_kDim]
    spline_scratch::Vector{Float64}   # [iDim]
    tempcb::Matrix{Float64}           # [b_kDim, iDim] — spectralTransform stage 1
end

# 3D Cartesian Spline×Spline×Spline (RRR)
struct _ScratchRRR
    splineBuffer_r::Array{Float64,3}      # [iDim, b_jDim, b_kDim]
    splineBuffer_l::Matrix{Float64}       # [jDim, b_kDim]
    splineBuffer_l_1st::Matrix{Float64}   # [jDim, b_kDim]
    splineBuffer_l_2nd::Matrix{Float64}   # [jDim, b_kDim]
    scratch_i::Vector{Float64}            # [iDim]
    scratch_j::Vector{Float64}            # [jDim]
    tempsb_z::Array{Float64,3}            # [b_kDim, iDim, jDim] — spectralTransform stage 1
    tempsb_l::Array{Float64,3}            # [b_jDim, b_kDim, iDim] — spectralTransform stage 2
end

# 2D Cylindrical Spline×Fourier (RL)
struct _ScratchRL
    spline_r::Matrix{Float64}         # [iDim, kDim*2 + 1]
    spline_rr::Matrix{Float64}        # [iDim, kDim*2 + 1]
    spline_scratch::Vector{Float64}   # [iDim]
end

# 3D Cylindrical Spline×Fourier×Chebyshev (RLZ)
struct _ScratchRLZ
    splineBuffer::Matrix{Float64}     # [iDim, 3]
    ringBuffer::Matrix{Float64}       # [max_lpoints, b_kDim]
    spline_scratch::Vector{Float64}   # [iDim]
    tempcb::Matrix{Float64}           # [b_kDim, max_lpoints] — spectralTransform stage 1
end

# 2D Spherical Spline×Fourier (SL) — same shape as RL
struct _ScratchSL
    spline_r::Matrix{Float64}
    spline_rr::Matrix{Float64}
    spline_scratch::Vector{Float64}
end

# 3D Spherical Spline×Fourier×Chebyshev (SLZ) — same shape as RLZ
struct _ScratchSLZ
    splineBuffer::Matrix{Float64}
    ringBuffer::Matrix{Float64}
    spline_scratch::Vector{Float64}
    tempcb::Matrix{Float64}
end

# ── Builders ───────────────────────────────────────────────────────────────

function _build_scratch(grid::_2DCartesianRR)
    p = grid.params
    return _ScratchRR(
        zeros(Float64, p.iDim, p.b_jDim),
        zeros(Float64, p.iDim),
        zeros(Float64, p.b_jDim, p.iDim),
    )
end

function _build_scratch(grid::_2DCartesianRZ)
    p = grid.params
    return _ScratchRZ(
        zeros(Float64, p.iDim, p.b_kDim),
        zeros(Float64, p.iDim),
        zeros(Float64, p.b_kDim, p.iDim),
    )
end

# RiRk reuses the RZ scratch layout (one k-column per var; [iDim,b_kDim] buffers).
function _build_scratch(grid::_2DCartesianRiRk)
    p = grid.params
    return _ScratchRZ(
        zeros(Float64, p.iDim, p.b_kDim),
        zeros(Float64, p.iDim),
        zeros(Float64, p.b_kDim, p.iDim),
    )
end

function _build_scratch(grid::_3DCartesianRRR)
    p = grid.params
    return _ScratchRRR(
        zeros(Float64, p.iDim, p.b_jDim, p.b_kDim),
        zeros(Float64, p.jDim, p.b_kDim),
        zeros(Float64, p.jDim, p.b_kDim),
        zeros(Float64, p.jDim, p.b_kDim),
        zeros(Float64, p.iDim),
        zeros(Float64, p.jDim),
        zeros(Float64, p.b_kDim, p.iDim, p.jDim),
        zeros(Float64, p.b_jDim, p.b_kDim, p.iDim),
    )
end

function _build_scratch(grid::_RLGrid)
    p = grid.params
    kDim = p.iDim + p.patchOffsetL
    return _ScratchRL(
        zeros(Float64, p.iDim, kDim * 2 + 1),
        zeros(Float64, p.iDim, kDim * 2 + 1),
        zeros(Float64, p.iDim),
    )
end

function _build_scratch(grid::_RLZGrid)
    p = grid.params
    kDim_wn = p.iDim + p.patchOffsetL
    max_lpoints = 4 + 4 * kDim_wn
    return _ScratchRLZ(
        zeros(Float64, p.iDim, 3),
        zeros(Float64, max_lpoints, p.b_kDim),
        zeros(Float64, p.iDim),
        zeros(Float64, p.b_kDim, max_lpoints),
    )
end

function _build_scratch(grid::_SLGrid)
    p = grid.params
    kDim = p.iDim + p.patchOffsetL
    return _ScratchSL(
        zeros(Float64, p.iDim, kDim * 2 + 1),
        zeros(Float64, p.iDim, kDim * 2 + 1),
        zeros(Float64, p.iDim),
    )
end

function _build_scratch(grid::_SLZGrid)
    p = grid.params
    # SLZ ring sizes vary with sin(θ); use the maximum across radii.
    max_lpoints = 0
    for r in 1:p.iDim
        max_lpoints = max(max_lpoints, grid.jbasis.data[r, 1].params.yDim)
    end
    return _ScratchSLZ(
        zeros(Float64, p.iDim, 3),
        zeros(Float64, max_lpoints, p.b_kDim),
        zeros(Float64, p.iDim),
        zeros(Float64, p.b_kDim, max_lpoints),
    )
end

# ── Typed accessors (one per geometry) ─────────────────────────────────────
#
# Each accessor returns the scratch struct with a concrete return type so that
# downstream field access in `gridTransform!` is fully type-stable. The cached
# value is stored as `Any`, so the `::T` assertion is what the optimiser uses
# to recover concrete typing past the Dict lookup.

for (gridtype, scratchtype) in (
        (:(_2DCartesianRR),  :_ScratchRR),
        (:(_2DCartesianRZ),  :_ScratchRZ),
        (:(_2DCartesianRiRk), :_ScratchRZ),
        (:(_3DCartesianRRR), :_ScratchRRR),
        (:(_RLGrid),         :_ScratchRL),
        (:(_RLZGrid),        :_ScratchRLZ),
        (:(_SLGrid),         :_ScratchSL),
        (:(_SLZGrid),        :_ScratchSLZ),
    )
    @eval @inline function _scratch(grid::$gridtype)::$scratchtype
        id = objectid(grid)
        # Locked: transforms on different grids may run concurrently (e.g. a threaded
        # loop over tiles), and a Dict must not be read while another task inserts.
        lock(_TRANSFORM_SCRATCH_LOCK)
        s = try
            s0 = get(_TRANSFORM_SCRATCH, id, nothing)
            if s0 === nothing
                s0 = _build_scratch(grid)
                _TRANSFORM_SCRATCH[id] = s0
            end
            s0
        finally
            unlock(_TRANSFORM_SCRATCH_LOCK)
        end
        return s::$scratchtype
    end
end

# Manual cleanup hook — call when a grid is no longer needed.
function _clear_transform_scratch!(grid::SpringsteelGrid)
    lock(_TRANSFORM_SCRATCH_LOCK) do
        delete!(_TRANSFORM_SCRATCH, objectid(grid))
        delete!(_TILE_SCRATCH_POOL, objectid(grid))
    end
    return nothing
end

# ── Per-chunk scratch for the threaded tile transforms ─────────────────────
#
# `tileTransform!` on RiRk and RRR tiles splits the variables into `nchunks` contiguous
# ranges and runs them on `Threads.@threads :dynamic`. Each chunk needs its own copy of
# the loop scratch; the copies are keyed by CHUNK index (never `threadid()`, which a task
# can change mid-loop), so which thread runs a chunk cannot matter. Every variable's
# arithmetic is independent of the split, so the result is bitwise the same for any
# thread count. Only the buffers the tile transform uses are held (not the
# spectralTransform staging arrays of `_ScratchRZ`/`_ScratchRRR`).

struct _TileScratchRiRk
    splineBuffer::Matrix{Float64}         # [iDim, b_kDim]
    spline_scratch::Vector{Float64}       # [iDim]
end

struct _TileScratchRRR
    splineBuffer_r::Array{Float64,3}      # [iDim, b_jDim, b_kDim]
    splineBuffer_l::Matrix{Float64}       # [jDim, b_kDim]
    splineBuffer_l_1st::Matrix{Float64}   # [jDim, b_kDim]
    splineBuffer_l_2nd::Matrix{Float64}   # [jDim, b_kDim]
    scratch_i::Vector{Float64}            # [iDim]
    scratch_j::Vector{Float64}            # [jDim]
end

_tile_scratch_type(::_2DCartesianRiRk) = _TileScratchRiRk
_tile_scratch_type(::_3DCartesianRRR)  = _TileScratchRRR

_build_tile_scratch(g::_2DCartesianRiRk) =
    _TileScratchRiRk(zeros(Float64, g.params.iDim, g.params.b_kDim), zeros(Float64, g.params.iDim))

function _build_tile_scratch(g::_3DCartesianRRR)
    p = g.params
    return _TileScratchRRR(zeros(Float64, p.iDim, p.b_jDim, p.b_kDim),
                           zeros(Float64, p.jDim, p.b_kDim),
                           zeros(Float64, p.jDim, p.b_kDim),
                           zeros(Float64, p.jDim, p.b_kDim),
                           zeros(Float64, p.iDim), zeros(Float64, p.jDim))
end

_tile_scratch_fits(s::_TileScratchRiRk, g::_2DCartesianRiRk) =
    size(s.splineBuffer) == (g.params.iDim, g.params.b_kDim)
_tile_scratch_fits(s::_TileScratchRRR, g::_3DCartesianRRR) =
    size(s.splineBuffer_r) == (g.params.iDim, g.params.b_jDim, g.params.b_kDim) &&
    size(s.splineBuffer_l) == (g.params.jDim, g.params.b_kDim)

const _TILE_SCRATCH_POOL = Dict{UInt, Any}()

# At least `n` per-chunk scratch structs for `grid` (grown on demand; rebuilt if an
# object id was recycled by a grid of different shape).
function _tile_scratch_pool(grid::Union{_2DCartesianRiRk, _3DCartesianRRR}, n::Int)
    T = _tile_scratch_type(grid)
    id = objectid(grid)
    lock(_TRANSFORM_SCRATCH_LOCK)
    pool = try
        p = get(_TILE_SCRATCH_POOL, id, nothing)
        if !(p isa Vector{T}) || isempty(p) || !_tile_scratch_fits(p[1], grid)
            p = T[]
            _TILE_SCRATCH_POOL[id] = p
        end
        p = p::Vector{T}
        while length(p) < n
            push!(p, _build_tile_scratch(grid))
        end
        p
    finally
        unlock(_TRANSFORM_SCRATCH_LOCK)
    end
    return pool::Vector{T}
end

# Number of chunks a tile transform over `nvars` variables uses: one per thread of the
# default pool, never more than there are variables.
_tile_nchunks(nvars::Int) = max(1, min(Threads.nthreads(), nvars))

# Contiguous split of 1:n into `nch` ranges; chunk `c` of it.
@inline _chunk_range(n::Int, nch::Int, c::Int) = (div((c - 1) * n, nch) + 1):div(c * n, nch)
