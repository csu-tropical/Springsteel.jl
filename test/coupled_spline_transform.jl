# splineTransform! on a coupled (R3X) patch: the border of every wavenumber.
#
# The Fourier-azimuth grids solve all wavenumbers (and vertical levels) of a variable on the
# same few radial splines, and keep each one's border trio in the wavenumber registry.
# `splineTransform!`, the B -> A step of the tiled path, loaded that border on RL and RLR but
# not on RLZ, SL, SLZ and SLR: there every wavenumber was solved with whatever `ahat` the
# shared spline last held, and the tiled fields differed from `gridTransform!` by up to the
# size of the field. All six geometries are held to the same statements here: the coefficients
# are those of each slot solved with its own border, and the fields are those of
# `gridTransform!` in every derivative slot, whole patch or tiles.

using Springsteel
using Random
using SharedArrays
using Test

const _CST_SS = Springsteel

_cst_field(x, v) = v * exp(-0.3x[1]) * (1 + 0.5cos(x[2]) + 0.3sin(2x[2])) *
                   (length(x) < 3 ? 1.0 : 1 + x[3] + cos(3x[3]))

# :embedded: the child is pinned on both sides (patchOffsetL > 0). :chain: on its right side.
function _cst_child(geom, topo; cap = 0)
    vars = Dict("u" => 1, "w" => 2)
    bc(b) = Dict(k => b for k in keys(vars))
    sph = geom[1] == 'S'
    cfg = topo === :embedded ?
        Dict{Symbol,Any}(:topology => :embedded, :cells => [10, 10],
            :domains => sph ? [(0.0, 2.0), (0.4, 1.4)] : [(0.0, 10.0), (2.0, 7.0)]) :
        Dict{Symbol,Any}(:topology => :chain, :cells => 9,
            :boundaries => sph ? [0.0, 0.45, 1.35] : [0.0, 1.0, 3.0])
    merge!(cfg, Dict{Symbol,Any}(:geometry => geom, :vars => vars,
        :BCL => bc(NaturalBC()), :BCR => bc(NaturalBC())))
    cap > 0 && (cfg[:max_ring_points] = cap)
    geom[end] == 'R' && merge!(cfg, Dict{Symbol,Any}(:kMin => 0.0, :kMax => 2.0, :num_cells_k => 5))
    geom[end] == 'Z' && merge!(cfg, Dict{Symbol,Any}(:kMin => 0.0, :kMax => 2.0, :kDim => 8,
                                    :BCB => bc(Chebyshev.R0), :BCT => bc(Chebyshev.R0)))
    mg = createMultiGrid(cfg)
    for p in mg.mpg.patches
        pts = getGridpoints(p)
        for v in 1:2, i in 1:size(pts, 1)
            p.physical[i, v, 1] = _cst_field(view(pts, i, :), v)
        end
    end
    spectralTransform!(mg)
    multiGridTransform!(mg)
    return mg.mpg.interfaces[1].secondary
end

# What another variable, level, wavenumber or evaluation left in the shared splines.
function _cst_dirty!(g, rng)
    for sp in g.ibasis.data
        sp.ahat .= randn(rng, length(sp.ahat))
        sp.a .= randn(rng, length(sp.a))
    end
    for sp in g.ibasis.wn
        sp.ahat .= randn(rng, length(sp.ahat))
    end
end

# The B -> A step written out: one solve per registry slot, with that slot's border.
function _cst_coefficients(g, shared)
    n = g.params.b_iDim
    flat = length(g.params.geometry) == 2
    kmax = g.params.iDim + g.params.patchOffsetL
    ns = 1 + 2 * kmax
    out = zeros(size(shared))
    for v in 1:size(shared, 2), s in 0:(size(shared, 1) ÷ n - 1)
        # registry columns: 0, 2k, 2k+1 on RL/SL; 0, 2k-1, 2k per vertical level otherwise
        slot = flat && s > 0 ? s + 1 : s
        i = s % ns
        k = (i + 1) ÷ 2
        sp = i == 0 ? g.ibasis.data[1, v] : _CST_SS._wn_spline(g.ibasis, isodd(i) ? 2 : 3, v, k)
        sp.ahat .= _CST_SS._get_wavenumber_ahat(g, v, slot)
        out[s*n+1:(s+1)*n, v] .= SAtransform(sp, shared[s*n+1:(s+1)*n, v])
    end
    return out
end

# The tile's part of the patch coefficients `A`: its radial range of every block it carries.
function _cst_part(A, g, tile)
    np, nt = g.params.b_iDim, tile.params.b_iDim
    blocks(q) = 1 + 2 * (q.params.iDim + q.params.patchOffsetL)
    levels = size(A, 1) ÷ (np * blocks(g))
    first = tile.params.spectralIndexL
    return reduce(vcat, [A[((z - 1) * blocks(g) + s) * np .+ (first:first+nt-1), :]
                         for z in 1:levels for s in 0:blocks(tile)-1])
end

function _cst_shared(g)
    s = SharedArray{Float64}(size(g.spectral))
    s .= g.spectral
    return s
end

_cst_close(x, ref) = all(1:size(ref, 3)) do d
    maximum(abs, view(x, :, :, d) .- view(ref, :, :, d)) <=
        1e-11 * max(1.0, maximum(abs, view(ref, :, :, d)))
end

@testset "splineTransform! loads each wavenumber's border" begin

    @testset "$geom $topo" for geom in ("RL", "RLZ", "RLR", "SL", "SLZ", "SLR"),
                               topo in (:embedded, :chain)
        g = _cst_child(geom, topo)
        rng = MersenneTwister(5)
        @test _CST_SS._has_wavenumber_ahat(g)
        gridTransform!(g)
        ref = copy(g.physical)
        shared = _cst_shared(g)
        A = _cst_coefficients(g, shared)
        # the border matters here: a zero one gives another field
        bare = createGrid(g.params); bare.spectral .= g.spectral; gridTransform!(bare)
        @test maximum(abs, bare.physical[:, :, 1] .- ref[:, :, 1]) > 0.1

        # whole patch, two arguments
        _cst_dirty!(g, rng)
        splineTransform!(shared, g)
        @test g.spectral == A
        phys = zeros(size(ref))
        tileTransform!(shared, g, phys, copy(g.spectral))
        @test _cst_close(phys, ref)

        # whole patch, three arguments
        t = createGrid(g.params)
        _cst_dirty!(g, rng)
        splineTransform!(shared, g, t)
        @test t.spectral == A
        phys = zeros(size(ref))
        tileTransform!(shared, t, phys, t.spectral)
        @test _cst_close(phys, ref)

        # tiles: the inner ones carry fewer wavenumbers than the patch
        for nt in (2, 3)
            parts = map(calcTileSizes(g, nt)) do tile
                _cst_dirty!(g, rng)
                splineTransform!(shared, g, tile)
                @test tile.spectral == _cst_part(A, g, tile)
                p = zeros(size(tile.physical))
                tileTransform!(shared, tile, p, tile.spectral)
                p
            end
            # (an inner tile of a spherical patch has rings of its own, with fewer points)
            geom[1] == 'S' || @test _cst_close(reduce(vcat, parts), ref)
        end
        _CST_SS._clear_wavenumber_ahat!(g)
    end

    @testset "capped rings, $geom" for geom in ("RLZ", "RLR")
        g = _cst_child(geom, :embedded; cap = 24)
        gridTransform!(g)
        ref = copy(g.physical)
        shared = _cst_shared(g)
        _cst_dirty!(g, MersenneTwister(6))
        splineTransform!(shared, g)
        phys = zeros(size(ref))
        tileTransform!(shared, g, phys, copy(g.spectral))
        @test _cst_close(phys, ref)
        _CST_SS._clear_wavenumber_ahat!(g)
    end

    # Loading the border copies three numbers per slot into the spline: no allocation. The same
    # grid without a registry entry is the reference.
    @testset "no allocation for the border, $geom" for geom in ("RL", "RLZ", "RLR", "SL", "SLZ", "SLR")
        g = _cst_child(geom, :embedded)
        t = createGrid(g.params)
        shared = _cst_shared(g)
        # the least of several calls: another task's allocations are counted too
        two(s, g) = minimum(@allocated(splineTransform!(s, g)) for _ in 1:5)
        three(s, g, t) = minimum(@allocated(splineTransform!(s, g, t)) for _ in 1:5)
        a2, a3 = two(shared, g), three(shared, g, t)
        _CST_SS._clear_wavenumber_ahat!(g)
        @test two(shared, g) == a2
        @test three(shared, g, t) == a3
    end
end
