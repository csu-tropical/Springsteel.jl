# interpolate_to_grid between two grids of the same geometry, without a coordinate_map.
#
# RL -> RL and SL -> SL threw a BoundsError: they were sent to the tensor-product path of RR,
# which reads one radial spline per azimuthal mode, a uniform j-axis and a spline basis in j. A
# polar grid has three shared radial splines and rings of different length. RRR -> RRR read the
# radial splines with the j and k modes exchanged, which only shows if they carry a border.

using Springsteel
using Test

const _SGI_SS = Springsteel
const _SGI_CB = Springsteel.CubicBSpline

_sgi_field(x, v) = v * exp(-0.3x[1]) * (1 + 0.5cos(x[2]) + 0.3sin(2x[2])) *
                   (length(x) < 3 ? 1.0 : 1 + 0.2x[3]^2)

function _sgi_fill!(g)
    pts = getGridpoints(g)
    for (name, v) in g.params.vars, i in 1:size(pts, 1)
        g.physical[i, v, 1] = _sgi_field(view(pts, i, :), name == "u" ? 1 : 2)
    end
    return g
end

function _sgi_grid(geom, a, b, nc; vars = Dict("u" => 1, "w" => 2), offset = 0)
    r0(m) = Dict("default" => m.R0)
    vert = geom[end] == 'Z' ? _SGI_SS.Chebyshev : _SGI_CB
    kw = length(geom) == 2 ? (;) :
         (kMin = 0.0, kMax = 2.0, kDim = geom[end] == 'Z' ? 10 : 15, BCB = r0(vert), BCT = r0(vert))
    return createGrid(SpringsteelGridParameters(; geometry = geom, iMin = a, iMax = b, num_cells = nc,
        vars = vars, BCL = r0(_SGI_CB), BCR = r0(_SGI_CB), patchOffsetL = offset, kw...))
end

function _sgi_nest(geom)
    vars = Dict("u" => 1, "w" => 2)
    bc(b) = Dict(k => b for k in keys(vars))
    cfg = Dict{Symbol,Any}(:topology => :embedded, :geometry => geom, :cells => [20, 16],
        :domains => geom[1] == 'S' ? [(0.0, 2.0), (0.4, 1.2)] : [(0.0, 10.0), (2.0, 6.0)],
        :vars => vars, :BCL => bc(NaturalBC()), :BCR => bc(NaturalBC()))
    geom[end] == 'R' && merge!(cfg, Dict{Symbol,Any}(:kMin => 0.0, :kMax => 2.0, :num_cells_k => 5))
    geom[end] == 'Z' && merge!(cfg, Dict{Symbol,Any}(:kMin => 0.0, :kMax => 2.0, :kDim => 10,
                                    :BCB => bc(Chebyshev.R0), :BCT => bc(Chebyshev.R0)))
    mg = createMultiGrid(cfg)
    foreach(_sgi_fill!, mg.mpg.patches)
    spectralTransform!(mg)
    multiGridTransform!(mg)
    return mg.mpg.interfaces[1].secondary
end

_sgi_maxdiff(a, b) = maximum(abs.(a .- b))

@testset "interpolate_to_grid within one geometry" begin

    @testset "$geom" for geom in ("RL", "RLZ", "RLR", "SL", "SLZ", "SLR")
        sph = geom[1] == 'S'
        src = _sgi_grid(geom, 0.0, sph ? 2.0 : 6.0, 20)
        spectralTransform!(_sgi_fill!(src))
        gridTransform!(src)
        # another resolution, inside the source; the variables are matched by name
        dst = _sgi_grid(geom, sph ? 0.5 : 2.0, sph ? 1.5 : 5.0, 7; vars = Dict("w" => 1, "u" => 2), offset = 21)
        pts = getGridpoints(dst)
        r = interpolate_to_grid(src, dst)
        @test size(r) == (size(dst.physical, 1), 2)
        exact = copy(_sgi_fill!(dst).physical[:, :, 1])
        @test _sgi_maxdiff(r, exact) < 2e-3
        @test r[:, [2, 1]] == evaluate_unstructured(src, pts)
        @test r == interpolate_to_grid(src, dst; coordinate_map = (x...) -> x)
        fill!(dst.physical, 7.0)
        @test interpolate_to_grid!(src, dst) === dst
        @test dst.physical[:, :, 1] == r
        @test all(isnan, dst.physical[:, :, 2:end])

        # onto itself: the field of gridTransform!, wherever the ring holds every wavenumber
        s = interpolate_to_grid(src, src)
        outer = getGridpoints(src)[:, 1] .> src.params.iMax / 2
        @test _sgi_maxdiff(s[outer, :], src.physical[outer, :, 1]) < 1e-6

        # a target that reaches past the source
        wide = _sgi_grid(geom, sph ? 1.0 : 3.0, sph ? 2.6 : 9.0, 8; offset = 21)
        out = getGridpoints(wide)[:, 1] .> src.params.iMax
        w = interpolate_to_grid(src, wide)
        @test any(out) && !all(out)
        @test all(isnan, w[out, :]) && !any(isnan, w[.!out, :])
        w2 = interpolate_to_grid(src, wide; out_of_bounds = -5.0)
        @test all(==(-5.0), w2[out, :]) && w2[.!out, :] == w[.!out, :]
        @test_throws DomainError interpolate_to_grid(src, wide; out_of_bounds = :error)
        only_u = interpolate_to_grid(src, wide; vars = ["u"])
        @test isequal(only_u[:, 1], w[:, 1]) && all(isnan, only_u[:, 2])
    end

    @testset "coupled source, $geom" for geom in ("RL", "RLZ", "RLR", "SL", "SLZ", "SLR")
        child = _sgi_nest(geom)
        gridTransform!(child)
        @test _SGI_SS._has_wavenumber_ahat(child)
        r = interpolate_to_grid(child, child)
        @test _sgi_maxdiff(r, child.physical[:, :, 1]) < 1e-11 * maximum(abs, r)
        # with the border the field is right up to the edge; without it, it is not
        a, b = child.params.iMin, child.params.iMax
        dst = _sgi_grid(geom, a, a + (b - a) / 4, 6; offset = 21)
        exact = copy(_sgi_fill!(dst).physical[:, :, 1])
        @test _sgi_maxdiff(interpolate_to_grid(child, dst), exact) < 5e-3
        bare = createGrid(child.params); bare.spectral .= child.spectral
        @test _sgi_maxdiff(interpolate_to_grid(bare, dst), exact) > 0.1
        _SGI_SS._clear_wavenumber_ahat!(child)
    end

    # The Cartesian tensor grids keep one i-spline, with its own border, per secondary mode.
    @testset "coupled source, $geom" for geom in ("R", "RR", "RiRk", "RZ", "RRR")
        r0, r3 = Dict("default" => _SGI_CB.R0), Dict("default" => _SGI_CB.R3X)
        v0 = geom == "RZ" ? Dict("default" => _SGI_SS.Chebyshev.R0) : r0
        make(bc) = createGrid(SpringsteelGridParameters(; geometry = geom, iMin = 1.0, iMax = 3.0,
            num_cells = 6, vars = Dict("u" => 1, "w" => 2), BCL = bc, BCR = bc,
            (geom in ("RR", "RRR") ? (jMin = 0.0, jMax = 2.0, num_cells_j = 4, BCU = r0, BCD = r0) : (;))...,
            (geom in ("RiRk", "RZ", "RRR") ? (kMin = 0.0, kMax = 2.0, kDim = 21, BCB = v0, BCT = v0) : (;))...))
        free, g = make(r0), make(r3)
        for p in (free, g)
            pts = getGridpoints(p)
            for v in 1:2, i in 1:size(pts, 1)
                x = view(pts, i, :)
                p.physical[i, v, 1] = v * exp(-0.3x[1]) *
                    prod(1 + (d + 1) * x[d] for d in 2:length(x); init = 1.0)
            end
            spectralTransform!(p)
        end
        # each mode's border: the border coefficients of its own unconstrained fit
        n = g.params.b_iDim
        for v in 1:2, (m, I) in enumerate(CartesianIndices(size(g.ibasis.data)[1:end-1]))
            sp = free.ibasis.data[I, v]
            sp.b .= view(free.spectral, (m-1)*n+1:m*n, v)
            SAtransform!(sp)
            g.ibasis.data[I, v].ahat[[1:3; n-2:n]] .= sp.a[[1:3; n-2:n]]
        end
        gridTransform!(g)
        r = interpolate_to_grid(g, g)
        @test _sgi_maxdiff(r, g.physical[:, :, 1]) < 1e-11 * maximum(abs, r)
    end

    # The RR, RZ and RRR paths evaluated the splines at points outside the source, which throws,
    # before the `out_of_bounds` rule could apply.
    @testset "target past the source, $geom" for geom in ("R", "RR", "RiRk", "RZ", "RRR")
        r0 = Dict("default" => _SGI_CB.R0)
        v0 = geom == "RZ" ? Dict("default" => _SGI_SS.Chebyshev.R0) : r0
        make(a, b) = createGrid(SpringsteelGridParameters(; geometry = geom, iMin = a, iMax = b,
            num_cells = 6, vars = Dict("u" => 1), BCL = r0, BCR = r0,
            (geom in ("RR", "RRR") ? (jMin = a, jMax = b, num_cells_j = 4, BCU = r0, BCD = r0) : (;))...,
            (geom in ("RiRk", "RZ", "RRR") ? (kMin = a, kMax = b, kDim = 9, BCB = v0, BCT = v0) : (;))...))
        src, dst = make(1.0, 3.0), make(2.0, 4.0)
        rows(g) = (p = getGridpoints(g); [p isa AbstractVector ? [p[i]] : p[i, :] for i in 1:size(g.physical, 1)])
        src.physical[:, 1, 1] .= [1 + sum(x) for x in rows(src)]
        spectralTransform!(src)
        inside = [all(<=(3.0), x) for x in rows(dst)]
        @test any(inside) && !all(inside)
        r = vec(interpolate_to_grid(src, dst))
        @test all(isnan, r[.!inside])
        @test _sgi_maxdiff(r[inside], [1 + sum(x) for x in rows(dst)][inside]) < 1e-3
        @test isequal(vec(interpolate_to_grid(src, dst; out_of_bounds = 7.0)), ifelse.(inside, r, 7.0))
        @test_throws DomainError interpolate_to_grid(src, dst; out_of_bounds = :error)
    end

    # The in-place method had no `coordinate_map` keyword within one geometry (MethodError), though
    # the guide offers it. The map takes the target's coordinates and returns the source's.
    @testset "in place with a coordinate_map, $geom" for (geom, map) in (
            ("R",    x -> x + 0.25),                 ("RR",  (x, y) -> (x + 0.25, 4.0 - y)),
            ("RZ",   (x, z) -> (x + 0.25, 4.0 - z)), ("RiRk", (x, z) -> (x + 0.25, 4.0 - z)),
            ("RRR",  (x, y, z) -> (x + 0.25, z, y)), ("RL",  (r, l) -> (r, mod2pi(l + 0.5))))
        r0 = Dict("default" => _SGI_CB.R0)
        v0 = geom == "RZ" ? Dict("default" => _SGI_SS.Chebyshev.R0) : r0
        make(a, b) = createGrid(SpringsteelGridParameters(; geometry = geom, iMin = a, iMax = b,
            num_cells = 6, vars = Dict("u" => 1, "w" => 2), BCL = r0, BCR = r0,
            (geom in ("RR", "RRR") ? (jMin = 1.0, jMax = 3.0, num_cells_j = 4, BCU = r0, BCD = r0) : (;))...,
            (geom in ("RiRk", "RZ", "RRR") ? (kMin = 1.0, kMax = 3.0, kDim = 9, BCB = v0, BCT = v0) : (;))...))
        src, dst = make(1.0, 3.0), make(1.0, 2.5)
        rows(g) = (p = getGridpoints(g); [p isa AbstractVector ? (p[i],) : Tuple(p[i, :]) for i in 1:size(g.physical, 1)])
        f(x...) = geom == "RL" ? 2 + x[1] * cos(x[2]) : 1 + sum(d * x[d] for d in eachindex(x))
        for v in 1:2
            src.physical[:, v, 1] .= [v * f(x...) for x in rows(src)]
        end
        spectralTransform!(src)
        out = interpolate_to_grid(src, dst; coordinate_map = map)
        @test maximum(abs, out[:, 1] .- [f(map(x...)...) for x in rows(dst)]) < 1e-3
        dst.physical .= -5.0
        @test interpolate_to_grid!(src, dst; vars = ["u"], coordinate_map = map) === dst
        @test dst.physical[:, 1, 1] == out[:, 1]
        @test all(isnan, dst.physical[:, 1, 2:end])
        @test all(==(-5.0), dst.physical[:, 2, :])
        # without a map, and with `nothing`: the direct path
        plain = interpolate_to_grid(src, dst)
        interpolate_to_grid!(src, dst; coordinate_map = nothing)
        @test isequal(dst.physical[:, :, 1], plain)
    end
end
