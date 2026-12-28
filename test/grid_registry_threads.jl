# The registries of per-grid state (`_WN_AHAT_REGISTRY`: the border of a coupled Fourier-azimuth
# patch; `_GRID_CENTER_REGISTRY`) are read by transforms while another task may be loading,
# coupling or relocating a different grid. With a plain `Dict` a reader could miss its entry (a
# zero border, silently) or crash while an insertion rebuilt the table.

using Springsteel
using SharedArrays
using Test

const _RT_SS = Springsteel

_rt_grid() = createGrid(SpringsteelGridParameters(geometry = "RL", iMin = 0.0, iMax = 3.0,
    num_cells = 3, vars = Dict("u" => 1, "w" => 2), BCL = Dict("default" => CubicBSpline.R0),
    BCR = Dict("default" => CubicBSpline.R3X)))

@testset "per-grid registries under threads" begin

    # The property itself, without relying on a race to show up: a table that a reader has in
    # hand does not change when entries are added, extended or removed.
    @testset "a published table is never changed" begin
        REG = _RT_SS._WN_AHAT_REGISTRY
        g, h = _rt_grid(), _rt_grid()
        a = collect(1.0:g.params.b_iDim)
        _RT_SS._set_wavenumber_ahat!(g, 1, 0, a, 4)
        t0 = _RT_SS._table(REG); n0 = length(t0); entry = t0[objectid(g)]
        _RT_SS._set_wavenumber_ahat!(h, 1, 2, a, 4)          # another grid
        _RT_SS._set_wavenumber_ahat!(g, 2, 1, 2 .* a, 4)     # another variable of this one
        @test length(t0) == n0
        @test collect(keys(entry)) == [1]
        @test length(REG) == n0 + 1
        @test _RT_SS._get_wavenumber_ahat(g, 1, 0) == a
        @test _RT_SS._get_wavenumber_ahat(g, 2, 1) == 2 .* a
        @test _RT_SS._get_wavenumber_ahat(h, 1, 2) == a
        # a value written to an existing column is in place: no new table (every nest step)
        t1 = _RT_SS._table(REG)
        _RT_SS._set_wavenumber_ahat!(g, 1, 3, a, 4)
        @test _RT_SS._table(REG) === t1
        _RT_SS._clear_wavenumber_ahat!(g); _RT_SS._clear_wavenumber_ahat!(h)
        @test haskey(t1, objectid(g)) && !_RT_SS._has_wavenumber_ahat(g)
        t2 = _RT_SS._table(REG)
        _RT_SS._clear_wavenumber_ahat!(g)                    # nothing to remove: no copy
        @test _RT_SS._table(REG) === t2
    end

    # The transforms look the entry up once per call and load a slot of it before every solve.
    # Reference: each slot solved with the `ahat` that a lookup of its own returns.
    @testset "splineTransform! reads every slot, $geom" for geom in ("RL", "RLR")
        d(b) = Dict("default" => b)
        g = createGrid(SpringsteelGridParameters(; geometry = geom, iMin = 0.0, iMax = 4.0,
            num_cells = 4, vars = Dict("u" => 1, "w" => 2), BCL = d(CubicBSpline.R0),
            BCR = d(CubicBSpline.R3X), (geom == "RLR" ? (; kMin = 0.0, kMax = 2.0, kDim = 9,
            BCB = d(CubicBSpline.R0), BCT = d(CubicBSpline.R0)) : (;))...))
        n = g.params.b_iDim; ns = size(g.spectral, 1) ÷ n
        slot(s) = geom == "RL" && s > 0 ? s + 1 : s   # the registry's RL layout skips slot 1
        shared = SharedArray{Float64}(size(g.spectral))
        shared .= sin.(reshape(1:length(shared), size(shared)))
        for v in 1:2, s in 0:ns-1
            _RT_SS._set_wavenumber_ahat!(g, v, slot(s), [zeros(n - 3); cos.(s * v .+ (1:3))],
                                          slot(ns - 1) + 1)
        end
        ref = zeros(size(g.spectral))
        for v in 1:2, s in 0:ns-1
            sp = g.ibasis.data[1, v]                  # the three splines differ in `ahat` only
            sp.ahat .= _RT_SS._get_wavenumber_ahat(g, v, slot(s))
            ref[s*n+1:(s+1)*n, v] .= SAtransform(sp, shared[s*n+1:(s+1)*n, v])
        end
        splineTransform!(shared, g)
        @test g.spectral == ref
        t = createGrid(g.params)
        splineTransform!(shared, g, t)
        @test t.spectral == ref
        _RT_SS._clear_wavenumber_ahat!(g)
    end

    @testset "lookups do not allocate" begin
        g = _rt_grid()
        _RT_SS._set_wavenumber_ahat!(g, 1, 0, zeros(g.params.b_iDim), 4)
        # The sum goes to `out`: Julia 1.10 counts the box of a returned Float64 (16 bytes for any
        # function, called from here), which is not the lookup's.
        out = Ref(0.0)
        look(out, g) = (for i in 1:100
                            _RT_SS._has_wavenumber_ahat(g) && (out[] += _RT_SS._get_wavenumber_ahat(g, 1, 0)[1])
                            out[] += _RT_SS._wavenumber_ahat_matrix(g, 1)[1]
                        end; nothing)
        look(out, g)
        @test (@allocated look(out, g)) == 0
        # nor does writing a column of an existing entry (every slot of every nest step)
        a = zeros(g.params.b_iDim)
        put(g, a) = (for i in 1:100; _RT_SS._set_wavenumber_ahat!(g, 1, i % 4, a, 4); end)
        put(g, a)
        @test (@allocated put(g, a)) == 0
        _RT_SS._clear_wavenumber_ahat!(g)
    end

    # Loading, coupling and relocating in some threads while a coupled child is transformed in
    # another, in its own process for the threads. A race is a matter of luck (the plain `Dict`
    # passed this most of the time and crashed when its table was rebuilt under a reader); the
    # first testset is the one that states the property.
    @testset "transform one patch while others are loaded and registered" begin
        script = joinpath(@__DIR__, "helpers", "registry_race.jl")
        cmd = `$(Base.julia_cmd()) --startup-file=no --threads=4 --project=$(Base.active_project()) $script`
        out = IOBuffer()
        ok = success(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
        text = String(take!(out))
        ok || println(text[1:min(end, 4000)])
        @test ok
        @test occursin("registry race: ok", text)
    end
end
