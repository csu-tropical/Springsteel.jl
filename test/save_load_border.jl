# save_grid / load_grid of a grid whose boundary data is not in `params`.
#
# An inhomogeneous border (R3X: a nested child pinned by its parent, or `set_boundary_values!`;
# R1T1X: a prescribed wall derivative) is DATA that every solve adds to the spectral
# coefficients, and it lives outside `params`, `spectral` and `physical`:
#   - per-mode grids (R, RR, RZ, RiRk, RRR): the `ahat` of each i-spline;
#   - Fourier-azimuth grids (RL, RLZ, RLR, SL, SLZ, SLR): the wavenumber registry (one column
#     per wavenumber and vertical mode), as those grids share a few radial splines;
#   - `ahat` of j- and k-splines, and the k-basis `wall_du` columns (R1T1X on RiRk);
#   - lower bounds installed at run time with `set_lower_bound!` (not in `params.positivity`).
# The centre of a relocated patch (`grid_center`; RL, RLZ, RLR) is kept outside them as well: no
# transform reads it, but without it the patch's position is lost.
# Up to 1.5.1 `save_grid` wrote none of it, so a reloaded grid's transforms used a zero border.
#
# Everything is compared BITWISE: the arrays are stored exactly, `createGrid` rebuilds the same
# factorisations from the same `params`, and within one process the FFTW plans are the cached
# ones. (A plan made in another process may differ, and with it the last bit of a Fourier or
# Chebyshev transform; the stored data does not.)

using Springsteel
using JLD2
using Random
using Test

const _SL_SS = Springsteel
const _SL_CB = Springsteel.CubicBSpline

_sl_field(x::AbstractVector, v) = v * exp(-0.3x[1]) *
    (length(x) == 1 ? 1.0 : 1 + 0.5cos(x[2]) + 0.3sin(2x[2])) *
    (length(x) < 3 ? 1.0 : 1 + x[3] + cos(3x[3]))

function _sl_fill!(g; f = _sl_field)
    pts = getGridpoints(g)
    for v in values(g.params.vars), i in 1:size(pts, 1)
        g.physical[i, v, 1] = f(view(pts, i, :), v)
    end
    return g
end

function _sl_roundtrip(g; kw...)
    mktempdir() do dir
        f = joinpath(dir, "grid.jld2")
        save_grid(f, g; kw...)
        return load_grid(f)
    end
end

# What the layout of format 1.1 (Springsteel ≤ 1.5.1) holds.
function _sl_save_old(f, g)
    jldopen(f, "w"; compress = true) do io
        io["format_version"] = "1.1"
        io["params"]   = g.params
        io["spectral"] = g.spectral
        io["physical"] = g.physical
    end
end

_sl_regular(g) = regularGridTransform(g, getRegularGridpoints(g))
_sl_native(g)  = (gridTransform!(g); copy(g.physical))

# Every slot (value and derivatives) of the native and regular transforms, in both orders: the
# regular transform first, so it cannot lean on what `gridTransform!` left in the splines.
function _sl_check(g, g2)
    @test typeof(g2) == typeof(g)
    @test g2.spectral == g.spectral
    @test g2.physical == g.physical
    @test _sl_regular(g2) == _sl_regular(g)
    @test _sl_native(g2) == _sl_native(g)
    @test _sl_regular(g2) == _sl_regular(g)
    return nothing
end

# The status of the file, new and old, against the constructed splines.
function _sl_check_status(g)
    inhom = any(s -> any(_SL_CB._has_ahat, last(s)), _SL_SS._spline_sets(g))
    mktempdir() do dir
        f = joinpath(dir, "s.jld2")
        save_grid(f, g)
        @test grid_border_status(f) === (inhom ? :stored : :homogeneous)
        _sl_save_old(f, g)
        @test grid_border_status(f) === (inhom ? :unknown : :homogeneous)
    end
end

# The border must matter for the check above to mean anything.
function _sl_border_matters(g)
    bare = createGrid(g.params)
    bare.spectral .= g.spectral
    n = _sl_native(g)
    return maximum(abs, _sl_native(bare) .- n) > 1e-3 * maximum(abs, n)
end

function _sl_multigrid(geom, topo; cap = 0, extra...)
    vars = Dict("u" => 1, "w" => 2)
    sph = geom[1] == 'S'
    cfg = topo === :chain ?
        Dict{Symbol,Any}(:topology => :chain, :geometry => geom, :cells => 6,
            :boundaries => sph ? [0.0, 0.4, 1.2] : [0.0, 1.0, 3.0]) :
        Dict{Symbol,Any}(:topology => :embedded, :geometry => geom, :cells => [10, 8],
            :domains => sph ? [(0.0, 2.0), (0.4, 1.2)] : [(0.0, 10.0), (2.0, 6.0)])
    bc(b) = Dict(k => b for k in keys(vars))
    merge!(cfg, Dict{Symbol,Any}(:vars => vars, :BCL => bc(NaturalBC()), :BCR => bc(NaturalBC())))
    if geom in ("RR", "RRR")
        merge!(cfg, Dict{Symbol,Any}(:jMin => 0.0, :jMax => 2.0, :num_cells_j => 5,
                                     :BCU => bc(NaturalBC()), :BCD => bc(NaturalBC())))
    end
    if geom in ("RiRk", "RRR", "RLR", "SLR")
        merge!(cfg, Dict{Symbol,Any}(:kMin => 0.0, :kMax => 2.0, :num_cells_k => 5))
    elseif geom in ("RZ", "RLZ", "SLZ")
        merge!(cfg, Dict{Symbol,Any}(:kMin => 0.0, :kMax => 2.0, :kDim => 8,
                                     :BCB => bc(Chebyshev.R0), :BCT => bc(Chebyshev.R0)))
    end
    cap > 0 && (cfg[:max_ring_points] = cap)
    merge!(cfg, Dict{Symbol,Any}(extra))
    mg = createMultiGrid(cfg)
    foreach(_sl_fill!, mg.mpg.patches)
    spectralTransform!(mg)
    multiGridTransform!(mg)
    return mg
end

const _SL_FOURIER = ("RL", "RLZ", "RLR", "SL", "SLZ", "SLR")

@testset "save/load: border and wall data" begin

    # Each patch saved and loaded on its own: no parent, no interface, nothing re-applied.
    @testset "$geom $topo" for geom in ("R", "RR", "RZ", "RiRk", "RRR", _SL_FOURIER...),
                               topo in (:chain, :embedded)
        mg = _sl_multigrid(geom, topo)
        children = [itf.secondary for itf in mg.mpg.interfaces]
        for p in mg.mpg.patches
            g2 = _sl_roundtrip(p)
            if any(c -> c === p, children)
                @test _sl_border_matters(p)
                @test _SL_SS._has_wavenumber_ahat(p) == (geom in _SL_FOURIER)
            end
            @test _SL_SS._has_wavenumber_ahat(g2) == _SL_SS._has_wavenumber_ahat(p)
            _sl_check_status(p)
            _sl_check(p, g2)
        end
    end

    @testset "capped rings: $geom $topo" for geom in ("RL", "RLZ", "RLR"), topo in (:chain, :embedded)
        mg = _sl_multigrid(geom, topo; cap = 24)
        for itf in mg.mpg.interfaces
            p = itf.secondary
            @test any(r -> p.jbasis.data[r, 1].params.yDim == 24, 1:p.params.iDim)
            @test _sl_border_matters(p)
            _sl_check(p, _sl_roundtrip(p))
        end
    end

    @testset "per-wavenumber radial splines (RL axis treatment)" begin
        mg = _sl_multigrid("RL", :chain; axis_regularity = Dict("default" => :scalar))
        p = mg.mpg.interfaces[1].secondary
        @test !isempty(p.ibasis.wn)
        _sl_check(p, _sl_roundtrip(p))
    end

    # A border set on the shared splines themselves (every wavenumber then uses it).
    @testset "set by hand on the splines, no registry (RL)" begin
        g = createGrid(SpringsteelGridParameters(geometry = "RL", iMin = 0.0, iMax = 3.0,
            num_cells = 6, vars = Dict("u" => 1), BCL = Dict("u" => _SL_CB.R0),
            BCR = Dict("u" => _SL_CB.R3X)))
        spectralTransform!(_sl_fill!(g))
        _SL_CB.set_ahat_r3x!(g.ibasis.data[1, 1], 0.4, -0.1, 0.0, :right)
        gridTransform!(g)
        @test !_SL_SS._has_wavenumber_ahat(g)
        g2 = _sl_roundtrip(g)
        @test !_SL_SS._has_wavenumber_ahat(g2)
        _sl_check(g, g2)
    end

    @testset "set_boundary_values!: $geom" for geom in ("R", "RR", "RZ", "RiRk")
        kw = geom == "RR" ? (jMin = 0.0, jMax = 2.0, num_cells_j = 5) :
             geom == "RZ" ? (kMin = 0.0, kMax = 2.0, kDim = 8) :
             geom == "RiRk" ? (kMin = 0.0, kMax = 2.0, num_cells_k = 5) : (;)
        sec = geom == "RR" ? (BCU = Dict("u" => _SL_CB.R0), BCD = Dict("u" => _SL_CB.R0)) :
              geom == "RiRk" ? (BCB = Dict("u" => _SL_CB.R0), BCT = Dict("u" => _SL_CB.R0)) : (;)
        g = createGrid(SpringsteelGridParameters(; geometry = geom, iMin = 0.0, iMax = 3.0,
            num_cells = 6, vars = Dict("u" => 1), BCL = Dict("u" => _SL_CB.R3X),
            BCR = Dict("u" => _SL_CB.R3X), kw..., sec...))
        spectralTransform!(_sl_fill!(g))
        n = geom == "RR" ? g.params.jDim : g.params.kDim
        for (side, a) in ((:left, 2.0), (:right, 0.7))
            geom == "R" ? set_boundary_values!(g, side, "u", a, 0.3, -0.2) :
                set_boundary_values!(g, side, "u", a .+ 0.1 .* sin.(1:n), fill(0.3, n), fill(-0.2, n))
        end
        gridTransform!(g)
        @test _sl_border_matters(g)
        _sl_check(g, _sl_roundtrip(g))
    end

    @testset "R1T1X wall derivatives (RiRk)" begin
        g = createGrid(SpringsteelGridParameters(geometry = "RiRk", iMin = 0.0, iMax = 3.0,
            num_cells = 6, kMin = 0.0, kMax = 2.0, num_cells_k = 5, vars = Dict("p" => 1, "q" => 2),
            BCL = Dict("default" => _SL_CB.R0), BCR = Dict("default" => _SL_CB.R0),
            BCB = Dict("p" => _SL_CB.R1T1X, "q" => _SL_CB.R0),
            BCT = Dict("p" => _SL_CB.R1T1X, "q" => _SL_CB.R0)))
        spectralTransform!(_sl_fill!(g))
        x = g.ibasis.data[1, 1].mishPoints
        set_wall_derivatives!(g, :bottom, "p", 1 .+ sin.(x))
        set_wall_derivatives!(g, :top, "p", -cos.(x))
        gridTransform!(g)
        @test _sl_border_matters(g)
        g2 = _sl_roundtrip(g)
        @test g2.kbasis.wall_du == g.kbasis.wall_du
        _sl_check_status(g)
        _sl_check(g, g2)
    end

    # The j- and k-splines of a tensor-product grid are shared by every row and column, and
    # carry an inhomogeneous condition in their own ahat.
    @testset "ahat on j- and k-splines (RRR)" begin
        d(b) = Dict("u" => b)
        g = createGrid(SpringsteelGridParameters(geometry = "RRR", iMin = 0.0, iMax = 3.0,
            num_cells = 5, jMin = 0.0, jMax = 2.0, num_cells_j = 5, kMin = 0.0, kMax = 2.0,
            num_cells_k = 5, vars = Dict("u" => 1), BCL = d(_SL_CB.R0), BCR = d(_SL_CB.R0),
            BCU = d(_SL_CB.R3X), BCD = d(_SL_CB.R0), BCB = d(_SL_CB.R1T1X), BCT = d(_SL_CB.R0)))
        spectralTransform!(_sl_fill!(g))
        rng = MersenneTwister(3)
        for sp in g.jbasis.data; _SL_CB.set_ahat_r3x!(sp, randn(rng), randn(rng), 0.0, :left); end
        for sp in g.kbasis.data; _SL_CB.set_ahat_neumann!(sp, randn(rng), :left); end
        gridTransform!(g)
        @test _sl_border_matters(g)
        _sl_check(g, _sl_roundtrip(g))
    end

    @testset "lower bounds installed at run time (RiRk)" begin
        g = createGrid(SpringsteelGridParameters(geometry = "RiRk", iMin = 0.0, iMax = 3.0,
            num_cells = 12, kMin = 0.0, kMax = 2.0, num_cells_k = 10, vars = Dict("q" => 1, "r" => 2),
            BCL = Dict("default" => _SL_CB.R0), BCR = Dict("default" => _SL_CB.R0),
            BCB = Dict("default" => _SL_CB.R0), BCT = Dict("default" => _SL_CB.R0),
            positivity = Dict("r" => Dict(:k => 0.0))))
        shaft(x, v) = exp(-((x[1] - 1.5) / 0.15)^8 - ((x[2] - 1.0) / 0.15)^8)
        spectralTransform!(_sl_fill!(g; f = shaft))
        _SL_CB.set_lower_bound!(g.kbasis.data[1], fill(-1e-3, g.params.b_kDim))
        for sp in view(g.ibasis.data, :, 1); _SL_CB.set_lower_bound!(sp, zeros(g.params.b_iDim)); end
        _SL_CB.clear_lower_bound!(g.kbasis.data[2])      # and one in params, removed at run time
        gridTransform!(g)
        @test _sl_border_matters(g)
        g2 = _sl_roundtrip(g)
        @test g2.kbasis.data[1].lower == g.kbasis.data[1].lower
        @test isempty(g2.kbasis.data[2].lower)
        _sl_check(g, g2)
    end

    @testset "homogeneous border: unchanged ($geom)" for geom in ("R", "RZ", "RL", "RLR")
        kw = geom == "RZ" ? (kMin = 0.0, kMax = 2.0, kDim = 8) :
             geom == "RLR" ? (kMin = 0.0, kMax = 2.0, num_cells_k = 5,
                 BCB = Dict("default" => _SL_CB.R0), BCT = Dict("default" => _SL_CB.R0)) : (;)
        g = createGrid(SpringsteelGridParameters(; geometry = geom, iMin = 0.0, iMax = 3.0,
            num_cells = 6, vars = Dict("u" => 1, "w" => 2), BCL = Dict("default" => _SL_CB.R1T1),
            BCR = Dict("default" => _SL_CB.R0), kw...))
        spectralTransform!(_sl_fill!(g))
        gridTransform!(g)
        mktempdir() do dir
            fnew = joinpath(dir, "new.jld2"); fold = joinpath(dir, "old.jld2")
            save_grid(fnew, g); _sl_save_old(fold, g)
            new = load_grid(fnew); old = load_grid(fold)
            @test !_SL_SS._has_wavenumber_ahat(new)
            _sl_check(g, new)
            _sl_check(old, new)
            # nothing about the border is written beyond its (empty) record
            @test filesize(fnew) <= filesize(fold) + 4096
            @test grid_border_status(fnew) === :homogeneous
            @test grid_border_status(fold) === :homogeneous
        end
    end

    @testset "tiles of a coupled patch" begin
        mg = _sl_multigrid("RL", :embedded)
        p = mg.mpg.interfaces[1].secondary
        t = calcTileSizes(p, 2)[end]
        spectralTransform!(_sl_fill!(t))
        # the patch's right border trio is the last tile's
        n = size(_SL_SS._wavenumber_ahat_matrix(p, 1), 2)
        for v in 1:2, slot in 0:(n - 1)
            a = zeros(t.params.b_iDim)
            a[end-2:end] .= _SL_SS._get_wavenumber_ahat(p, v, slot)[end-2:end]
            _SL_SS._set_wavenumber_ahat!(t, v, slot, a, n)
        end
        gridTransform!(t)
        @test _sl_border_matters(t)
        _sl_check(t, _sl_roundtrip(t))
    end

    @testset "independence of source, target and earlier grids" begin
        mg = _sl_multigrid("RL", :chain)
        p = mg.mpg.interfaces[1].secondary
        mktempdir() do dir
            f = joinpath(dir, "a.jld2"); f2 = joinpath(dir, "b.jld2")
            save_grid(f, p)
            @test grid_border_status(f) === :stored
            a = load_grid(f); ref = _sl_regular(p)
            # changing the source's border afterwards does not reach the loaded grid
            before = copy(_SL_SS._get_wavenumber_ahat(p, 1, 0))
            _SL_SS._set_wavenumber_ahat!(p, 1, 0, zeros(length(before)), 1)
            @test _sl_regular(a) == ref
            @test _sl_regular(p) != ref
            # a second generation, and uncompressed
            save_grid(f2, a; compress = false)
            @test _sl_regular(load_grid(f2)) == ref
            # a child that never received its border is not passed on as one that did
            bare = createGrid(p.params)
            bare.spectral .= p.spectral
            save_grid(f2, bare)
            @test grid_border_status(f2) === :unset
            _sl_check(bare, load_grid(f2))
            # ... while a border that was SET to zero is known
            for v in 1:2
                _SL_SS._set_wavenumber_ahat!(bare, v, 0, zeros(p.params.b_iDim),
                                             size(_SL_SS._wavenumber_ahat_matrix(p, v), 2))
            end
            save_grid(f2, bare)
            @test grid_border_status(f2) === :stored
        end
    end

    # The registry outlives its grid; loading in a loop must not keep every border ever read.
    @testset "registry entries of collected loaded grids are dropped" begin
        p = _sl_multigrid("RL", :chain).mpg.interfaces[1].secondary
        mktempdir() do dir
            f = joinpath(dir, "a.jld2"); save_grid(f, p)
            n0 = length(_SL_SS._WN_AHAT_REGISTRY)
            (() -> for _ in 1:20; load_grid(f); GC.gc(); end)()
            GC.gc()
            keep = load_grid(f)
            @test length(_SL_SS._WN_AHAT_REGISTRY) <= n0 + 5
            GC.gc(); load_grid(f)
            @test _SL_SS._has_wavenumber_ahat(keep)       # a live grid's entry stays
            @test _sl_regular(keep) == _sl_regular(p)
        end
    end

    # ── the centre of a relocated patch ─────────────────────────────────────────────────────
    @testset "grid_center: $geom" for geom in ("RL", "RLZ", "RLR")
        mg = _sl_multigrid(geom, :chain)
        @testset "moved, coupled child and parent" begin
            for p in mg.mpg.patches
                relocate_grid!(p, (0.1, -0.2))
                relocate_grid!(p, (0.05, 0.0))
                c = (0.1 + 0.05, -0.2 + 0.0)
                @test grid_center(p) == c
                g2 = _sl_roundtrip(p)
                @test grid_center(g2) === c
                _sl_check(p, g2)
                @test grid_center(_sl_roundtrip(g2)) === c           # a second generation
                # the next move accumulates on it and gives the same patch
                relocate_grid!(p, (-0.1, 0.1)); relocate_grid!(g2, (-0.1, 0.1))
                @test grid_center(g2) === grid_center(p)
                @test g2.spectral == p.spectral
                @test grid_center(_sl_roundtrip(p)) === grid_center(p)
            end
        end
        @testset "never moved; files without the centre" begin
            g = createGrid(mg.mpg.patches[end].params)     # the outermost: no border condition
            spectralTransform!(_sl_fill!(g))
            mktempdir() do dir
                f = joinpath(dir, "a.jld2"); save_grid(f, g)
                @test jldopen(io -> io["grid_center"], f, "r") == [0.0, 0.0]
                @test grid_center(load_grid(f)) === (0.0, 0.0)
                # moved, but written by 1.5.0 or earlier: nothing in the file says so
                relocate_grid!(g, (0.1, -0.2))
                _sl_save_old(f, g)
                logs, old = Test.collect_test_logs(() -> load_grid(f))
                @test isempty(logs)
                @test grid_center(old) === (0.0, 0.0)
                @test old.spectral == g.spectral
                # 1.2 as first written, with the border record and without the centre
                jldopen(f, "r+") do io
                    delete!(io, "format_version"); io["format_version"] = "1.2"
                    io["border/status"] = "homogeneous"
                end
                logs, old = Test.collect_test_logs(() -> load_grid(f))
                @test isempty(logs)
                @test grid_center(old) === (0.0, 0.0)
            end
        end
    end

    @testset "grid_center: only grids that can be relocated record one ($geom)" for geom in ("R", "SL", "SLR")
        g = _sl_multigrid(geom, :chain).mpg.patches[1]
        mktempdir() do dir
            f = joinpath(dir, "a.jld2"); save_grid(f, g)
            @test !jldopen(io -> haskey(io, "grid_center"), f, "r")
        end
    end

    # Files of format 1.1, before the border record. `r3x_child_v150.jld2` was written by
    # Springsteel 1.5.0 (test/fixtures/make_border_fixture.jl): the RLR child of a chain.
    @testset "older files" begin
        fixture = joinpath(@__DIR__, "fixtures", "r3x_child_v150.jld2")
        @test grid_border_status(fixture) === :unknown
        g = @test_logs (:warn, r"border") match_mode = :any load_grid(fixture)
        @test g isa RLR_Grid
        # saving it again in the new format does not turn the unknown border into a known one
        mktempdir() do dir
            f = joinpath(dir, "again.jld2")
            save_grid(f, g)
            @test grid_border_status(f) === :unset
        end
        @test !_SL_SS._has_wavenumber_ahat(g)
        jldopen(fixture, "r") do io
            @test io["format_version"] == "1.1"
            @test g.spectral == io["spectral"]
            @test g.physical == io["physical"]
        end
        # the values at the gridpoints are the child's; its border is zero, so a transform
        # does not reproduce them
        stored = copy(g.physical)
        @test maximum(abs, _sl_native(g) .- stored) > 1e-2 * maximum(abs, stored)

        # an older file of a grid with no inhomogeneous condition is complete: no warning
        legacy = joinpath(@__DIR__, "fixtures", "legacy_grid_v1_rr.jld2")
        @test grid_border_status(legacy) === :homogeneous
        logs, _ = Test.collect_test_logs(() -> load_grid(legacy))
        @test !any(l -> occursin("border", string(l.message)), logs)   # (JLD2 notes the old params type)
    end

    # What a reader of format 1.1 does with a new file: it reads three keys and nothing else.
    @testset "new files keep the 1.1 keys" begin
        p = _sl_multigrid("RLR", :chain).mpg.interfaces[1].secondary
        mktempdir() do dir
            f = joinpath(dir, "new.jld2"); save_grid(f, p)
            jldopen(f, "r") do io
                @test io["format_version"] == "1.2"
                @test io["params"] isa SpringsteelGridParameters
                @test io["spectral"] == p.spectral
                @test io["physical"] == p.physical
            end
            # a caller that appends its own keys (Scythe's checkpoints) does not disturb it
            jldopen(io -> (io["nest_border_relax"] = 0.5), f, "r+")
            _sl_check(p, load_grid(f))
        end
    end
end
