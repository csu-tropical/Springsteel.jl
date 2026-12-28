# The solved coefficients behind `evaluate_unstructured` (and `evaluate_grid_points`,
# `interpolate_to_grid`) on the Fourier-azimuth grids are cached between calls. They depend on
# the spectral coefficients AND on the inhomogeneous border (R3X) of every wavenumber, which
# lives outside the spectral array. The cache compared a hash of the spectral column only: a
# border changed after an evaluation was not seen, and neither was a change of some spectral
# coefficients of a long column (Base's `hash` samples an array of 8192 elements or more).
#
# Every comparison is with a grid that has never been evaluated, bitwise.

using Springsteel
using Test

const _EB_SS = Springsteel
const _EB_CB = Springsteel.CubicBSpline

_eb_field(x, v) = v * exp(-0.3x[1]) * (1 + 0.5cos(x[2]) + 0.3sin(2x[2])) *
                  (length(x) < 3 ? 1.0 : 1 + x[3] + cos(3x[3]))

function _eb_nest(geom)
    vars = Dict("u" => 1, "w" => 2)
    bc(b) = Dict(k => b for k in keys(vars))
    cfg = Dict{Symbol,Any}(:topology => :embedded, :geometry => geom, :cells => [10, 8],
        :domains => geom[1] == 'S' ? [(0.0, 2.0), (0.4, 1.2)] : [(0.0, 10.0), (2.0, 6.0)],
        :vars => vars, :BCL => bc(NaturalBC()), :BCR => bc(NaturalBC()))
    geom[end] == 'R' && merge!(cfg, Dict{Symbol,Any}(:kMin => 0.0, :kMax => 2.0, :num_cells_k => 5))
    geom[end] == 'Z' && merge!(cfg, Dict{Symbol,Any}(:kMin => 0.0, :kMax => 2.0, :kDim => 8,
                                    :BCB => bc(Chebyshev.R0), :BCT => bc(Chebyshev.R0)))
    mg = createMultiGrid(cfg)
    for p in mg.mpg.patches
        pts = getGridpoints(p)
        for v in 1:2, i in 1:size(pts, 1)
            p.physical[i, v, 1] = _eb_field(view(pts, i, :), v)
        end
    end
    spectralTransform!(mg)
    multiGridTransform!(mg)
    return mg, mg.mpg.interfaces[1].secondary
end

# The parent's border on `child`, by the public calls a driver makes.
function _eb_couple!(mg, patch, child)
    for i in mg.mpg.interfaces
        i.secondary === patch || continue
        apply_interface_payload!(i.metadata, child, compute_interface_payload(i.metadata, i.primary))
    end
    return child
end

# A grid with the state of `g` that no evaluator has seen.
function _eb_unseen(g)
    n = createGrid(g.params)
    n.spectral .= g.spectral
    reg = get(_EB_SS._WN_AHAT_REGISTRY, objectid(g), nothing)
    reg === nothing || (_EB_SS._WN_AHAT_REGISTRY[objectid(n)] = deepcopy(reg))
    for (s, t) in zip(g.ibasis.data, n.ibasis.data); t.ahat .= s.ahat; end
    for (s, t) in zip(g.ibasis.wn, n.ibasis.wn); t.ahat .= s.ahat; end
    return n
end

# Every public evaluator that reads the cache.
function _eb_evaluate(g)
    gp = g.params
    r = gp.iMin .+ (gp.iMax - gp.iMin) .* [0.01, 0.03, 0.4, 0.97, 0.99]
    λ = [0.3, 1.0, 2.0, 4.0, 5.5]
    is3d = length(gp.geometry) == 3
    z = [0.1, 0.7, 1.3, 1.9, 1.0]
    out = Any[evaluate_unstructured(g, is3d ? hcat(r, λ, z) : hcat(r, λ))]
    gp.geometry == "RL"  && push!(out, evaluate_grid_points(g, hcat(r, λ)))
    gp.geometry == "RLR" && push!(out, evaluate_grid_points(g, hcat(r, λ), z))
    if gp.geometry in ("RL", "RLR")
        target = createGrid(SpringsteelGridParameters(geometry = is3d ? "RRR" : "RR",
            iMin = 2.1, iMax = 3.0, num_cells = 3, jMin = 0.2, jMax = 1.1,
            kMin = 0.0, kMax = is3d ? 2.0 : 0.0, kDim = is3d ? 9 : 0,
            vars = gp.vars, BCL = Dict("default" => _EB_CB.R0), BCR = Dict("default" => _EB_CB.R0),
            BCU = Dict("default" => _EB_CB.R0), BCD = Dict("default" => _EB_CB.R0),
            BCB = Dict("default" => _EB_CB.R0), BCT = Dict("default" => _EB_CB.R0)))
        push!(out, interpolate_to_grid(g, target))
    end
    return out
end
_eb_cached(g, v) = length(g.params.geometry) == 3 ? _EB_SS._get_ahat_cache_rlz(g, v) :
                                                    _EB_SS._get_ahat_cache_rl(g, v)

@testset "evaluators see a changed border" begin

    @testset "$geom" for geom in ("RL", "RLZ", "RLR", "SL", "SLZ", "SLR")
        mg, patch = _eb_nest(geom)
        coupled = _eb_evaluate(patch)
        g = createGrid(patch.params)            # the patch without its border: zero
        g.spectral .= patch.spectral
        zero_border = _eb_evaluate(g)
        @test maximum(abs, zero_border[1] .- coupled[1]) > 1e-2
        check() = @test isequal(_eb_evaluate(g), _eb_evaluate(_eb_unseen(g)))
        check()

        # first border, applied after an evaluation
        _eb_couple!(mg, patch, g)
        @test isequal(_eb_evaluate(g), coupled)

        # other values in an existing border (every step of a nested run), one variable's, and
        # one coefficient of one slot
        for itf in mg.mpg.interfaces; itf.primary.spectral .*= 1.5; end
        _eb_couple!(mg, patch, g)
        @test !isequal(_eb_evaluate(g), coupled)
        check()
        M = _EB_SS._wavenumber_ahat_matrix(g, 2)
        M[1, 1] += 0.25
        check()
        M[1, 1] -= 0.25
        M[end, end - 1] += 0.25
        check()

        # and with the border removed the splines' own `ahat` counts
        _EB_SS._clear_wavenumber_ahat!(g)
        foreach(sp -> fill!(sp.ahat, 0.0), g.ibasis.data)
        @test isequal(_eb_evaluate(g), zero_border)
        for n in 1:3
            g.ibasis.data[n, 1].ahat[1] = 0.5n
            check()
        end

        # unchanged state: the same solved coefficients, not a new solve
        A = _eb_cached(g, 1)
        @test _eb_cached(g, 1) === A
        _eb_couple!(mg, patch, g)
        A = _eb_cached(g, 1)
        @test A == _eb_cached(_eb_unseen(g), 1)
        @test _eb_cached(g, 1) === A
        _eb_couple!(mg, patch, g)                # the same values again
        @test _eb_cached(g, 1) === A
        gridTransform!(g)                        # leaves other values in the splines' ahat
        @test _eb_cached(g, 1) === A
        @test (@allocated _eb_cached(g, 1)) <= 64
        foreach(k -> _EB_SS._release_eval_grid!(k), (g, patch))
    end

    # Grids whose wavenumbers have splines of their own (`ibasis.wn`), no registry entry.
    @testset "$geom, per-wavenumber splines" for geom in ("RL", "RLR")
        d(b) = Dict("default" => b)
        g = createGrid(SpringsteelGridParameters(; geometry = geom, iMin = 0.0, iMax = 8.0,
            num_cells = 8, vars = Dict("u" => 1, "w" => 2), BCL = d(_EB_CB.R0),
            BCR = d(_EB_CB.R3X),
            BCL_wavenumber = Dict(v => Dict(1 => _EB_CB.R1T0) for v in ("u", "w")),
            (geom == "RLR" ? (; kMin = 0.0, kMax = 2.0, kDim = 9, BCB = d(_EB_CB.R0),
                                BCT = d(_EB_CB.R0)) : (;))...))
        @test !isempty(g.ibasis.wn) && !_EB_SS._has_wavenumber_ahat(g)
        g.spectral .= sin.(1:length(g.spectral)) |> x -> reshape(x, size(g.spectral))
        pts = geom == "RL" ? [7.5 0.4; 7.9 2.0] : [7.5 0.4 0.3; 7.9 2.0 1.4]
        before = evaluate_unstructured(g, pts)
        for (part, k) in ((1, 2), (2, 5))
            g.ibasis.wn[part, k, 2].ahat[end] = 0.7
            now = evaluate_unstructured(g, pts)
            @test now[:, 2] != before[:, 2] && now[:, 1] == before[:, 1]
            @test now == evaluate_unstructured(_eb_unseen(g), pts)
            before = now
        end
        A = _eb_cached(g, 2)
        @test _eb_cached(g, 2) === A
        @test (@allocated _eb_cached(g, 2)) <= 64
    end

    # A column of more than 8192 coefficients, each changed in turn (every 7th of the first 2000).
    @testset "any spectral coefficient, long column" begin
        g = createGrid(SpringsteelGridParameters(geometry = "RLR", iMin = 0.0, iMax = 10.0,
            num_cells = 10, kMin = 0.0, kMax = 2.0, kDim = 60, vars = Dict("u" => 1),
            BCL = Dict("u" => _EB_CB.R0), BCR = Dict("u" => _EB_CB.R0),
            BCB = Dict("u" => _EB_CB.R0), BCT = Dict("u" => _EB_CB.R0)))
        g.spectral[:, 1] .= sin.(1:size(g.spectral, 1))
        @test size(g.spectral, 1) > 8192
        missed = 0
        for n in 1:7:2000
            A = copy(_eb_cached(g, 1))
            g.spectral[n, 1] += 1.0
            missed += _eb_cached(g, 1) == A
        end
        @test missed == 0
        # NaN is a value like any other: no solve repeated, none missed
        g.spectral[5, 1] = NaN
        A = _eb_cached(g, 1)
        @test _eb_cached(g, 1) === A && any(isnan, A)
        g.spectral[5, 1] = 0.0
        @test !any(isnan, _eb_cached(g, 1))
        # neither is -0.0 taken for 0.0
        A = _eb_cached(g, 1)
        g.spectral[5, 1] = -0.0
        @test _eb_cached(g, 1) !== A
    end
end
