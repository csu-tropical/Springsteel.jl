# regularGridTransform on a coupled (R3X) patch: the per-wavenumber border.
#
# The Fourier-azimuth grids (RL, RLZ, RLR, SL, SLZ, SLR) solve every wavenumber (and every
# vertical level) of a variable on the same few radial splines. A child patch whose border is
# pinned by its parent (R3X) keeps each wavenumber's border trio in the wavenumber registry,
# and `gridTransform!` / `evaluate_unstructured` / `evaluate_grid_points` load that slot into
# the spline before each solve. `regularGridTransform` did not: every wavenumber was solved
# with whatever `ahat` the shared spline last held, so the regular-grid output of a coupled
# child was wrong within a few cells of its border (k ≥ 1 amplitude ~0 at the border radius;
# k = 0, and the RLZ/RLR/SLZ/SLR levels, only by luck of the last slot touched).
#
# The checks: at and near each pinned border, the regular-grid output equals the native
# evaluation of the same spectral data (evaluate_unstructured for values, evaluate_grid_points
# for every derivative slot on RL/RLR) to rounding, wavenumber by wavenumber; it does not
# depend on what the shared splines were left holding; and the border's wavenumber amplitudes
# match the analytic field to spline accuracy.

using Springsteel
using Random
using Test

const _RB_SS = Springsteel
const _RB_CB = Springsteel.CubicBSpline

_rb_f2(r, l)    = exp(-r / 3) * (1 + 0.5cos(l) + 0.3sin(2l) + 0.2cos(3l))
_rb_f3(r, l, z) = _rb_f2(r, l) * (1 + z + cos(3z))
# analytic wavenumber amplitudes of _rb_f2 (cos k λ, sin k λ) for k = 0..3
_rb_amps(r) = exp(-r / 3) .* (1.0, 0.5, 0.0, 0.2), exp(-r / 3) .* (0.0, 0.0, 0.3, 0.0)

function _rb_axis!(cfg, geom, vars)
    if geom in ("RLR", "SLR")
        cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:num_cells_k] = 6
    elseif geom in ("RLZ", "SLZ")
        cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:kDim] = 8
        cfg[:BCB] = Dict(k => Chebyshev.R0 for k in keys(vars))
        cfg[:BCT] = Dict(k => Chebyshev.R0 for k in keys(vars))
    end
    return cfg
end

# :chain — 2 patches, the inner (finer) child pinned on its RIGHT border.
# :embedded — a child inside its parent, pinned on BOTH borders (patchOffsetL > 0).
function _rb_multigrid(geom, topo; cap = 0, nv = 1)
    vars = nv == 1 ? Dict("u" => 1) : Dict("u" => 1, "w" => 2)
    sph = geom[1] == 'S'
    cfg = topo === :chain ?
        Dict{Symbol,Any}(:topology => :chain, :geometry => geom, :cells => 8,
            :boundaries => sph ? [0.0, 0.4, 1.2] : [0.0, 1.0, 3.0]) :
        Dict{Symbol,Any}(:topology => :embedded, :geometry => geom, :cells => [10, 8],
            :domains => sph ? [(0.0, 2.0), (0.4, 1.2)] : [(0.0, 10.0), (2.0, 6.0)])
    cfg[:vars] = vars
    cfg[:BCL] = Dict(k => NaturalBC() for k in keys(vars))
    cfg[:BCR] = Dict(k => NaturalBC() for k in keys(vars))
    cap > 0 && (cfg[:max_ring_points] = cap)
    mg = createMultiGrid(_rb_axis!(cfg, geom, vars))
    for p in mg.mpg.patches
        pts = getGridpoints(p)
        for v in 1:nv, i in 1:size(pts, 1)
            p.physical[i, v, 1] = v * (size(pts, 2) == 3 ?
                _rb_f3(pts[i, 1], pts[i, 2], pts[i, 3]) : _rb_f2(pts[i, 1], pts[i, 2]))
        end
    end
    spectralTransform!(mg)
    multiGridTransform!(mg)
    return mg
end

# Overwrite the shared splines' working state: what another variable, level, wavenumber or
# evaluation left behind. The registry is not touched.
function _rb_dirty!(g, rng)
    for sp in g.ibasis.data
        sp.ahat .= randn(rng, length(sp.ahat))
        sp.b .= randn(rng, length(sp.b))
        sp.a .= randn(rng, length(sp.a))
    end
    for sp in g.ibasis.wn
        sp.ahat .= randn(rng, length(sp.ahat))
    end
end

# Radii at, half a cell from, and two cells from a pinned border.
function _rb_radii(g, side)
    gp = g.params
    dx = (gp.iMax - gp.iMin) / gp.num_cells
    return side === :left ? [gp.iMin, gp.iMin + 0.5dx, gp.iMin + 2dx] :
                            [gp.iMax - 2dx, gp.iMax - 0.5dx, gp.iMax]
end

const _RB_LAM = [2π * (j - 1) / 12 for j in 1:12]   # exact for |k| ≤ 5
const _RB_Z   = [0.3, 1.1]

# Wavenumber-k cos / sin amplitudes of 12 equally spaced azimuths
_rb_ck(x, k) = (k == 0 ? 1 : 2) * sum(x .* cos.(k .* _RB_LAM)) / length(_RB_LAM)
_rb_sk(x, k) = 2 * sum(x .* sin.(k .* _RB_LAM)) / length(_RB_LAM)

function _rb_check_patch(g, side, geom; rng = MersenneTwister(11))
    rr = _rb_radii(g, side)
    nv = length(g.params.vars)
    flat = geom in ("RL", "SL")
    Q = flat ? regularGridTransform(g, rr, _RB_LAM) : regularGridTransform(g, rr, _RB_LAM, _RB_Z)
    q = flat ? [(r, l) for r in rr for l in _RB_LAM] :
               [(r, l, z) for r in rr for l in _RB_LAM for z in _RB_Z]   # rows as Q
    P = flat ? [first.(q) last.(q)] : [getindex.(q, 1) getindex.(q, 2) getindex.(q, 3)]
    U = _RB_SS.evaluate_unstructured(g, P)
    nz = flat ? 1 : length(_RB_Z)

    # values: the same spectral data read two ways agree to rounding
    @test maximum(abs.(Q[:, :, 1] .- U)) <= 1e-12 * maximum(abs, U)

    # every derivative slot against the native column evaluation (RL, RLR)
    if geom == "RL"
        E = _RB_SS.evaluate_grid_points(g, P)
        for s in 1:5
            @test maximum(abs.(Q[:, :, s] .- E[:, :, s])) <= 1e-11 * max(1.0, maximum(abs, E[:, :, s]))
        end
    elseif geom == "RLR"
        cols = [(r, l) for r in rr for l in _RB_LAM]
        E = _RB_SS.evaluate_grid_points(g, [first.(cols) last.(cols)], _RB_Z)
        for s in 1:7
            @test maximum(abs.(Q[:, :, s] .- E[:, :, s])) <= 1e-11 * max(1.0, maximum(abs, E[:, :, s]))
        end
    end

    # wavenumber by wavenumber at every radius (k = 0 and k ≥ 1 separately)
    for v in 1:nv, (ir, r) in enumerate(rr), iz in 1:nz
        rows = [((ir - 1) * length(_RB_LAM) + (j - 1)) * nz + iz for j in 1:length(_RB_LAM)]
        xq = Q[rows, v, 1]; xu = U[rows, v]
        scale = maximum(abs, xu)
        for k in 0:3
            @test abs(_rb_ck(xq, k) - _rb_ck(xu, k)) <= 1e-12 * scale
            @test abs(_rb_sk(xq, k) - _rb_sk(xu, k)) <= 1e-12 * scale
        end
    end

    # analytic border amplitudes (RL/SL: the field is _rb_f2 itself), to spline accuracy:
    # measured worst 7.5e-3 (the embedded child's inner border, set by the coarse parent);
    # without the registry load the smallest miss was 0.10.
    if flat
        rb = side === :left ? rr[1] : rr[end]
        ib = side === :left ? 1 : length(rr)
        rows = [(ib - 1) * length(_RB_LAM) + j for j in 1:length(_RB_LAM)]
        ac, as = _rb_amps(rb)
        for k in 0:3
            @test abs(_rb_ck(Q[rows, 1, 1], k) - ac[k + 1]) <= 2e-2
            @test abs(_rb_sk(Q[rows, 1, 1], k) - as[k + 1]) <= 2e-2
        end
    end

    # independent of the shared splines' leftover state (every output slot, bitwise)
    _rb_dirty!(g, rng)
    Q2 = flat ? regularGridTransform(g, rr, _RB_LAM) : regularGridTransform(g, rr, _RB_LAM, _RB_Z)
    @test Q2 == Q
    return nothing
end

function _rb_check_multigrid(mg, geom)
    n = 0
    for itf in mg.mpg.interfaces
        g = itf.secondary
        @test _RB_SS._has_wavenumber_ahat(g)
        _rb_check_patch(g, itf.metadata.secondary_side, geom)
        n += 1
    end
    return n
end

@testset "regularGridTransform: per-wavenumber R3X border of a coupled patch" begin

    @testset "$geom $topo" for geom in ("RL", "RLZ", "RLR", "SL", "SLZ", "SLR"),
                               topo in (:chain, :embedded)
        mg = _rb_multigrid(geom, topo)
        @test _rb_check_multigrid(mg, geom) == (topo === :chain ? 1 : 2)
    end

    @testset "$geom chain, two variables" for geom in ("RL", "RLR")
        _rb_check_multigrid(_rb_multigrid(geom, :chain; nv = 2), geom)
    end

    @testset "capped rings: $geom embedded (cap 40)" for geom in ("RL", "RLZ", "RLR")
        mg = _rb_multigrid(geom, :embedded; cap = 40)
        @test any(p -> any(r -> p.jbasis.data[r, 1].params.yDim == 40, 1:p.params.iDim),
                  mg.mpg.patches)
        _rb_check_multigrid(mg, geom)
    end

    # Two single grids coupled by hand (PatchInterface + payload): a 2:1 RL nest, the child
    # [0, 150] pinned on its outer edge, the parent [144, 300] numbered globally via
    # patchOffsetL. At the child's border radius the regular-grid k = 2 amplitude was 0.
    @testset "RL 2:1 nest coupled by hand, outer border" begin
        A0(r) = 1.0 + 0.5 * exp(-((r - 120) / 40)^2)
        A2(r) = 0.3 * exp(-((r - 140) / 30)^2)
        A5(r) = 0.2 * exp(-((r - 150) / 30)^2)
        fan(r, l) = A0(r) + A2(r) * cos(2l) + A5(r) * sin(5l)
        vars = Dict("f" => 1)
        child = createGrid(SpringsteelGridParameters(geometry = "RL", iMin = 0.0, iMax = 150.0,
            num_cells = 50, BCL = Dict("f" => _RB_CB.R1T1), BCR = Dict("f" => _RB_CB.R3X),
            vars = vars))
        parent = createGrid(SpringsteelGridParameters(geometry = "RL", iMin = 144.0,
            iMax = 300.0, num_cells = 26, BCL = Dict("f" => _RB_CB.R0),
            BCR = Dict("f" => _RB_CB.R0), vars = vars, patchOffsetL = 24 * 3))
        for g in (child, parent)
            p = getGridpoints(g)
            g.physical[:, 1, 1] .= fan.(p[:, 1], p[:, 2])
            spectralTransform!(g)
        end
        gridTransform!(parent)
        iface = PatchInterface(parent, child, :left, :right, :i; is_stacked = true)
        pl = _RB_SS.compute_interface_payload(iface.metadata, parent)
        _RB_SS.apply_interface_payload!(iface.metadata, child, pl)
        gridTransform!(child)

        lam = [2π * (j - 1) / 40 for j in 1:40]
        for r in (150.0, 149.0, 147.0, 141.0, 120.0)
            rg = regularGridTransform(child, [r], lam)
            ev = _RB_SS.evaluate_grid_points(child, hcat(fill(r, 40), lam))
            for s in 1:5
                @test maximum(abs.(rg[:, 1, s] .- ev[:, 1, s])) <=
                      1e-11 * max(1.0, maximum(abs, ev[:, 1, s]))
            end
        end
        rg = regularGridTransform(child, [150.0], lam)[:, 1, 1]
        c2 = 2 * sum(rg .* cos.(2 .* lam)) / 40
        s5 = 2 * sum(rg .* sin.(5 .* lam)) / 40
        @test abs(c2 - A2(150.0)) <= 1e-3
        @test abs(s5 - A5(150.0)) <= 1e-3
    end
end
