# RiRk off-mish evaluators against the native transform.
#
# `gridTransform!` on a RiRk grid fits every leg with `SAtransform_bounded!` where a positivity
# bound is installed (the i-leg on every derivative pass, the k-leg on the value pass), and
# installs each column's R1T1X wall derivative into the shared k-spline's `ahat` before that
# column's solve. The off-mish evaluators -- `regularGridTransform`, `evaluate_grid_ipoints`
# (the two-way-nesting feedback primitive) and `evaluate_unstructured` -- must define the same
# field: evaluated AT the mish points they must reproduce `grid.physical`, every slot.
#
# Positivity: covered here and fixed. R1T1X: the off-mish evaluators use whatever `ahat` the
# shared k-spline was left holding by the last column's last derivative pass; recorded as
# broken until the extension of the per-column wall data off the mish is decided.

using Springsteel
using Test

const _RN_CB = Springsteel.CubicBSpline

function _rn_shaft_grid(pos)
    vars = Dict("q" => 1, "u" => 2)
    gp = SpringsteelGridParameters(geometry = "RiRk",
        iMin = 0.0, iMax = 30.0e3, num_cells = 30, mubar = 3,
        kMin = 0.0, kMax = 10.0e3, num_cells_k = 20, kDim = 60,
        BCL = Dict("default" => _RN_CB.R0), BCR = Dict("default" => _RN_CB.R0),
        BCB = Dict("default" => _RN_CB.R0), BCT = Dict("default" => _RN_CB.R0),
        vars = vars, positivity = pos)
    g = createGrid(gp)
    kD = gp.kDim
    for i in 1:gp.iDim, k in 1:kD
        z = g.kbasis.data[1].mishPoints[k]
        x = g.ibasis.data[1, 1].mishPoints[i]
        val = exp(-((z - 1500.0) / 400.0)^2)^4 * exp(-((x - 15000.0) / 800.0)^2)^4
        g.physical[(i - 1) * kD + k, 1, 1] = val
        g.physical[(i - 1) * kD + k, 2, 1] = val
    end
    spectralTransform!(g)
    gridTransform!(g)
    return g
end

_rn_mish(g) = ([g.ibasis.data[1, 1].mishPoints[i] for i in 1:g.params.iDim],
               [g.kbasis.data[1].mishPoints[k] for k in 1:g.params.kDim])

_rn_relerr(A, B, v, s) = maximum(abs.(A[:, v, s] .- B[:, v, s])) / max(maximum(abs, B[:, v, s]), 1e-300)

@testset "RiRk off-mish evaluators reproduce the native transform" begin

    @testset "positivity: $label" for (label, pos) in (
            ("none",    Dict{String,Dict{Symbol,Float64}}()),
            ("k only",  Dict("q" => Dict(:k => 0.0))),
            ("i and k", Dict("q" => Dict(:i => 0.0, :k => 0.0))))
        g = _rn_shaft_grid(pos)
        xr, zm = _rn_mish(g)
        nat = copy(g.physical)
        reg = regularGridTransform(g, xr, zm)
        ipt = evaluate_grid_ipoints(g, xr)
        for v in 1:2, s in 1:5
            @test _rn_relerr(reg, nat, v, s) < 1e-12
            @test _rn_relerr(ipt, nat, v, s) < 1e-12
        end
        # The bounded slot comes back non-negative off the mish too (RULE 1 of the design).
        if label != "none"
            @test minimum(reg[:, 1, 1]) >= 0.0
            xs = collect(range(0.0, 30.0e3; length = 121)); zs = collect(range(0.0, 10.0e3; length = 81))
            @test minimum(regularGridTransform(g, xs, zs)[:, 1, 1]) >= 0.0
        end
        # The unbounded control is untouched by the bound on `q`.
        @test minimum(reg[:, 2, 1]) < 0.0
        # The evaluators read grid.spectral only: the native state is not disturbed.
        @test g.physical == nat
    end

    @testset "evaluate_unstructured: every variable, bounded or not" begin
        g = _rn_shaft_grid(Dict("q" => Dict(:i => 0.0, :k => 0.0)))
        pts = getGridpoints(g)
        nat = g.physical
        # one variable at a time and both at once (the k scratch used to be indexed
        # [1, v] on the 1-D k-basis array, a BoundsError for any v > 1)
        for (names, vs) in ((["q"], [1]), (["u"], [2]), (["q", "u"], [1, 2]))
            out = evaluate_unstructured(g, pts; vars = names)
            for v in vs
                @test maximum(abs.(out[:, v] .- nat[:, v, 1])) /
                      maximum(abs, nat[:, v, 1]) < 1e-12
            end
        end
    end

    @testset "R1T1X wall data off the mish (defect recorded, fix pending)" begin
        xbc = Dict("p" => _RN_CB.R1T1X, "q" => NeumannBC())
        nbc = Dict("p" => NeumannBC(), "q" => NeumannBC())
        gp = SpringsteelGridParameters(geometry = "RiRk", iMin = 0.0, iMax = 1.0, num_cells = 8,
            kMin = 0.0, kMax = 2.0, num_cells_k = 16,
            BCL = nbc, BCR = nbc, BCB = xbc, BCT = xbc, vars = Dict("p" => 1, "q" => 2))
        g = createGrid(gp)
        pts = getGridpoints(g); kDim = g.params.kDim; iDim = g.params.iDim
        F(x, z)  = (1 + x) * (exp(-2z) + 0.3z^2)
        Fz(x, z) = (1 + x) * (-2exp(-2z) + 0.6z)
        for n in 1:size(pts, 1), v in 1:2
            g.physical[n, v, 1] = F(pts[n, 1], pts[n, 2])
        end
        xr = [pts[(r - 1) * kDim + 1, 1] for r in 1:iDim]
        set_wall_derivatives!(g, :bottom, "p", [Fz(x, 0.0) for x in xr])
        set_wall_derivatives!(g, :top,    "p", [Fz(x, 2.0) for x in xr])
        spectralTransform!(g); gridTransform!(g)
        nat = copy(g.physical)
        zm = [pts[k, 2] for k in 1:kDim]
        reg = regularGridTransform(g, xr, zm)
        # The Neumann variable is exact; the R1T1X one is not (stale shared `ahat`).
        for s in 1:5
            @test _rn_relerr(reg, nat, 2, s) < 1e-12
            @test_broken _rn_relerr(reg, nat, 1, s) < 1e-12
        end
    end
end
