# `set_boundary_values!` on the 2-D tensor grids (RR, RiRk, RZ) pins the i-border of every
# secondary-direction mode. The forward transform stores, per mode, the secondary
# direction's B-coefficients (SBtransform / CBtransform output): `gridTransform!` feeds the
# i-evaluated values back into the secondary basis as `b` before its SA / CA step. The border
# trio must therefore be expressed in that same B space. Up to v1.5.0 the three methods used
# the A-coefficients (SA / CA output) instead, which differ from `b` for every spline basis and
# for every non-R0/R0 Chebyshev column, so the pinned border carried the wrong profile.
#
# Each case pins the right border of an analytic field u(x, y) = (1 + x²) h(y) with its exact
# border profile and border x-derivatives, and checks the native field against the analytic one.

using Springsteel
using Test

const _SBV_CB = Springsteel.CubicBSpline
const _SBV_CH = Springsteel.Chebyshev

_sbv_err(g, F) = (pts = getGridpoints(g);
    maximum(abs(g.physical[m, 1, 1] - F(pts[m, 1], pts[m, 2])) for m in 1:size(pts, 1)))

@testset "set_boundary_values! pins the border in the mode space of the transform" begin
    hg(y) = exp(-2y) + 0.3y^2          # generic secondary profile (R0, R1T1X walls)
    hn(y) = cos(π * y / 2) + 0.5        # zero slope at y = 0, 2 (Neumann walls)

    @testset "$geom, secondary BC $bcname" for (geom, bcname, sec) in (
            ("RR",   "R0",      _SBV_CB.R0),
            ("RR",   "Neumann", NeumannBC()),
            ("RiRk", "R0",      _SBV_CB.R0),
            ("RiRk", "Neumann", NeumannBC()),
            ("RiRk", "R1T1X",   _SBV_CB.R1T1X),
            ("RZ",   "R0",      _SBV_CH.R0),
            ("RZ",   "R1T1",    _SBV_CH.R1T1))
        neu = bcname in ("Neumann", "R1T1")
        h = neu ? hn : hg
        F = (x, y) -> (1 + x^2) * h(y)
        kw = geom == "RR" ? (jMin = 0.0, jMax = 2.0, num_cells_j = 16,
                             BCU = Dict("u" => sec), BCD = Dict("u" => sec)) :
             geom == "RiRk" ? (kMin = 0.0, kMax = 2.0, num_cells_k = 16,
                               BCB = Dict("u" => sec), BCT = Dict("u" => sec)) :
                              (kMin = 0.0, kMax = 2.0, kDim = 24,
                               BCB = Dict("u" => sec), BCT = Dict("u" => sec))
        gp = SpringsteelGridParameters(; geometry = geom, iMin = 0.0, iMax = 1.0, num_cells = 10,
            BCL = Dict("u" => NeumannBC()), BCR = Dict("u" => _SBV_CB.R3X),
            vars = Dict("u" => 1), kw...)
        g = createGrid(gp)
        pts = getGridpoints(g)
        g.physical[:, 1, 1] .= F.(pts[:, 1], pts[:, 2])
        ny = geom == "RR" ? g.params.jDim : g.params.kDim
        ys = pts[1:ny, 2]
        set_boundary_values!(g, :right, "u", F.(1.0, ys), 2.0 .* h.(ys), 2.0 .* h.(ys))
        if geom == "RiRk" && bcname == "R1T1X"
            xr = unique(pts[:, 1])
            hz0 = -2.0; hz2 = -2exp(-4.0) + 1.2
            set_wall_derivatives!(g, :bottom, "u", (1 .+ xr .^ 2) .* hz0)
            set_wall_derivatives!(g, :top,    "u", (1 .+ xr .^ 2) .* hz2)
        end
        spectralTransform!(g); gridTransform!(g)
        err = _sbv_err(g, F)
        # the same field with a free (R0) right border: the representation error to match
        gp0 = SpringsteelGridParameters(; geometry = geom, iMin = 0.0, iMax = 1.0, num_cells = 10,
            BCL = Dict("u" => NeumannBC()), BCR = Dict("u" => _SBV_CB.R0),
            vars = Dict("u" => 1), kw...)
        g0 = createGrid(gp0)
        g0.physical[:, 1, 1] .= F.(pts[:, 1], pts[:, 2])
        if geom == "RiRk" && bcname == "R1T1X"
            xr = unique(pts[:, 1])
            set_wall_derivatives!(g0, :bottom, "u", (1 .+ xr .^ 2) .* -2.0)
            set_wall_derivatives!(g0, :top,    "u", (1 .+ xr .^ 2) .* (-2exp(-4.0) + 1.2))
        end
        spectralTransform!(g0); gridTransform!(g0)
        err0 = _sbv_err(g0, F)
        @test err < 2.0 * err0 + 1e-10
        # at the pinned border the value is the prescribed profile (to representation accuracy)
        reg = geom == "RR" ? regularGridTransform(g, [1.0], ys) : regularGridTransform(g, [1.0], ys)
        @test maximum(abs.(reg[:, 1, 1] .- F.(1.0, ys))) < 2.0 * err0 + 1e-10
    end
end
