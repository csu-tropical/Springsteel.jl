# SpringsteelProblem on a Cartesian grid with an inhomogeneous (R3X) border.
#
# 1. The workspace copied the border when the problem was built and never looked at it again:
#    `solve!` after `set_boundary_values!` or `apply_interface_payload!` used the old border.
# 2. The border of a secondary mode is held in the transforms' mode space (B-coefficients of
#    the j / k direction), the operator matrices act on A-coefficients. The solver took one for
#    the other, so on RR, RiRk and RRR the border it used was wrong from the first solve.
#
# u - 0.1 u_xx = f with u = a (1 + x² + 0.2x³) h(y) h(z/2), and the exact border trio. The
# operator has no y or z derivative, so any secondary condition that h satisfies will do.

using Springsteel
using Test

const _SB_SS = Springsteel
const _SB_CB = Springsteel.CubicBSpline
const _SB_CH = Springsteel.Chebyshev

const _SB_X = (x -> 1 + x^2 + 0.2x^3, x -> 2x + 0.6x^2, x -> 2 + 1.2x)

function _sb_grid(geom, sec)
    d(b) = Dict("default" => b)
    u(b, o) = Dict("u" => b, "f" => o)
    r0 = geom == "RZ" ? _SB_CH.R0 : _SB_CB.R0
    s = u(sec, r0)
    j = geom == "RR" ? (jMin = 0.0, jMax = 2.0, num_cells_j = 8, BCU = s, BCD = s) :
        geom == "RRR" ? (jMin = 0.0, jMax = 2.0, num_cells_j = 4, BCU = s, BCD = s) : (;)
    k = geom in ("RZ", "RiRk", "RRR") ?
        (kMin = 0.0, kMax = 2.0, kDim = (RZ = 14, RiRk = 24, RRR = 9)[Symbol(geom)], BCB = s, BCT = s) : (;)
    return createGrid(SpringsteelGridParameters(; geometry = geom, iMin = 1.0, iMax = 3.0,
        num_cells = geom == "RRR" ? 6 : 10, vars = Dict("f" => 1, "u" => 2),
        BCL = u(_SB_CB.R3X, _SB_CB.R0), BCR = u(_SB_CB.R3X, _SB_CB.R0), j..., k...))
end

# The border trio of `a * X(x) h(y) h(z/2)`. RRR has no `set_boundary_values!`: the mode space of
# its transforms is the SB projection in j and in k.
function _sb_border!(g, h, a)
    geom = g.params.geometry
    v = g.params.vars["u"]
    for (side, x) in ((:left, 1.0), (:right, 3.0))
        if geom == "R"
            set_boundary_values!(g, side, "u", (a * X(x) for X in _SB_X)...)
        elseif geom == "RRR"
            proj(sp, q) = (sp.uMish .= q.(sp.mishPoints); SBtransform!(sp); copy(sp.b))
            bj, bk = proj(g.jbasis.data[1, 1, v], h), proj(g.kbasis.data[1, 1, v], z -> h(z / 2))
            for z in eachindex(bk), l in eachindex(bj)
                _SB_CB.set_ahat_r3x!(g.ibasis.data[l, z, v],
                                     (a * X(x) * bj[l] * bk[z] for X in _SB_X)..., side)
            end
        else
            pts = geom == "RR" ? g.jbasis.data[1, v].mishPoints : g.kbasis.data[v].mishPoints
            set_boundary_values!(g, side, "u", (a * X(x) .* h.(pts) for X in _SB_X)...)
        end
    end
end

function _sb_exact(g, h, a)
    pts = getGridpoints(g)
    row(i) = pts isa AbstractVector ? (pts[i],) : Tuple(pts[i, :])
    sec(p) = (length(p) > 1 ? h(p[2]) : 1.0) * (length(p) > 2 ? h(p[3] / 2) : 1.0)
    P = [row(i) for i in 1:size(g.physical, 1)]
    return [a * _SB_X[1](p[1]) * sec(p) for p in P],
           [a * (_SB_X[1](p[1]) - 0.1 * _SB_X[3](p[1])) * sec(p) for p in P]
end

_sb_problem(g, backend = :auto) =
    SpringsteelProblem(g, (1.0 * ∂_x^0 - 0.1 * ∂_x^2) * Field(g, "u") => :f; backend = backend)

@testset "solver with an inhomogeneous border" begin
    hg(y) = exp(-0.7y) + 0.3y^2         # no condition at the walls
    hn(y) = cos(π * y / 2) + 0.5        # zero slope at 0 and 2
    hd(y) = y * (2 - y) * exp(-y)       # zero at 0 and 2

    @testset "$geom, secondary BC $name, $backend" for (geom, name, sec, h) in (
                ("R",    "none", nothing,     hg),
                ("RR",   "R0",   _SB_CB.R0,   hg), ("RR",   "R1T1", _SB_CB.R1T1, hn),
                ("RiRk", "R0",   _SB_CB.R0,   hg), ("RiRk", "R1T1", _SB_CB.R1T1, hn),
                ("RZ",   "R0",   _SB_CH.R0,   hg), ("RZ",   "R1T1", _SB_CH.R1T1, hn),
                ("RZ",   "R1T0", _SB_CH.R1T0, hd), ("RRR",  "R0",   _SB_CB.R0,   hg)),
            backend in (:dense, :sparse)
        g = _sb_grid(geom, sec)
        v = g.params.vars["u"]
        u1, f1 = _sb_exact(g, h, 1.0)
        u2, f2 = _sb_exact(g, h, 2.0)
        tol = geom in ("R", "RZ") ? 1e-6 : 3e-2       # the secondary spline fit of h

        _sb_border!(g, h, 1.0)
        g.physical[:, 1, 1] .= f1
        prob = _sb_problem(g, backend)
        solve!(prob)
        first = g.physical[:, v, 1]
        @test maximum(abs, first .- u1) < tol
        solve!(prob)
        @test g.physical[:, v, 1] == first

        # another border, after the problem was built
        _sb_border!(g, h, 2.0)
        g.physical[:, 1, 1] .= f2
        solve!(prob)
        second = g.physical[:, v, 1]
        @test maximum(abs, second .- u2) < 2tol
        fresh = _sb_problem(g, backend)
        solve!(fresh)
        @test g.physical[:, v, 1] == second
        a, b = solve(prob), solve(fresh)
        @test a.physical == b.physical == second
        @test a.coefficients == b.coefficients

        # one coefficient of one mode is enough, and the way back is exact
        sp = g.ibasis.data isa Array{<:Any,3} ? g.ibasis.data[end, end, v] : g.ibasis.data[end, v]
        keep = sp.ahat[2]
        sp.ahat[2] = keep + 0.5
        @test solve(prob).physical != second
        sp.ahat[2] = keep
        @test solve(prob).physical == second

        # the other variable's splines are not this problem's border
        w = g.ibasis.data isa Array{<:Any,3} ? g.ibasis.data[1, 1, 1] : g.ibasis.data[1, 1]
        w.ahat .= 9.0
        @test solve(prob).physical == second
    end

    # A wall value prescribed on z together with the border in x. The wall rows of the system held
    # the whole value, although the border already carries its part of it, so the solution was wrong
    # near the border (0.64 for the first case). u = w(z) + a x² q(z), with q free of wall data.
    @testset "RZ border with wall data $name, $backend" for (name, bot, top, w, q) in (
                ("value, value",  "α0" => 1.5, "α0" => 0.7,  z -> 1.5 - 0.4z,         z -> z * (2 - z)),
                ("value, zero",   "α0" => 1.5, "α0" => 0.0,  z -> 1.5 - 0.75z,        z -> z * (2 - z)),
                ("slope, value",  "α1" => 0.8, "α0" => 1.0,  z -> 0.8z - 0.6,         z -> 4 - z^2),
                ("slope, slope",  "α1" => 0.8, "α1" => -0.4, z -> 1 + 0.8z - 0.3z^2,  z -> z^2 * (3 - z)),
                ("value, free",   "α0" => 1.5, "R0" => 0,    z -> 1.5 + z^3,          z -> z * exp(-z))),
            backend in (:dense, :sparse)
        g = createGrid(SpringsteelGridParameters(; geometry = "RZ", iMin = 1.0, iMax = 3.0, num_cells = 10,
            vars = Dict("f" => 1, "u" => 2), kMin = 0.0, kMax = 2.0, kDim = 14, b_kDim = 14,
            BCL = Dict("u" => _SB_CB.R3X, "f" => _SB_CB.R0), BCR = Dict("u" => _SB_CB.R3X, "f" => _SB_CB.R0),
            BCB = Dict("u" => Dict(bot), "f" => _SB_CH.R0), BCT = Dict("u" => Dict(top), "f" => _SB_CH.R0)))
        P, z = getGridpoints(g), g.kbasis.data[2].mishPoints
        prob = _sb_problem(g, backend)       # before there is any border
        for a in (1.0, -2.0)
            for (side, x) in ((:left, 1.0), (:right, 3.0))
                set_boundary_values!(g, side, "u", w.(z) .+ a * x^2 .* q.(z), 2a * x .* q.(z), 2a .* q.(z))
            end
            u = [w(p[2]) + a * p[1]^2 * q(p[2]) for p in eachrow(P)]
            g.physical[:, 1, 1] .= u .- [0.2a * q(p[2]) for p in eachrow(P)]
            solve!(prob)
            @test maximum(abs, g.physical[:, 2, 1] .- u) < 1e-6
            @test solve(_sb_problem(g, backend)).physical == g.physical[:, 2, 1]
        end
    end

    # Inhomogeneous data on the j and k splines. The solver looked at the i-splines only, and solved
    # with the homogeneous condition: u = 0 and zero slopes at an R3X side, zero slope at an R1T1X one.
    # u = X(x) Y(y) with Y a quadratic: the transforms' third-derivative filter, which the border
    # data passes through, leaves it as it is (a cubic only where both ends are R3X).
    @testset "data on the secondary splines: $geom, $name, x $xname, $backend" for (geom, name, lo, hi) in (
                ("RR",   "R3X both",        _SB_CB.R3X,   _SB_CB.R3X),
                ("RR",   "R3X, free",       _SB_CB.R3X,   _SB_CB.R0),
                ("RR",   "R1T1X, R3X",      _SB_CB.R1T1X, _SB_CB.R3X),
                ("RiRk", "R1T1X both",      _SB_CB.R1T1X, _SB_CB.R1T1X),
                ("RiRk", "R1T1X, free",     _SB_CB.R1T1X, _SB_CB.R0),
                ("RRR",  "R3X j, R1T1X k",  _SB_CB.R3X,   _SB_CB.R1T1X)),
            (xname, xbc) in (("free", _SB_CB.R0), ("R3X", _SB_CB.R3X)), backend in (:dense, :sparse)
        geom == "RRR" && (xname, backend) != ("free", :sparse) && continue
        Y = (y -> 1 + 0.5y - 0.7y^2, y -> 0.5 - 1.4y, y -> -1.4)
        u_(b) = Dict("u" => b, "f" => _SB_CB.R0)
        sec = geom == "RR" ? (jMin = 0.0, jMax = 2.0, num_cells_j = 7, BCD = u_(lo), BCU = u_(hi)) :
              geom == "RiRk" ? (kMin = 0.0, kMax = 2.0, num_cells_k = 7, BCB = u_(lo), BCT = u_(hi)) :
              (jMin = 0.0, jMax = 2.0, num_cells_j = 4, BCD = u_(lo), BCU = u_(lo),
               kMin = 0.0, kMax = 2.0, num_cells_k = 4, BCB = u_(hi), BCT = u_(hi))
        g = createGrid(SpringsteelGridParameters(; geometry = geom, iMin = 1.0, iMax = 3.0,
            num_cells = geom == "RRR" ? 5 : 8, vars = Dict("f" => 1, "u" => 2), BCL = u_(xbc), BCR = u_(xbc), sec...))
        x = g.ibasis.data[end].mishPoints
        function data!(sp, bcs, c)            # c × Y at the ends of one spline
            for (side, bc, y) in ((:left, bcs[1], 0.0), (:right, bcs[2], 2.0))
                haskey(bc, "R3X") && _SB_CB.set_ahat_r3x!(sp, (c * d(y) for d in Y)..., side)
                haskey(bc, "X1") && _SB_CB.set_ahat_neumann!(sp, c * Y[2](y), side)
            end
        end
        function set!(a)
            X = a .* _SB_X[1].(x)
            if geom == "RR"
                foreach(r -> data!(g.jbasis.data[r, 2], (lo, hi), X[r]), eachindex(x))
            elseif geom == "RiRk"
                haskey(lo, "X1") && set_wall_derivatives!(g, :bottom, "u", X .* Y[2](0.0))
                haskey(hi, "X1") && set_wall_derivatives!(g, :top, "u", X .* Y[2](2.0))
            else
                k = g.kbasis.data[1, 1, 2]
                y = g.jbasis.data[1, 1, 2].mishPoints
                bk = SBtransform(k, Y[1].(k.mishPoints))     # the j-splines work on k-modes
                foreach(I -> data!(g.jbasis.data[I, 2], (lo, lo), X[I[1]] * bk[I[2]]), CartesianIndices((length(x), length(bk))))
                foreach(I -> data!(g.kbasis.data[I, 2], (hi, hi), X[I[1]] * Y[1](y[I[2]])), CartesianIndices((length(x), length(y))))
            end
            if xname == "R3X"
                pts = (geom == "RR" ? g.jbasis.data[1, 2] : g.kbasis.data[2]).mishPoints
                for (side, x0) in ((:left, 1.0), (:right, 3.0))
                    set_boundary_values!(g, side, "u", (a * d(x0) .* Y[1].(pts) for d in _SB_X)...)
                end
            end
            P = getGridpoints(g)
            sol = [a * _SB_X[1](p[1]) * prod(Y[1], p[2:end]) for p in eachrow(P)]
            g.physical[:, 1, 1] .= sol .- [0.1a * _SB_X[3](p[1]) * prod(Y[1], p[2:end]) for p in eachrow(P)]
            return sol
        end

        prob = _sb_problem(g, backend)           # before there is any data
        for a in (1.0, 2.0)
            u = set!(a)
            solve!(prob)
            sol = g.physical[:, 2, 1]
            @test maximum(abs, sol .- u) < 1e-8 * maximum(abs, u)
            @test solve(_sb_problem(g, backend)).physical == sol
            # and it is the field of the transforms with the same data
            g.physical[:, 2, 1] .= u
            spectralTransform!(g)
            gridTransform!(g)
            @test maximum(abs, g.physical[:, 2, 1] .- sol) < 5e-3 * maximum(abs, u)
        end
        ws = prob.workspace
        same(ws, g) = @allocated _SB_SS._refresh_border!(ws, g)
        same(ws, g)
        @test same(ws, g) == 0
    end

    # A block system has to be square, on splines: one point per cell and three conditions per
    # direction. It says that it cannot use the data, once there is any.
    @testset "block system with data on j" begin
        b(l) = Dict("u" => l, "f" => _SB_CB.R3)
        g = createGrid(SpringsteelGridParameters(geometry = "RR", iMin = 0.0, iMax = 1.0, num_cells = 6, mubar = 1,
            jMin = 0.0, jMax = 1.0, num_cells_j = 5, vars = Dict("f" => 1, "u" => 2),
            BCL = b(_SB_CB.R3), BCR = Dict("u" => _SB_CB.R0, "f" => _SB_CB.R0),
            BCD = b(_SB_CB.R3X), BCU = Dict("u" => _SB_CB.R0, "f" => _SB_CB.R0)))
        u, f = Field(g, "u"), Field(g, "f")
        prob = SpringsteelProblem(g, [1.0 * ∂_x^0 * u => 1.0, 1.0 * ∂_x^0 * f => 2.0])
        solve!(prob)                                     # zero data: the homogeneous condition
        @test all(isfinite, g.physical[:, :, 1])
        _SB_CB.set_ahat_r3x!(g.jbasis.data[2, 2], 1.0, 0.0, 0.0, :left)
        for go in (solve, solve!)
            err = try go(prob); nothing catch e; e end
            @test err isa ArgumentError && occursin("on the j or k direction", err.msg)
        end
    end

    # Wall data that no polynomial represents, converging with the spline in x.
    @testset "R1T1X slopes varying in x" begin
        errs = map((8, 16)) do nc
            g = createGrid(SpringsteelGridParameters(geometry = "RiRk", iMin = 1.0, iMax = 3.0, num_cells = nc,
                vars = Dict("f" => 1, "u" => 2), BCL = Dict("u" => _SB_CB.R1T0, "f" => _SB_CB.R0),
                BCR = Dict("u" => _SB_CB.R1T0, "f" => _SB_CB.R0), kMin = 0.0, kMax = 2.0, num_cells_k = 6,
                BCB = Dict("u" => _SB_CB.R1T1X, "f" => _SB_CB.R0), BCT = Dict("u" => _SB_CB.R1T1X, "f" => _SB_CB.R0)))
            X(x) = sin(π * (x - 1))
            x, P = g.ibasis.data[1, 2].mishPoints, getGridpoints(g)
            set_wall_derivatives!(g, :bottom, "u", X.(x))
            set_wall_derivatives!(g, :top, "u", 5 .* X.(x))
            h(z) = z + z^2
            g.physical[:, 1, 1] .= [(1 + 0.1π^2) * X(p[1]) * h(p[2]) for p in eachrow(P)]
            maximum(abs, solve(_sb_problem(g)).physical .- [X(p[1]) * h(p[2]) for p in eachrow(P)])
        end
        @test errs[1] < 2e-2
        @test errs[2] < errs[1] / 4      # second order, as with zero slopes: the collocation's own
    end

    @testset "legacy operator form" begin
        g = _sb_grid("R", nothing)
        L = assemble_from_equation(g, "u"; d0 = 1.0, d_ii = -0.1)
        u, f = _sb_exact(g, hg, 1.0)
        prob = SpringsteelProblem(g; operator = L, rhs = f, parameters = Dict{String,Any}("var" => "u"))
        _sb_border!(g, hg, 1.0)          # only after the build
        @test maximum(abs, solve(prob).physical .- u) < 1e-10
    end

    # A nested child: the parent's border arrives as a payload, in the mode space of the
    # transforms. The solver must then agree with gridTransform! at the border.
    @testset "payload on a nested child, $geom" for geom in ("R", "RR", "RiRk", "RZ")
        c(b) = Dict("u" => b, "f" => b)
        r0 = geom == "RZ" ? _SB_CH.R0 : _SB_CB.R0
        cfg = Dict{Symbol,Any}(:topology => :embedded, :geometry => geom, :cells => [16, 16],
            :domains => [(0.0, 4.0), (1.0, 3.0)], :vars => Dict("f" => 1, "u" => 2),
            :BCL => c(_SB_CB.R0), :BCR => c(_SB_CB.R0))
        geom == "RR" && merge!(cfg, Dict{Symbol,Any}(:jMin => 0.0, :jMax => 2.0, :num_cells_j => 8,
                                                     :BCU => c(r0), :BCD => c(r0)))
        geom == "RiRk" && merge!(cfg, Dict{Symbol,Any}(:kMin => 0.0, :kMax => 2.0, :num_cells_k => 8,
                                                       :BCB => c(r0), :BCT => c(r0)))
        geom == "RZ" && merge!(cfg, Dict{Symbol,Any}(:kMin => 0.0, :kMax => 2.0, :kDim => 14,
                                                     :BCB => c(r0), :BCT => c(r0)))
        mg = createMultiGrid(cfg)
        child = mg.mpg.interfaces[1].secondary
        for p in mg.mpg.patches
            u, _ = _sb_exact(p, hg, 1.0)
            p.physical[:, 2, 1] .= u
        end
        prob = _sb_problem(child)        # built before the child is coupled
        spectralTransform!(mg)
        for i in mg.mpg.interfaces
            gridTransform!(i.primary)
            apply_interface_payload!(i.metadata, child, compute_interface_payload(i.metadata, i.primary))
        end
        gridTransform!(child)
        native = child.physical[:, 2, 1]
        u, f = _sb_exact(child, hg, 1.0)
        child.physical[:, 1, 1] .= f
        s = solve(prob).physical
        tol = geom in ("R", "RZ") ? 1e-3 : 2e-2
        @test maximum(abs, native .- u) < tol
        @test maximum(abs, s .- u) < tol
    end

    @testset "an unchanged border costs a comparison" begin
        for geom in ("R", "RR", "RZ")
            g = _sb_grid(geom, geom == "R" ? nothing : geom == "RZ" ? _SB_CH.R0 : _SB_CB.R0)
            _sb_border!(g, hg, 1.0)
            ws = _sb_problem(g).workspace
            again(ws, g) = @allocated _SB_SS._refresh_border!(ws, g)
            again(ws, g)
            @test again(ws, g) == 0
        end
    end
end
