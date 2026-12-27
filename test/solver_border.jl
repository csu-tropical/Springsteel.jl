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
