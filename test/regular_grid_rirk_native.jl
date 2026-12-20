# RiRk off-mish evaluators against the native transform.
#
# `gridTransform!` on a RiRk grid fits every leg with `SAtransform_bounded!` where a positivity
# bound is installed (the i-leg on every derivative pass, the k-leg on the value pass), and
# installs each column's R1T1X wall derivative into the shared k-spline's `ahat` before that
# column's solve. The off-mish evaluators -- `regularGridTransform`, `evaluate_grid_ipoints`
# (the two-way-nesting feedback primitive) and `evaluate_unstructured` -- must define the same
# field: evaluated AT the mish points they must reproduce `grid.physical`, every slot.
#
# Positivity and R1T1X are both covered here; off the mish the R1T1X wall data is the stored
# per-column data interpolated in x (see the R1T1X testset).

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

    # R1T1X: `gridTransform!` installs column r's stored wall derivative wall_du[r, v, side,
    # dr+1] into the shared k-spline's `ahat` before that column's solve, so the native field is
    #     f(x_r, z) = f_hom(x_r, z) + g_B(x_r) H_B(z) + g_T(x_r) H_T(z)
    # (H_s the k-profile of a unit wall derivative; levels 2, 3 of wall_du stand in for g in
    # the ∂x and ∂²x passes). Off the mish every evaluator installs the stored levels
    # interpolated in x (4-point Lagrange through the i-mish points): exact at the mish
    # columns, O(DX⁴) between them, and independent of what the shared spline held before.
    @testset "R1T1X wall data off the mish" begin
        F(x, z)  = (1 + x) * (exp(-2z) + 0.3z^2)
        Fz(x, z) = (1 + x) * (-2exp(-2z) + 0.6z)
        function r1t1x_grid(nc_i, nc_k; ibc = NeumannBC(), period = false)
            xbc = Dict("p" => _RN_CB.R1T1X, "q" => NeumannBC(), "w" => _RN_CB.R1T1X)
            tbc = Dict("p" => _RN_CB.R1T1X, "q" => NeumannBC(), "w" => NeumannBC())
            ib = Dict("default" => ibc)
            gp = SpringsteelGridParameters(geometry = "RiRk", iMin = 0.0, iMax = 1.0, num_cells = nc_i,
                kMin = 0.0, kMax = 2.0, num_cells_k = nc_k,
                BCL = ib, BCR = ib, BCB = xbc, BCT = tbc, vars = Dict("p" => 1, "q" => 2, "w" => 3))
            return createGrid(gp)
        end
        function fill!(g, f, fz)
            pts = getGridpoints(g); kDim = g.params.kDim; iDim = g.params.iDim
            for n in 1:size(pts, 1), v in 1:3
                g.physical[n, v, 1] = f(pts[n, 1], pts[n, 2])
            end
            xr = [pts[(r - 1) * kDim + 1, 1] for r in 1:iDim]
            set_wall_derivatives!(g, :bottom, "p", [fz(x, 0.0) for x in xr])
            set_wall_derivatives!(g, :top,    "p", [fz(x, 2.0) for x in xr])
            set_wall_derivatives!(g, :bottom, "w", [0.5 * fz(x, 0.0) for x in xr])
            spectralTransform!(g); gridTransform!(g)
            return xr, [pts[k, 2] for k in 1:kDim]
        end

        @testset "every evaluator reproduces the native field at the mish" begin
            g = r1t1x_grid(8, 16)
            xr, zm = fill!(g, F, Fz)
            nat = copy(g.physical)
            reg = regularGridTransform(g, xr, zm)
            ipt = evaluate_grid_ipoints(g, xr)
            uns = evaluate_unstructured(g, getGridpoints(g))
            for v in 1:3, s in 1:5
                @test _rn_relerr(reg, nat, v, s) < 1e-12
                @test _rn_relerr(ipt, nat, v, s) < 1e-12
            end
            for v in 1:3
                @test maximum(abs.(uns[:, v] .- nat[:, v, 1])) / maximum(abs, nat[:, v, 1]) < 1e-12
            end
            # the prescribed wall derivative is attained at every column, both walls
            walls = regularGridTransform(g, xr, [0.0, 2.0])
            @test maximum(abs.(walls[1:2:end, 1, 4] .- g.kbasis.wall_du[:, 1, 1, 1])) < 1e-12
            @test maximum(abs.(walls[2:2:end, 1, 4] .- g.kbasis.wall_du[:, 1, 2, 1])) < 1e-12
            @test maximum(abs.(walls[1:2:end, 3, 4] .- g.kbasis.wall_du[:, 3, 1, 1])) < 1e-12
            @test g.physical == nat
        end

        @testset "the output does not depend on the shared spline's history" begin
            g = r1t1x_grid(8, 16)
            fill!(g, F, Fz)
            xs = collect(range(0.0, 1.0; length = 23)); zs = collect(range(0.0, 2.0; length = 31))
            pts = hcat(repeat(xs; inner = 31), repeat(zs; outer = 23))
            g2 = r1t1x_grid(8, 16)
            fill!(g2, F, Fz)
            # g2's shared k-splines hold the last column's wall ahat from gridTransform!;
            # reset g's, then poison the wall entries, and evaluate in a different order
            for v in 1:3
                g.kbasis.data[v].ahat .= 0.0
            end
            r_fresh = regularGridTransform(g, xs, zs)
            u_fresh = evaluate_unstructured(g, pts)
            i_fresh = evaluate_grid_ipoints(g, xs)
            _RN_CB.set_ahat_neumann!(g.kbasis.data[1], 1.0e3, :left)
            _RN_CB.set_ahat_neumann!(g.kbasis.data[1], -1.0e3, :right)
            _RN_CB.set_ahat_neumann!(g.kbasis.data[3], 1.0e3, :left)
            @test regularGridTransform(g, xs, zs) == r_fresh
            @test evaluate_unstructured(g, pts) == u_fresh
            @test evaluate_grid_ipoints(g, xs) == i_fresh
            gridTransform!(g)
            @test regularGridTransform(g, xs, zs) == r_fresh
            @test regularGridTransform(g2, xs, zs) == r_fresh
            # the three evaluators define the same off-mish field
            @test maximum(abs.(u_fresh[:, 1] .- r_fresh[:, 1, 1])) < 1e-12 * maximum(abs, r_fresh[:, 1, 1])
            ipt_on_z = evaluate_grid_ipoints(g, xs)
            r_on_mish_z = regularGridTransform(g, xs, [getGridpoints(g)[k, 2] for k in 1:g.params.kDim])
            for v in 1:3, s in 1:5
                @test _rn_relerr(ipt_on_z, r_on_mish_z, v, s) < 1e-12
            end
        end

        @testset "off the mish: as accurate as the native field, converging" begin
            # Analytic field with a nonzero wall derivative varying in x; the off-mish error
            # (between the columns, z ≤ 0.5 near the bottom wall) is compared with the native
            # representation error at the mish of the same grid, under i and k refinement.
            S(x)  = exp(0.7x) + 0.2sin(5x)
            Sx(x) = 0.7exp(0.7x) + cos(5x)
            H(z)  = exp(-1.5z) + 0.2z;  Hz(z) = -1.5exp(-1.5z) + 0.2
            G(x, z) = S(x) * H(z)
            xs = collect(range(0.013, 0.987; length = 41)); zs = collect(range(0.0, 0.5; length = 11))
            exact = (G, (x, z) -> Sx(x) * H(z), nothing, (x, z) -> S(x) * Hz(z))
            errs = Dict{Int,Vector{Float64}}(); walls = Dict{Int,Float64}()
            for n in (8, 16, 32)
                g = r1t1x_grid(n, 2n; ibc = _RN_CB.R0)
                pts = getGridpoints(g); kDim = g.params.kDim
                for m in 1:size(pts, 1), v in 1:3
                    g.physical[m, v, 1] = G(pts[m, 1], pts[m, 2])
                end
                xr = [pts[(r - 1) * kDim + 1, 1] for r in 1:g.params.iDim]
                set_wall_derivatives!(g, :bottom, "p", S.(xr) .* Hz(0.0))
                set_wall_derivatives!(g, :top,    "p", S.(xr) .* Hz(2.0))
                set_wall_derivatives!(g, :bottom, "w", S.(xr) .* Hz(0.0))
                spectralTransform!(g); gridTransform!(g)
                reg = regularGridTransform(g, xs, zs)
                errs[n] = Float64[]
                for s in (1, 2, 4)
                    off = maximum(abs.(reg[:, 1, s] .- [exact[s](x, z) for x in xs for z in zs]))
                    nat = maximum(abs.(g.physical[:, 1, s] .-
                                       [exact[s](pts[m, 1], pts[m, 2]) for m in 1:size(pts, 1)]))
                    # off the mish no worse than the native field at the mish
                    @test off < 1.5 * nat
                    push!(errs[n], off)
                end
                # at z = 0 the k-derivative IS the interpolated wall data
                walls[n] = maximum(abs.(reg[1:11:end, 1, 4] .- S.(xs) .* Hz(0.0)))
            end
            for s in 1:3
                @test errs[16][s] < errs[8][s] / 3
                @test errs[32][s] < errs[16][s] / 3
            end
            @test walls[16] < walls[8] / 10        # 4-point Lagrange: O(DX⁴)
            @test walls[32] < walls[16] / 10
            @test walls[32] < 1e-7
        end

        @testset "R1T1X together with a pinned R3X i-border" begin
            # A nested child: p pinned on its right i-border (R3X) and on R1T1X at the
            # ground. The border trio of each k-mode is the k-projection (SB) of the
            # border profiles u, ∂u/∂x, ∂²u/∂x² (see the comment in the PR: the
            # `set_boundary_values!(::RiRk_Grid, ...)` helper is not used here).
            vars = Dict("p" => 1)
            gp = SpringsteelGridParameters(geometry = "RiRk", iMin = 0.0, iMax = 1.0, num_cells = 10,
                kMin = 0.0, kMax = 2.0, num_cells_k = 16,
                BCL = Dict("p" => NeumannBC()), BCR = Dict("p" => _RN_CB.R3X),
                BCB = Dict("p" => _RN_CB.R1T1X), BCT = Dict("p" => NeumannBC()), vars = vars)
            g = createGrid(gp)
            pts = getGridpoints(g); kDim = g.params.kDim
            F3(x, z)  = (1 + x^2) * (exp(-2z) + 0.3z^2)
            F3z(x, z) = (1 + x^2) * (-2exp(-2z) + 0.6z)
            for m in 1:size(pts, 1)
                g.physical[m, 1, 1] = F3(pts[m, 1], pts[m, 2])
            end
            zm = [pts[k, 2] for k in 1:kDim]
            kspl = g.kbasis.data[1]; b_kDim = size(g.ibasis.data, 1)
            trio = zeros(3, b_kDim)
            for (j, u) in enumerate((F3.(1.0, zm), 2.0 .* F3.(1.0, zm) ./ 2.0, 2.0 .* F3.(1.0, zm) ./ 2.0))
                kspl.uMish .= u
                _RN_CB.SBtransform!(kspl)
                trio[j, :] .= kspl.b[1:b_kDim]
            end
            for k in 1:b_kDim
                _RN_CB.set_ahat_r3x!(g.ibasis.data[k, 1], trio[1, k], trio[2, k], trio[3, k], :right)
            end
            xr = [pts[(r - 1) * kDim + 1, 1] for r in 1:g.params.iDim]
            set_wall_derivatives!(g, :bottom, "p", F3z.(xr, 0.0))
            spectralTransform!(g); gridTransform!(g)
            nat = copy(g.physical)
            reg = regularGridTransform(g, xr, zm)
            ipt = evaluate_grid_ipoints(g, xr)
            for s in 1:5
                @test _rn_relerr(reg, nat, 1, s) < 1e-12
                @test _rn_relerr(ipt, nat, 1, s) < 1e-12
            end
            # off the mish, up to the pinned border: no worse than the native field
            nat_err = maximum(abs.(nat[:, 1, 1] .- [F3(pts[m, 1], pts[m, 2]) for m in 1:size(pts, 1)]))
            xs = collect(range(0.0, 1.0; length = 21))
            reg2 = regularGridTransform(g, xs, [0.0, 0.1])
            @test maximum(abs.(reg2[:, 1, 1] .- [F3(x, z) for x in xs for z in (0.0, 0.1)])) < 1.5 * nat_err
            @test maximum(abs.(reg2[1:2:end, 1, 4] .- F3z.(xs, 0.0))) < 1e-3
            @test evaluate_grid_ipoints(g, xs) ≈ regularGridTransform(g, xs, zm) rtol = 1e-12
        end

        @testset "periodic i-direction: the wall data wraps" begin
            P(x, z)  = (2 + cos(2π * x)) * (exp(-2z) + 0.3z^2)
            Pz(x, z) = (2 + cos(2π * x)) * (-2exp(-2z) + 0.6z)
            g = r1t1x_grid(12, 16; ibc = _RN_CB.PERIODIC)
            xr, zm = fill!(g, P, Pz)
            nat = copy(g.physical)
            reg = regularGridTransform(g, xr, zm)
            for v in 1:3, s in 1:5
                @test _rn_relerr(reg, nat, v, s) < 1e-12
            end
            # across the seam (beyond the last mish column and before the first)
            xs = [0.0, 0.5 * xr[1], 0.5 * (xr[end] + 1.0), 1.0]
            reg2 = regularGridTransform(g, xs, [0.0])
            @test maximum(abs.(reg2[:, 1, 4] .- Pz.(xs, 0.0))) < 2e-3
            @test abs(reg2[1, 1, 4] - reg2[4, 1, 4]) < 1e-12
        end
    end

    @testset "interpolate_to_grid: RiRk -> RiRk" begin
        # Used to throw a MethodError (the same-geometry 2-D (i, k) path assumed a Chebyshev k).
        F(x, z) = (1 + x) * (exp(-2z) + 0.3z^2)
        mk(n, imax) = createGrid(SpringsteelGridParameters(geometry = "RiRk", iMin = 0.0, iMax = imax,
            num_cells = n, kMin = 0.0, kMax = 2.0, num_cells_k = 2n,
            BCL = Dict("default" => _RN_CB.R0), BCR = Dict("default" => _RN_CB.R0),
            BCB = Dict("default" => _RN_CB.R0), BCT = Dict("default" => _RN_CB.R0),
            vars = Dict("u" => 1, "v" => 2)))
        s = mk(12, 1.0)
        ps = getGridpoints(s)
        s.physical[:, 1, 1] .= F.(ps[:, 1], ps[:, 2]); s.physical[:, 2, 1] .= 2.0
        spectralTransform!(s)
        t = mk(9, 1.0)
        pt = getGridpoints(t)
        r = interpolate_to_grid(s, t)
        @test r == evaluate_unstructured(s, pt)
        @test maximum(abs.(r[:, 1] .- F.(pt[:, 1], pt[:, 2]))) < 1e-3
        @test maximum(abs.(r[:, 2] .- 2.0)) < 1e-12
        interpolate_to_grid!(s, t)
        @test t.physical[:, :, 1] == r
        # a target reaching past the source: out_of_bounds handling as elsewhere
        t2 = mk(9, 1.5)
        r2 = interpolate_to_grid(s, t2)
        outside = getGridpoints(t2)[:, 1] .> 1.0 + 1e-12
        @test all(isnan, r2[outside, 1]) && !any(isnan, r2[.!outside, 1])
    end
end
