# `solve(prob).grid` is a grid like any other: its spectral coefficients are the solution's, so
# gridTransform! reproduces the solution and adds its derivatives. It used to hold the operator's
# A-coefficients, in the operator's order, where the transforms expect B-coefficients.

using Springsteel
using Springsteel.CubicBSpline
using Springsteel.Chebyshev
using Test

@testset "the grid of a solution" begin
    _g(geom, bcx, bcy; kw...) = createGrid(SpringsteelGridParameters(; geometry = geom,
        iMin = 0.0, iMax = 2.0, vars = Dict("f" => 1, "u" => 2), kw...,
        BCL = Dict("u" => bcx, "f" => CubicBSpline.R0), BCR = Dict("u" => bcx, "f" => CubicBSpline.R0), bcy...))
    sp, ch = CubicBSpline, Chebyshev
    u_(b, f) = Dict("u" => b, "f" => f)
    cases = [
        ("R",    _g("R", sp.R1T0, (;); num_cells = 8)),
        ("R, periodic", _g("R", sp.PERIODIC, (;); num_cells = 8)),
        ("RR",   _g("RR", sp.R1T0, (BCU = u_(sp.R1T1, sp.R0), BCD = u_(sp.R1T0, sp.R0)); num_cells = 6, jMin = 0.0, jMax = 1.0, num_cells_j = 5)),
        ("RZ",   _g("RZ", sp.R1T0, (BCB = u_(ch.R1T0, ch.R0), BCT = u_(ch.R1T1, ch.R0)); num_cells = 6, kMin = 0.0, kMax = 1.0, kDim = 9, b_kDim = 9)),
        ("RiRk", _g("RiRk", sp.R1T1, (BCB = u_(sp.R1T0, sp.R0), BCT = u_(sp.R1T0, sp.R0)); num_cells = 6, kMin = 0.0, kMax = 1.0, num_cells_k = 5)),
        ("RRR",  _g("RRR", sp.R1T0, (BCU = u_(sp.R1T1, sp.R0), BCD = u_(sp.R1T0, sp.R0), BCB = u_(sp.R1T0, sp.R0), BCT = u_(sp.R1T1, sp.R0));
                    num_cells = 4, jMin = 0.0, jMax = 1.0, num_cells_j = 3, kMin = 0.0, kMax = 1.0, num_cells_k = 5)),
        ("Z",    createGrid(SpringsteelGridParameters(geometry = "Z", iMin = 0.0, iMax = 2.0, iDim = 12, b_iDim = 12,
                    vars = Dict("f" => 1, "u" => 2), BCL = u_(ch.R1T0, ch.R0), BCR = u_(ch.R1T1, ch.R0)))),
        ("L",    createGrid(SpringsteelGridParameters(geometry = "L", iMin = 0.0, iMax = 2π, iDim = 13, b_iDim = 13,
                    vars = Dict("f" => 1, "u" => 2)))),
        ("RR, one point per cell", createGrid(SpringsteelGridParameters(geometry = "RR", iMin = 0.0, iMax = 2.0,
                    num_cells = 6, mubar = 1, jMin = 0.0, jMax = 1.0, num_cells_j = 5, vars = Dict("f" => 1, "u" => 2),
                    BCL = u_(sp.R3, sp.R3), BCR = u_(sp.R0, sp.R0), BCD = u_(sp.R3, sp.R3), BCU = u_(sp.R0, sp.R0)))),
    ]
    @testset "$name" for (name, g) in cases
        pts = getGridpoints(g)
        g.physical[:, 1, 1] .= [prod(sin(d + (d + 0.5) * p[d]) for d in eachindex(p)) for p in (pts isa Vector ? ([x] for x in pts) : eachrow(pts))]
        second = g.jbasis isa Springsteel.NoBasisArray ? ∂ₖ : ∂ⱼ
        L2 = ndims(pts) == 1 ? ∂ᵢ^2 : size(pts, 2) == 2 ? ∂ᵢ^2 + second^2 : ∂ᵢ^2 + ∂ⱼ^2 + ∂ₖ^2
        u, f = Field(g, "u"), Field(g, "f")
        eq = (1.0 * ∂ᵢ^0 - 0.1 * L2) * u => :f
        # a block system has to be square
        square = name in ("Z", "L", "RR, one point per cell")
        for prob in (square ? (SpringsteelProblem(g, eq), SpringsteelProblem(g, [eq, 1.0 * ∂ᵢ^0 * f => :f])) :
                              (SpringsteelProblem(g, eq),))
            sol = solve(prob)
            keep = copy(sol.grid.physical[:, :, 1])
            scale = maximum(abs, keep)
            @test scale > 0.01
            M = assemble_operator(g, [OperatorTerm(0, 0, 0, nothing)], "u")
            @test M * sol.coefficients ≈ sol.physical rtol = 1e-10
            gridTransform!(sol.grid)
            if name == "RZ"
                # More points than unknowns: the solver meets the wall rows in the least-squares
                # sense, the transform exactly. They differ by what the solver left at the wall.
                wall = maximum(abs, keep[pts[:, 2] .== 0.0, 1])
                @test wall > 0.01 * scale
                @test maximum(abs, sol.grid.physical[:, 1, 1] .- keep) < 1.01 * wall
                @test maximum(abs, sol.grid.physical[pts[:, 2] .== 0.0, 1, 1]) < 1e-12
                continue
            end
            @test maximum(abs, sol.grid.physical[:, :, 1] .- keep) < 1e-9 * scale
            # and the i-derivative is the operator's
            D = assemble_operator(g, [OperatorTerm(1, 0, 0, nothing)], "u")
            d = D * sol.coefficients
            @test maximum(abs, sol.grid.physical[:, 1, 2] .- d) < 1e-8 * maximum(abs, d)
        end
    end

    @testset "with border and wall data, $geom" for geom in ("RR", "RiRk", "RZ")
        X = CubicBSpline.R3X
        bcy = geom == "RR"   ? (BCD = u_(X, sp.R0), BCU = u_(X, sp.R0), jMin = 0.0, jMax = 1.0, num_cells_j = 5) :
              geom == "RiRk" ? (BCB = u_(sp.R1T1X, sp.R0), BCT = u_(sp.R1T1X, sp.R0), kMin = 0.0, kMax = 1.0, num_cells_k = 5) :
                               (BCB = u_(ch.R1T1, ch.R0), BCT = u_(ch.R1T1, ch.R0), kMin = 0.0, kMax = 1.0, kDim = 9, b_kDim = 9)
        g = _g(geom, X, bcy; num_cells = 6)
        q(y) = geom == "RZ" ? 2.0 : 1 + y + y^2
        y = geom == "RR" ? g.jbasis.data[1, 2].mishPoints : g.kbasis.data[2].mishPoints
        set_boundary_values!(g, :left, "u", q.(y), 0 .* y, 2 .* q.(y))
        set_boundary_values!(g, :right, "u", 5 .* q.(y), 4 .* q.(y), 2 .* q.(y))
        x = g.ibasis.data[1, 2].mishPoints
        if geom == "RR"
            for r in eachindex(x)
                CubicBSpline.set_ahat_r3x!(g.jbasis.data[r, 2], 1 + x[r]^2, 1 + x[r]^2, 2 * (1 + x[r]^2), :left)
                CubicBSpline.set_ahat_r3x!(g.jbasis.data[r, 2], 3 * (1 + x[r]^2), 3 * (1 + x[r]^2), 2 * (1 + x[r]^2), :right)
            end
        elseif geom == "RiRk"
            set_wall_derivatives!(g, :bottom, "u", 1 .+ x .^ 2)
            set_wall_derivatives!(g, :top, "u", 3 .* (1 .+ x .^ 2))
        end
        U = [(1 + p[1]^2) * q(p[2]) for p in eachrow(getGridpoints(g))]
        g.physical[:, 1, 1] .= U .- [0.2 * q(p[2]) for p in eachrow(getGridpoints(g))]
        sol = solve(SpringsteelProblem(g, (1.0 * ∂ᵢ^0 - 0.1 * ∂ᵢ^2) * Field(g, "u") => :f))
        @test sol.physical ≈ U rtol = 1e-7
        gridTransform!(sol.grid)
        @test sol.grid.physical[:, 1, 1] ≈ U rtol = 1e-7
    end
end
