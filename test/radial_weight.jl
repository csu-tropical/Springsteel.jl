# The radially weighted (cylindrical-metric) Galerkin transform: `SplineParameters(weight =
# :radial)` and `SpringsteelGridParameters(i_weight = :radial)`.
#
# The SA/SB transform is the regularised least-squares fit
#     min  Σ_g W_g w(x_g) (u(x_g) − f_g)² + ε_q ∫ w(x) (u''')² dx
# over the BC-constrained cubic B-spline space S_Γ, with w ≡ 1 (the default) or w = x (`:radial`,
# x read as a radius). Its normal equations say Σ_g W_g w_g ψ_g (u_g − f_g) = −ε_q ∫ w ψ''' u'''
# for every ψ ∈ S_Γ, so with ψ = 1 (in S_Γ under R0, R1T1, R1T2) the w-weighted quadrature
# integral is preserved exactly. Unweighted, preserving Σ W x f would need ψ = x ∈ S_Γ, which a
# zero-gradient (R1T1) end removes: the cylindrical mass of an axisymmetric field is not
# conserved by the unweighted fit, and that is the defect this option exists to remove.
@testset "Radially weighted Galerkin transform" begin
    NC = 8; XMAX = 24.0e3
    _, _qw = CubicBSpline._quadrature_rule(3, :gauss)
    W = repeat(_qw .* (XMAX / NC), outer = NC)
    _sp(bcl, bcr; l_q = 2.0, weight = :none) =
        SplineParameters(xmin = 0.0, xmax = XMAX, num_cells = NC, mubar = 3, l_q = l_q,
                         BCL = bcl, BCR = bcr, weight = weight)
    _field(x) = [1.0 + 0.3 * cos(π * xx / XMAX) + 0.2 * sin(7.3 * xx / XMAX) +
                 0.05 * exp(-((xx - 3000.0) / 900.0)^2) for xx in x]
    function _fit(s, f)
        s.uMish .= f
        SBtransform!(s); SAtransform!(s); SItransform!(s)
        return copy(s.uMish)
    end
    R0, R1T1, R1T2, R1T0 = CubicBSpline.R0, CubicBSpline.R1T1, CubicBSpline.R1T2, CubicBSpline.R1T0

    @testset "the unweighted fit loses the cylindrical mass under a Neumann end (the defect)" begin
        s = Spline1D(_sp(R1T1, R1T1))
        x = s.mishPoints; f = _field(x)
        u = _fit(s, f)
        @test abs(sum(W .* (u .- f))) < 1e-14 * sum(W .* abs.(f))          # Cartesian: kept
        @test abs(sum(W .* x .* (u .- f))) > 1e-9 * sum(W .* x .* abs.(f))  # cylindrical: lost
    end

    @testset "weighted fit preserves Σ W x f, BCs $(bcl)|$(bcr), l_q $(l_q)" for
            (bcl, bcr) in ((R1T1, R1T1), (R0, R0), (R1T2, R1T1), (R1T1, R0), (R1T0, R1T1)),
            l_q in (2.0, 0.5)
        s = Spline1D(_sp(bcl, bcr; l_q, weight = :radial))
        x = s.mishPoints; f = _field(x)
        u = _fit(s, f)
        rel = abs(sum(W .* x .* (u .- f))) / sum(W .* x .* abs.(f))
        if bcl === R1T0
            # a Dirichlet end removes the constant from S_Γ: no conservation claim (u, v)
            @test rel > 1e-12
        else
            @test rel < 1e-14
        end
    end

    @testset "a constant is reproduced; :none is the default and bitwise the old transform" begin
        s = Spline1D(_sp(R1T1, R1T1; weight = :radial))
        u = _fit(s, fill(2.5, length(s.mishPoints)))
        @test maximum(abs.(u .- 2.5)) < 1e-13
        sd = Spline1D(SplineParameters(xmin = 0.0, xmax = XMAX, num_cells = NC, mubar = 3,
                                       l_q = 2.0, BCL = R1T1, BCR = R1T1))
        sn = Spline1D(_sp(R1T1, R1T1; weight = :none))
        @test sd.params == sn.params && hash(sd.params) == hash(sn.params)
        @test sd.params != s.params && hash(sd.params) != hash(s.params)
        f = _field(sd.mishPoints)
        @test _fit(sd, f) == _fit(sn, f)
        @test sd.params.weight === :none
    end

    @testset "allocating SB, basis integrals and the R3X-style ahat path are weighted too" begin
        s = Spline1D(_sp(R1T1, R1T1; weight = :radial))
        x = s.mishPoints; f = _field(x)
        s.uMish .= f; SBtransform!(s)
        @test SBtransform(s.params, f) ≈ s.b rtol = 1e-14
        @test basis_integrals(s) ≈ [sum(W .* x .* [CubicBSpline.basis(s.params, m - 2, xx, 0) for xx in x])
                                    for m in 1:(NC+3)] rtol = 1e-12
        @test sum(basis_integrals(s)) ≈ XMAX^2 / 2 rtol = 1e-12          # ∫ x dx
    end

    @testset "the positivity limiter conserves the weighted integral" begin
        s = Spline1D(_sp(R0, R1T1; weight = :radial); lower = zeros(NC + 3))
        x = s.mishPoints
        f = [exp(-((xx - 12000.0) / 1500.0)^2)^4 for xx in x]
        s.uMish .= f; SBtransform!(s); SAtransform_bounded!(s); SItransform!(s)
        @test abs(sum(W .* x .* (s.uMish .- f))) < 1e-13 * sum(W .* x .* f)
    end

    @testset "refusals" begin
        @test_throws ArgumentError Spline1D(_sp(R1T1, R1T1; weight = :spherical))
        @test_throws ArgumentError Spline1D(SplineParameters(xmin = -1.0, xmax = 1.0, num_cells = 4,
                                                             weight = :radial))
        @test_throws ArgumentError Spline1D(SplineParameters(xmin = 0.0, xmax = 1.0, num_cells = 4,
            BCL = CubicBSpline.PERIODIC, BCR = CubicBSpline.PERIODIC, weight = :radial))
        @test_throws ArgumentError createGrid(SpringsteelGridParameters(geometry = "RL",
            iMin = 0.0, iMax = 10.0, num_cells = 4, i_weight = :radial,
            BCL = Dict("u" => CubicBSpline.R1T1), BCR = Dict("u" => CubicBSpline.R1T1),
            vars = Dict("u" => 1)))
    end

    # The 2-D grids whose i spline can be read as a radius: RiRk (spline k) and RZ (Chebyshev k)
    @testset "grid $(geo): i_weight = :radial preserves Σ W_k W_i r_i f through the transform pair" for
            geo in ("RiRk", "RZ")
        bc = Dict("a" => NeumannBC(), "b" => NeumannBC())
        kz = geo == "RiRk" ? (; num_cells_k = 10) : (; kDim = 16)
        gp = SpringsteelGridParameters(; geometry = geo, iMin = 0.0, iMax = XMAX, num_cells = NC,
            kMin = 0.0, kMax = 10.0e3, i_weight = :radial, kz...,
            BCL = bc, BCR = bc, BCB = Dict("a" => NaturalBC(), "b" => NeumannBC()),
            BCT = Dict("a" => NaturalBC(), "b" => NeumannBC()), vars = Dict("a" => 1, "b" => 2))
        g = createGrid(gp)
        @test all(s.params.weight === :radial for s in g.ibasis.data)
        pts = getGridpoints(g)
        kDim = g.params.kDim
        r = pts[:, 1]; z = pts[:, end]
        wk = repeat(_qw .* (10.0e3 / 10), outer = 10)      # Gauss on the RiRk spline column
        for v in 1:2
            g.physical[:, v, 1] .= [(1.0 + 0.2 * cos(π * r[i] / XMAX)) * (1.0 + 0.3 * z[i] / 10.0e3) +
                                    0.1 * sin(5.1 * r[i] / XMAX + 3.0 * z[i] / 10.0e3) for i in eachindex(r)]
        end
        f = copy(g.physical[:, :, 1])
        spectralTransform!(g); gridTransform!(g)
        if geo == "RiRk"
            Wg = [wk[mod1(i, kDim)] * W[div(i - 1, kDim) + 1] * r[i] for i in eachindex(r)]
            for v in 1:2
                @test abs(sum(Wg .* (g.physical[:, v, 1] .- f[:, v]))) < 1e-14 * sum(Wg .* abs.(f[:, v]))
            end
        else
            # Chebyshev k: conservation is the i leg's; check it column-mode by column-mode
            # through a vertically uniform field, whose k fit is exact
            for v in 1:2
                g.physical[:, v, 1] .= [(1.0 + 0.2 * cos(π * r[i] / XMAX)) + 0.1 * sin(5.1 * r[i] / XMAX)
                                        for i in eachindex(r)]
            end
            f = copy(g.physical[:, :, 1])
            spectralTransform!(g); gridTransform!(g)
            col = [W[div(i - 1, kDim) + 1] * r[i] for i in eachindex(r)]
            for v in 1:2
                @test abs(sum(col .* (g.physical[:, v, 1] .- f[:, v]))) < 1e-13 * sum(col .* abs.(f[:, v]))
            end
        end
        # tiles inherit the weight
        @test all(all(s.params.weight === :radial for s in t.ibasis.data) for t in calcTileSizes(g, 2))
    end
end
