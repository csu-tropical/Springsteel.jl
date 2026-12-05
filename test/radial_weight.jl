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
        # the spherical grids' radial basis is a colatitude/latitude, not a cylindrical radius:
        # :radial is not their metric and stays refused (their weight is a later option)
        for geo in ("SL", "SLZ", "SLR")
            kw = geo == "SL" ? (;) : geo == "SLZ" ? (; kMin = 0.0, kMax = 1.0, kDim = 8) :
                 (; kMin = 0.0, kMax = 1.0, num_cells_k = 4)
            zbc = geo == "SLZ" ? Dict("u" => Chebyshev.R0) : Dict("u" => CubicBSpline.R0)
            @test_throws ArgumentError createGrid(SpringsteelGridParameters(; geometry = geo,
                iMin = 0.1, iMax = 1.0, num_cells = 4, i_weight = :radial, kw...,
                BCL = Dict("u" => CubicBSpline.R0), BCR = Dict("u" => CubicBSpline.R0),
                BCB = zbc, BCT = zbc, vars = Dict("u" => 1)))
        end
        # a Cartesian 2-D/3-D spline-i grid whose i is not a radius
        @test_throws ArgumentError createGrid(SpringsteelGridParameters(geometry = "RR",
            iMin = 0.0, iMax = 1.0, num_cells = 4, jMin = 0.0, jMax = 1.0, num_cells_j = 4,
            i_weight = :radial, BCL = Dict("u" => CubicBSpline.R0),
            BCR = Dict("u" => CubicBSpline.R0), BCU = Dict("u" => CubicBSpline.R0),
            BCD = Dict("u" => CubicBSpline.R0), vars = Dict("u" => 1)))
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

    # ── The cylindrical grids with a Fourier azimuth: RL (r, λ), RLZ (r, λ, Chebyshev z), RLR
    #    (r, λ, spline z). Ring r of the radial mish carries N_r = 4 + 4 r_i points (r_i the
    #    global ring index), so the cylindrical quadrature of the mish is
    #        M[f] = Σ_g W_k W_i r_i (2π / N_r) f_g        (= ∫∫ f r dr dλ [dz]).
    #    The ring Fourier stage is an orthogonal projection on each ring, and by discrete
    #    Parseval Σ_l (2π/N) f_l² = 2π (a_0² + ½ Σ_k (a_k² + b_k²)) with the ring coefficients
    #    normalised as amplitudes (independent of N), so the 2-D least-squares fit in the
    #    cylindrical metric decouples EXACTLY into one radial fit per wavenumber and per real /
    #    imaginary part, every one with the same weight W_i r_i. Only wavenumber 0 carries M;
    #    the weight on k ≥ 1 is what makes the whole refit ONE projection in the cylindrical
    #    metric: self-adjoint in ⟨f, g⟩ = Σ W r (2π/N) f g. Weighting wavenumber 0 alone
    #    conserves M but leaves a non-self-adjoint operator (measured 3e-5 .. 2e-4 of |f||g|);
    #    weighting the real and imaginary parts differently breaks rotation equivariance.
    _hash(g, a, b) = mod(sin(g * a + b) * 43758.5453, 1.0) - 0.5

    function _cyl_grid(geo; weight = :radial, iMin = 0.0, offset = 0, wave = -1)
        bc = Dict("a" => CubicBSpline.R1T1, "b" => CubicBSpline.R1T1)
        zbc = geo == "RLZ" ? Dict("a" => Chebyshev.R0, "b" => Chebyshev.R0) :
              Dict("a" => CubicBSpline.R0, "b" => CubicBSpline.R1T1)
        kz = geo == "RL" ? (;) : geo == "RLZ" ? (; kMin = 0.0, kMax = 10.0e3, kDim = 8) :
             (; kMin = 0.0, kMax = 10.0e3, num_cells_k = 5)
        wk = weight === :default ? (;) : (; i_weight = weight)
        mw = wave < 0 ? (;) : (; max_wavenumber = Dict("default" => wave))
        createGrid(SpringsteelGridParameters(; geometry = geo, iMin = iMin, iMax = XMAX,
            num_cells = NC, patchOffsetL = offset, kz..., wk..., mw...,
            BCL = bc, BCR = bc, BCB = zbc, BCT = zbc, vars = Dict("a" => 1, "b" => 2)))
    end

    # per-point cylindrical weights W_k W_i r (2π/N_r); `level = true` drops W_k (RLZ: the
    # Chebyshev column is checked level by level)
    function _cyl_weights(g; level = false)
        pts = getGridpoints(g)
        isp = g.ibasis.data[1, 1]
        rm = isp.mishPoints
        _, qi = CubicBSpline._quadrature_rule(isp.params.mubar, isp.params.quadrature)
        kDim = size(pts, 2) == 2 ? 1 : g.params.kDim
        wz = if kDim == 1 || level || g.params.geometry == "RLZ"
            ones(kDim)
        else
            ks = g.kbasis.data[1]
            _, qk = CubicBSpline._quadrature_rule(ks.params.mubar, ks.params.quadrature)
            [qk[mod1(k, ks.params.mubar)] * ks.params.DX for k in 1:kDim]
        end
        W = zeros(size(pts, 1))
        for gi in eachindex(W)
            i = findfirst(==(pts[gi, 1]), rm)
            W[gi] = qi[mod1(i, isp.params.mubar)] * isp.params.DX * pts[gi, 1] *
                    (2π / (4 + 4 * (i + g.params.patchOffsetL))) * wz[mod1(gi, kDim)]
        end
        return W, pts, kDim
    end

    # a smooth field with wavenumbers 0..3 (RLZ: quadratic in z, which its Chebyshev column
    # fits exactly, so the horizontal leg is checked level by level)
    function _cyl_field(pts, v)
        H = 10.0e3
        [begin
             r = p[1]; λ = p[2]; z = length(p) == 3 ? p[3] : 0.0
             (1.0 + 0.2 * cos(π * r / XMAX) + 0.1 * sin(5.1 * r / XMAX) + 0.03 * v) *
             (1.0 + 0.3 * cos(λ) + 0.2 * sin(2λ) + 0.1 * cos(3λ - 0.4)) * (1.0 + 0.3 * z / H) +
             0.05 * exp(-((r - 3000.0) / 900.0)^2) * (1.0 + sin(λ + 0.3)) * (z / H)^2
         end for p in eachrow(pts)]
    end

    _pair!(g, f, v) = (g.physical .= 0.0; g.physical[:, v, 1] .= f;
                       spectralTransform!(g); gridTransform!(g); copy(g.physical[:, v, 1]))

    @testset "$(geo)$(off > 0 ? " annulus (patchOffsetL $off)" : ""): i_weight = :radial on every wavenumber" for
            (geo, iMin, off) in (("RL", 0.0, 0), ("RLZ", 0.0, 0), ("RLR", 0.0, 0), ("RL", 6.0e3, 6),
                                 ("RLR", 6.0e3, 6))
        g = _cyl_grid(geo; iMin = iMin, offset = off)
        # every radial spline -- wavenumber 0, cosine and sine of every k -- fits in the
        # cylindrical metric; the vertical spline (RLR) does not
        @test all(s.params.weight === :radial for s in g.ibasis.data if isassigned(g.ibasis.data, 1))
        geo == "RLR" && @test all(s.params.weight === :none for s in g.kbasis.data)
        W, pts, kDim = _cyl_weights(g)
        for v in 1:2
            f = _cyl_field(pts, v)
            u = _pair!(g, f, v)
            if geo == "RLZ"
                for k in 1:kDim
                    idx = k:kDim:length(f)
                    @test abs(sum(W[idx] .* (u[idx] .- f[idx]))) < 1e-14 * sum(W[idx] .* abs.(f[idx]))
                end
            else
                @test abs(sum(W .* (u .- f))) < 1e-14 * sum(W .* abs.(f))
            end
        end
    end

    @testset "$(geo): the defect -- the unweighted fit loses M" for geo in ("RL", "RLR")
        g = _cyl_grid(geo; weight = :default)
        @test all(s.params.weight === :none for s in g.ibasis.data)
        W, pts, _ = _cyl_weights(g)
        f = _cyl_field(pts, 1)
        u = _pair!(g, f, 1)
        @test abs(sum(W .* (u .- f))) > 1e-8 * sum(W .* abs.(f))
    end

    @testset "$(geo): the refit is self-adjoint in the cylindrical metric (every wavenumber)" for
            geo in ("RL", "RLR")
        g = _cyl_grid(geo)
        W, pts, _ = _cyl_weights(g)
        n = length(W)
        for (f, h) in (([_hash(i, 12.9898, 0.0) for i in 1:n], [_hash(i, 7.233, 1.1) for i in 1:n]),
                       (_cyl_field(pts, 1), [_hash(i, 7.233, 1.1) for i in 1:n]))
            Pf = _pair!(g, f, 1); Ph = _pair!(g, h, 1)
            nrm = sqrt(sum(W .* f .^ 2) * sum(W .* h .^ 2))
            @test abs(sum(W .* Pf .* h) - sum(W .* f .* Ph)) < 1e-14 * nrm
            # a projection plus the third-derivative penalty: never grows the cylindrical norm
            @test sum(W .* Pf .^ 2) <= sum(W .* f .^ 2)
        end
        # the unweighted fit is self-adjoint in the Cartesian ring metric, not this one
        gu = _cyl_grid(geo; weight = :none)
        f = [_hash(i, 12.9898, 0.0) for i in 1:n]; h = [_hash(i, 7.233, 1.1) for i in 1:n]
        Pf = _pair!(gu, f, 1); Ph = _pair!(gu, h, 1)
        @test abs(sum(W .* Pf .* h) - sum(W .* f .* Ph)) > 1e-8 * sqrt(sum(W .* f .^ 2) * sum(W .* h .^ 2))
    end

    @testset "$(geo): a quarter-turn rotation commutes with the weighted fit" for geo in ("RL", "RLR")
        # rings have 4 + 4 r_i points, so a quarter turn is the index shift 1 + r_i on every
        # ring: equivariance needs the real and imaginary parts fitted with the same weight
        g = _cyl_grid(geo)
        _, pts, kDim = _cyl_weights(g)
        function rot(f)
            out = similar(f); row = 0
            for i in 1:g.params.iDim
                N = 4 + 4 * (i + g.params.patchOffsetL)
                for l in 1:N, k in 1:kDim
                    out[row + (l - 1) * kDim + k] = f[row + (mod1(l + N ÷ 4, N) - 1) * kDim + k]
                end
                row += N * kDim
            end
            return out
        end
        f = [_hash(i, 12.9898, 0.0) for i in 1:size(pts, 1)]
        u = _pair!(g, f, 1); ur = _pair!(g, rot(f), 1)
        @test maximum(abs.(ur .- rot(u))) < 1e-13 * maximum(abs.(u))
    end

    @testset "$(geo): tiles carry the weight; the tile path reproduces the patch transform" for
            geo in ("RL", "RLR")
        g = _cyl_grid(geo)
        _, pts, _ = _cyl_weights(g)
        for v in 1:2
            g.physical[:, v, 1] .= _cyl_field(pts, v)
        end
        spectralTransform!(g)
        B = copy(g.spectral)
        gridTransform!(g)
        tiles = calcTileSizes(g, 2)
        @test all(all(s.params.weight === :radial for s in t.ibasis.data) for t in tiles)
        tp = getGridpoints(g)
        shared = SharedArray{Float64}(size(B)); shared .= B
        for t in tiles
            splineTransform!(shared, g, t)
            tileTransform!(shared, t, t.physical, t.spectral)
            ttp = getGridpoints(t)
            rows = [findfirst(i -> tp[i, :] == ttp[j, :], 1:size(tp, 1)) for j in 1:size(ttp, 1)]
            @test maximum(abs.(t.physical[:, :, 1] .- g.physical[rows, :, 1])) < 1e-12
        end
    end

    # ── :none is bitwise the old transform on every grid. Two legs: (1) at the spline level the
    #    :none SB vector and Gram are bitwise the old expressions (reimplemented here as they
    #    stood before the weight existed: DX·qw·B, DX·qw·B·B, DX·qw·ε·B‴·B‴); (2) at the grid
    #    level the default and an explicit :none build splines with EQUAL parameters (the same
    #    cached basis) and bitwise equal transforms on every geometry with a spline i.
    @testset "the :none SB vector and Gram are bitwise the pre-weight expressions" begin
        for (bcl, bcr) in ((R1T1, R1T1), (R0, R1T0), (R1T2, R0))
            s = Spline1D(_sp(bcl, bcr; weight = :none))
            sp = s.params
            f = _field(s.mishPoints)
            qpts, qwts = CubicBSpline._quadrature_rule(sp.mubar, sp.quadrature)
            b = zeros(sp.bDim)
            for mc in 0:(sp.num_cells - 1), mu in 1:sp.mubar, m in (mc - 1):(mc + 2)
                (m < -1 || m > sp.num_cells + 1) && continue
                x = sp.xmin + mc * sp.DX + qpts[mu] * sp.DX
                b[m + 2] += sp.DX * qwts[mu] * CubicBSpline.basis(sp, m, x, 0) * f[mu + sp.mubar * mc]
            end
            @test SBtransform(sp, f) == b
            s.uMish .= f; SBtransform!(s)
            @test s.b ≈ b rtol = 1e-15      # the sparse product sums in another order
            # the Gram (P + Q), summed in the same order as calcPQfactor: bitwise
            eps_q = ((sp.l_q * sp.DX) / (2π))^6
            P = zeros(sp.bDim, sp.bDim); Q = zeros(sp.bDim, sp.bDim)
            for mc in 0:(sp.num_cells - 1), mu in 1:sp.mubar
                x = sp.xmin + mc * sp.DX + qpts[mu] * sp.DX
                for m1 in (mc - 1):(mc + 2), m2 in (mc - 1):(mc + 2)
                    (m1 < -1 || m1 > sp.num_cells + 1 || m2 < -1 || m2 > sp.num_cells + 1) && continue
                    P[m1 + 2, m2 + 2] += sp.DX * qwts[mu] * CubicBSpline.basis(sp, m1, x, 0) *
                                         CubicBSpline.basis(sp, m2, x, 0)
                    Q[m1 + 2, m2 + 2] += sp.DX * qwts[mu] * eps_q * CubicBSpline.basis(sp, m1, x, 3) *
                                         CubicBSpline.basis(sp, m2, x, 3)
                end
            end
            PQ, _ = CubicBSpline.calcPQfactor(sp, Matrix(s.gammaBC))
            A = P + Q      # calcPQfactor returns Symmetric(P + Q): the upper triangle
            @test Matrix(PQ) == [i <= j ? A[i, j] : A[j, i] for i in axes(A, 1), j in axes(A, 2)]
        end
    end

    @testset "grid $(geo): the default and i_weight = :none are the same transform, bitwise" for
            geo in ("R", "RZ", "RiRk", "RR", "RRR", "RL", "RLZ", "RLR", "SL", "SLZ", "SLR")
        bc = Dict("a" => CubicBSpline.R1T1)
        ccb = Dict("a" => Chebyshev.R0); scb = Dict("a" => CubicBSpline.R0)
        sph = geo in ("SL", "SLZ", "SLR")
        kw = (; geometry = geo, iMin = sph ? 0.2 : 0.0, iMax = sph ? 2.9 : XMAX, num_cells = NC,
              BCL = bc, BCR = bc, vars = Dict("a" => 1))
        ex = geo in ("RZ", "RLZ", "SLZ") ? (; kMin = 0.0, kMax = 1.0, kDim = 8, BCB = ccb, BCT = ccb) :
             geo in ("RiRk", "RLR", "SLR", "RRR") ? (; kMin = 0.0, kMax = 1.0, num_cells_k = 4,
                                                      BCB = scb, BCT = scb) : (;)
        ex = geo in ("RR", "RRR") ? (; ex..., jMin = 0.0, jMax = 1.0, num_cells_j = 4,
                                     BCU = scb, BCD = scb) : ex
        gd = createGrid(SpringsteelGridParameters(; kw..., ex...))
        gn = createGrid(SpringsteelGridParameters(; kw..., ex..., i_weight = :none))
        @test gd.params == gn.params || gd.params.i_weight === gn.params.i_weight === :none
        @test all(a.params == b.params && hash(a.params) == hash(b.params)
                  for (a, b) in zip(gd.ibasis.data, gn.ibasis.data))
        @test all(s.params.weight === :none for s in gd.ibasis.data)
        pts = getGridpoints(gd)
        f = [sum(sin((c + 1.3) * pts[i, c] / (maximum(pts[:, c]) + 1.0)) for c in 1:size(pts, 2)) +
             0.01 * _hash(i, 3.7, 0.2) for i in 1:size(pts, 1)]
        gd.physical[:, 1, 1] .= f; gn.physical[:, 1, 1] .= f
        spectralTransform!(gd); spectralTransform!(gn)
        @test gd.spectral == gn.spectral
        gridTransform!(gd); gridTransform!(gn)
        @test gd.physical == gn.physical
    end
end
