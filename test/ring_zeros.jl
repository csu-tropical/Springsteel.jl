# Wavenumber cut of the radial fits on the Fourier-azimuth cylinders RL, RLZ, RLR:
# `SpringsteelGridParameters(wavenumber_cut = Dict(var => :ring_zeros))` and, underneath it,
# `SplineParameters(zero_mish_left = n)`.
#
# Ring i (global index i' = patchOffsetL + i) carries the wavenumbers k <= i'. By default
# wavenumber k's radial spline is fitted with zeros on the rings that cannot carry it and is not
# zero there, while the inverse discards those values: the ring sum Σ_i W_i (r a_k b_k)'(r_i) of
# a product then runs over the carrying rings only and does not telescope, and every off-grid
# evaluation (regularGridTransform, evaluate_unstructured) disagrees with the grid at the inner
# rings. `:ring_zeros` constrains wavenumber k's spline to VANISH at exactly those ring radii (an
# equality-constrained fit, banded solve plus a ≤ 3-dimensional dense head). Then
# (r a_k b_k)' = 0 at every non-carrying ring, the carrying-ring sum IS the full Gauss sum, and
# with Gauss quadrature exact for the product's derivative (mubar = 4: degree 7) it telescopes
# to the wall values to rounding. Away from the inner rings the fit is today's.
using LinearAlgebra: nullspace, norm

@testset "Wavenumber cut :ring_zeros of the cylinder radial fits" begin
    R0, R1T0, R1T1, R1T2, R2T10, R3, R3X = CubicBSpline.R0, CubicBSpline.R1T0, CubicBSpline.R1T1,
        CubicBSpline.R1T2, CubicBSpline.R2T10, CubicBSpline.R3, CubicBSpline.R3X
    XMAX = 24.0e3; NC = 8
    _hash(g, a, b) = mod(sin(g * a + b) * 43758.5453, 1.0) - 0.5

    # ── Spline layer ───────────────────────────────────────────────────────────────────────
    @testset "spline: zero_mish_left = $n is the constrained least-squares fit, BCs $(bcl)|$(bcr), mubar $mb, $w" for
            n in (1, 2, 4, 7), (bcl, bcr) in ((R0, R0), (R1T1, R1T1), (R1T0, R1T0), (R1T2, R1T1),
                                             (R2T10, R0), (R3, R1T0), (R1T1, R2T10)),
            mb in (1, 3, 4), w in (:none, :radial)
        kw = (; xmin = 0.0, xmax = XMAX, num_cells = NC, mubar = mb, BCL = bcl, BCR = bcr, weight = w)
        s0 = Spline1D(SplineParameters(; kw...))
        s = Spline1D(SplineParameters(; kw..., zero_mish_left = n))
        x = s.mishPoints
        f = [1.0 + sin(3.1 * xx / XMAX) + 0.2 * _hash(i, 3.3, 0.1) for (i, xx) in enumerate(x)]
        s.uMish .= f; s0.uMish .= f
        @test SBtransform!(s) == SBtransform!(s0)            # SB does not depend on it
        SAtransform!(s)
        # zero to rounding at the constrained points
        u = CubicBSpline.SItransform(s.params, s.a, x, 0)
        @test maximum(abs.(u[1:n])) < 1e-14 * maximum(abs.(f))
        # the dense reference: minimise over {c : E Γᵀ c = 0} with the same open-form Gram
        Γ = Matrix(s0.gammaBC); A = Γ * Matrix(s0.pq) * Γ'; A = (A + A') / 2
        E = [CubicBSpline.basis(s0.params, m - 2, x[g], 0) for g in 1:n, m in 1:s0.params.bDim]
        N = nullspace(E * Γ')
        g = Γ * s.b
        aref = Γ' * (N * ((N' * A * N) \ (N' * g)))
        @test norm(s.a - aref) <= 1e-9 * norm(aref)
        # it shares Γ, the dense (P + Q) and the integration factor with the unconstrained spline
        @test s.gammaBC == s0.gammaBC && s.pq === s0.pq && s.p1Factor === s0.p1Factor
        @test s.pqFactor isa CubicBSpline.PointConstrainedFactor
        @test s.pqFactor.d <= 3
    end

    @testset "spline: allocation-free constrained solve; the default keeps every parameter hash; refusals" begin
        sp = SplineParameters(xmin = 0.0, xmax = XMAX, num_cells = NC, BCL = R1T1, BCR = R1T1,
                              zero_mish_left = 2)
        s = Spline1D(sp)
        s.uMish .= 1.0; SBtransform!(s); SAtransform!(s)
        @test (@allocated SAtransform!(s)) == 0
        a = SplineParameters(xmin = 0.0, xmax = XMAX, num_cells = NC, BCL = R1T1, BCR = R1T1)
        b = SplineParameters(xmin = 0.0, xmax = XMAX, num_cells = NC, BCL = R1T1, BCR = R1T1, zero_mish_left = 0)
        @test a == b && hash(a) == hash(b)
        @test a != sp && hash(a) != hash(sp)
        @test_throws ArgumentError Spline1D(SplineParameters(xmin = 0.0, xmax = XMAX, num_cells = NC,
            BCL = CubicBSpline.PERIODIC, BCR = CubicBSpline.PERIODIC, zero_mish_left = 1))
        @test_throws ArgumentError Spline1D(SplineParameters(xmin = 0.0, xmax = XMAX, num_cells = NC,
            BCL = R3X, BCR = R0, zero_mish_left = 1))
        @test_throws ArgumentError Spline1D(SplineParameters(xmin = 0.0, xmax = XMAX, num_cells = NC,
            zero_mish_left = 3 * NC + 1))
        # constrained points reaching the cells of an inhomogeneous right BC
        @test_throws ArgumentError Spline1D(SplineParameters(xmin = 0.0, xmax = XMAX, num_cells = NC,
            BCL = R0, BCR = R3X, zero_mish_left = 3 * (NC - 2)))
        @test Spline1D(SplineParameters(xmin = 0.0, xmax = XMAX, num_cells = NC, BCL = R0, BCR = R3X,
            zero_mish_left = 3)) isa Spline1D
        @test_throws ErrorException set_lower_bound!(s, zeros(sp.bDim))
    end

    # ── Grid layer ─────────────────────────────────────────────────────────────────────────
    function _grid(geo; cut = Dict("default" => :ring_zeros), iMin = 0.0, offset = 0, wave = -1,
                   weight = :none, mubar = 3, bcl = R1T1, nc = NC, ubc = nothing)
        bc = Dict{String,Any}("a" => bcl, "b" => bcl)
        bcr = Dict{String,Any}("a" => R1T1, "b" => R1T1)
        ubc === nothing || (bcr["b"] = ubc)
        zbc = geo == "RLZ" ? Dict("a" => Chebyshev.R0, "b" => Chebyshev.R0) :
              Dict("a" => R0, "b" => R1T1)
        kz = geo == "RL" ? (;) : geo == "RLZ" ? (; kMin = 0.0, kMax = 10.0e3, kDim = 8) :
             (; kMin = 0.0, kMax = 10.0e3, num_cells_k = 4)
        mw = wave < 0 ? (;) : (; max_wavenumber = Dict("default" => wave))
        cw = cut === nothing ? (;) : (; wavenumber_cut = cut)
        createGrid(SpringsteelGridParameters(; geometry = geo, iMin = iMin, iMax = XMAX,
            num_cells = nc, mubar = mubar, patchOffsetL = offset, kz..., mw..., cw...,
            i_weight = weight, BCL = bc, BCR = bcr, BCB = zbc, BCT = zbc,
            vars = Dict("a" => 1, "b" => 2)))
    end

    # a displaced Gaussian (every wavenumber, f_k ~ r^k at the axis) and a smooth outflow
    # that vanishes at the wall (b = 0 there, so the radial flux divergence integrates to zero)
    function _fields!(g)
        pts = getGridpoints(g)
        for i in 1:size(pts, 1)
            r = pts[i, 1]; λ = pts[i, 2]; z = size(pts, 2) == 3 ? pts[i, 3] / 10.0e3 : 0.0
            x = r * cos(λ) - 3.0e3; y = r * sin(λ) - 1.5e3
            g.physical[i, 1, 1] = 1.0 + exp(-(x^2 + y^2) / (2 * 2.5e3^2)) * (1 + 0.5 * z)
            g.physical[i, 2, 1] = sin(π * r / XMAX) * (1.0 + 0.4 * cos(λ - 0.3) + 0.3 * sin(2λ) +
                                  0.2 * cos(3λ + 1.0) + 0.1 * sin(5λ)) * (1 + 0.2 * z)
        end
        return pts
    end

    # the spectral block of wavenumber k ≥ 1, part 2 (cos) / 3 (sin), vertical mode z
    function _blk(g, z, k, part)
        gp = g.params; K = gp.iDim + gp.patchOffsetL; b = gp.b_iDim
        o = gp.geometry == "RL" ? (2k - 3 + part) * b :
            (z - 1) * b * (1 + 2K) + (2k - 3 + part) * b
        return (o + 1):(o + b)
    end

    @testset "$(geo)$(off > 0 ? " annulus (offset $off)" : "")$(wave >= 0 ? " K = $wave" : "")$(w === :radial ? " weighted" : ""): every wavenumber vanishes at the rings that cannot carry it" for
            geo in ("RL", "RLZ", "RLR"), (iMin, off) in ((0.0, 0), (3.0e3, 3)), wave in (-1, 4),
            w in (:none, :radial)
        g = _grid(geo; iMin, offset = off, wave, weight = w)
        g0 = _grid(geo; cut = nothing, iMin, offset = off, wave, weight = w)
        _fields!(g); _fields!(g0)
        spectralTransform!(g); spectralTransform!(g0)
        @test g.spectral == g0.spectral                           # the B-vectors are untouched
        gp = g.params; kDim_wn = gp.iDim + gp.patchOffsetL
        rm = g.ibasis.data[1, 1].mishPoints
        Lz = geo == "RL" ? 1 : gp.b_kDim
        worst = 0.0; worst0 = 0.0
        for k in 1:kDim_wn, part in 2:3, z in 1:Lz, v in 1:2
            n = clamp(k - 1 - off, 0, gp.iDim)
            s = Springsteel._wn_spline(g.ibasis, part, v, k)
            if n == 0 || (wave >= 0 && k > wave)
                @test s === g.ibasis.data[part, v]
                continue
            end
            @test s.params.zero_mish_left == n
            bb = g.spectral[_blk(g, z, k, part), v]
            a  = CubicBSpline.SAtransform(s, bb)
            a0 = CubicBSpline.SAtransform(g0.ibasis.data[part, v], bb)
            scale = maximum(abs.(CubicBSpline.SItransform(s.params, a0, rm, 0))) + 1e-300
            worst  = max(worst,  maximum(abs.(CubicBSpline.SItransform(s.params, a,  rm[1:n], 0))) / scale)
            worst0 = max(worst0, maximum(abs.(CubicBSpline.SItransform(s.params, a0, rm[1:n], 0))) / scale)
        end
        kcap = wave < 0 ? kDim_wn : wave
        if kcap > off + 1
            @test worst < 1e-12          # zero to rounding at every non-carrying ring
            @test worst0 > 1e-3          # ... where the ordinary fit is not
        end
        # the inverse: wavenumbers every ring carries (k <= offset + 1) are bitwise the ordinary
        # transform; otherwise the fits differ
        gridTransform!(g); gridTransform!(g0)
        if kcap <= off + 1
            @test g.physical == g0.physical
        else
            @test any(!=(0.0), g.physical[:, :, 1] .- g0.physical[:, :, 1])
        end
    end

    @testset "$(geo)$(w === :radial ? " weighted" : ""): accuracy of r^k cos(kλ + φ) is today's, k = 0..8" for
            geo in ("RL", "RLZ", "RLR"), w in (:none, :radial)
        # a regular field f_k = r^k: the constraint asks the spline to vanish where r^k does
        # not, but only at the k - 1 innermost rings, where r^k is tiny
        for k in 0:8
            errs = map((Dict("default" => :ring_zeros), nothing)) do cut
                g = _grid(geo; cut, weight = w, nc = 16)
                pts = getGridpoints(g)
                fe = [(pts[i, 1] / XMAX)^k * cos(k * pts[i, 2] + 0.3k) for i in 1:size(pts, 1)]
                g.physical[:, 1, 1] .= fe; g.physical[:, 2, 1] .= fe
                spectralTransform!(g); gridTransform!(g)
                maximum(abs.(g.physical[:, 1, 1] .- fe))
            end
            @test errs[1] <= 1.05 * errs[2] + 1e-12
        end
    end

    # per-point weights W_i r (2π/N_i) [× W_z for RLR]; RLZ is summed level by level
    function _weights(g)
        pts = getGridpoints(g)
        isp = g.ibasis.data[1, 1]; rm = isp.mishPoints
        _, qi = CubicBSpline._quadrature_rule(isp.params.mubar, isp.params.quadrature)
        kDim = size(pts, 2) == 2 ? 1 : g.params.kDim
        wz = if kDim == 1 || g.params.geometry == "RLZ"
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
        return W
    end

    # Σ W (1/r) ∂_r (r a b) on the grid's own ring points, relative to Σ W |a b| / R
    function _radial_div_sum(g)
        P = g.physical; W = _weights(g); r = getGridpoints(g)[:, 1]
        div = P[:, 1, 2] .* P[:, 2, 1] .+ P[:, 1, 1] .* P[:, 2, 2] .+ P[:, 1, 1] .* P[:, 2, 1] ./ r
        return abs(sum(W .* div)) / (sum(W .* abs.(P[:, 1, 1] .* P[:, 2, 1])) / XMAX)
    end

    @testset "$(geo)$(wave >= 0 ? " K = $wave" : "")$(w === :radial ? " weighted" : ""), mubar 4: the radial flux divergence of a product telescopes with :ring_zeros and not without" for
            geo in ("RL", "RLR"), wave in (-1, 3), w in (:none, :radial)
        # Gauss-4 integrates (r a b)' exactly and b = 0 at the wall, so the full sum is zero
        g = _grid(geo; mubar = 4, ubc = R1T0, wave, weight = w)
        g0 = _grid(geo; mubar = 4, ubc = R1T0, wave, weight = w, cut = nothing)
        for gg in (g, g0)
            _fields!(gg); spectralTransform!(gg); gridTransform!(gg)
        end
        @test _radial_div_sum(g) < 1e-13
        @test _radial_div_sum(g0) > 1e-9
    end

    @testset "$(geo): the weighted refit with :ring_zeros conserves wavenumber 0 and stays self-adjoint" for
            geo in ("RL", "RLR")
        g = _grid(geo; weight = :radial)
        W = _weights(g)
        _fields!(g)
        f = copy(g.physical[:, 1, 1])
        spectralTransform!(g); gridTransform!(g)
        @test abs(sum(W .* (g.physical[:, 1, 1] .- f))) < 1e-14 * sum(W .* abs.(f))
        n = length(W)
        pair!(x) = (g.physical .= 0.0; g.physical[:, 1, 1] .= x; spectralTransform!(g);
                    gridTransform!(g); copy(g.physical[:, 1, 1]))
        x = [_hash(i, 12.9898, 0.0) for i in 1:n]; y = [_hash(i, 7.233, 1.1) for i in 1:n]
        Px = pair!(x); Py = pair!(y)
        @test abs(sum(W .* Px .* y) - sum(W .* x .* Py)) < 1e-14 * sqrt(sum(W .* x .^ 2) * sum(W .* y .^ 2))
        @test sum(W .* Px .^ 2) <= sum(W .* x .^ 2)
    end

    @testset "$(geo): tiles carry the key; the patch→tile path reproduces the patch transform" for
            geo in ("RL", "RLZ", "RLR")
        g = _grid(geo)
        _fields!(g)
        spectralTransform!(g)
        B = copy(g.spectral)
        gridTransform!(g)
        tiles = calcTileSizes(g, 2)
        @test all(t.params.wavenumber_cut == g.params.wavenumber_cut for t in tiles)
        tp = getGridpoints(g)
        shared = SharedArray{Float64}(size(B)); shared .= B
        for t in tiles
            splineTransform!(shared, g, t)
            tileTransform!(shared, t, t.physical, t.spectral)
            ttp = getGridpoints(t)
            rows = [findfirst(i -> tp[i, :] == ttp[j, :], 1:size(tp, 1)) for j in 1:size(ttp, 1)]
            @test maximum(abs.(t.physical[:, :, 1] .- g.physical[rows, :, 1])) < 1e-12
        end
        # the outer tile starts outside the axis: its non-carrying rings are the patch's, shifted
        t2 = tiles[end]
        for k in 1:(t2.params.iDim + t2.params.patchOffsetL)
            s = Springsteel._wn_spline(t2.ibasis, 2, 1, k)
            @test s.params.zero_mish_left == clamp(k - 1 - t2.params.patchOffsetL, 0, t2.params.iDim)
        end
    end

    @testset "$(geo): off-grid evaluation (evaluate_unstructured, regularGridTransform) agrees with the grid at every ring" for
            geo in ("RL", "RLZ", "RLR")
        # Without the cut the off-grid paths evaluate every wavenumber at every radius, so at the
        # inner rings they disagree with the grid's own values (which discard the wavenumbers a
        # ring cannot carry); with :ring_zeros those wavenumbers are zero there and they agree.
        g = _grid(geo); g0 = _grid(geo; cut = nothing)
        for gg in (g, g0)
            _fields!(gg); spectralTransform!(gg); gridTransform!(gg)
        end
        pts = getGridpoints(g)
        inner = findall(r -> r < 4.0 * XMAX / NC, pts[:, 1])        # the rings of cells 1..4
        @test maximum(abs.(Springsteel.evaluate_unstructured(g, pts[inner, :])[:, 1] .-
                           g.physical[inner, 1, 1])) < 1e-12
        @test maximum(abs.(Springsteel.evaluate_unstructured(g0, pts[inner, :])[:, 1] .-
                           g0.physical[inner, 1, 1])) > 1e-6
        rm = collect(g.ibasis.data[1, 1].mishPoints)
        for (gg, agree) in ((g, true), (g0, false))
            d = 0.0
            for ring in 1:6
                idx = findall(==(rm[ring]), pts[:, 1])
                if geo == "RL"
                    Q = regularGridTransform(gg, [rm[ring]], pts[idx, 2])
                    d = max(d, maximum(abs.(Q[:, 1, 1] .- gg.physical[idx, 1, 1])))
                else
                    zs = unique(pts[idx, 3])
                    ls = unique(pts[idx, 2])
                    Q = regularGridTransform(gg, [rm[ring]], ls, zs)   # z fastest, like the grid
                    d = max(d, maximum(abs.(Q[:, 1, 1] .- gg.physical[idx, 1, 1])))
                end
            end
            agree ? (@test d < 1e-12) : (@test d > 1e-6)
        end
    end

    @testset "per variable: an opted-out variable is the ordinary transform, bitwise" begin
        g = _grid("RL"; cut = Dict("a" => :ring_zeros))
        g0 = _grid("RL"; cut = nothing)
        _fields!(g); _fields!(g0)
        spectralTransform!(g); spectralTransform!(g0); gridTransform!(g); gridTransform!(g0)
        @test g.physical[:, 2, :] == g0.physical[:, 2, :]
        @test g.physical[:, 1, :] != g0.physical[:, 1, :]
    end

    @testset "memory: one buffer set per (part, variable); per wavenumber only a small factor" begin
        g = _grid("RL"; nc = 32)
        for v in 1:2, part in 2:3
            o = g.ibasis.data[part, v]
            for k in 2:(g.params.iDim)
                s = Springsteel._wn_spline(g.ibasis, part, v, k)
                @test s.b === o.b && s.a === o.a && s.uMish === o.uMish && s.pq === o.pq
                F = s.pqFactor
                @test length(F.Zw) + length(F.L21) + length(F.L22) <= 3 * (F.h0 - F.z) + 18
            end
        end
    end

    @testset "grid $(geo): no key, an empty Dict and :none are the same transform, bitwise" for
            geo in ("R", "RZ", "RiRk", "RR", "RRR", "RL", "RLZ", "RLR", "SL", "SLZ", "SLR")
        bc = Dict("a" => R1T1)
        ccb = Dict("a" => Chebyshev.R0); scb = Dict("a" => R0)
        sph = geo in ("SL", "SLZ", "SLR")
        kw = (; geometry = geo, iMin = sph ? 0.2 : 0.0, iMax = sph ? 2.9 : XMAX, num_cells = NC,
              BCL = bc, BCR = bc, vars = Dict("a" => 1))
        ex = geo in ("RZ", "RLZ", "SLZ") ? (; kMin = 0.0, kMax = 1.0, kDim = 8, BCB = ccb, BCT = ccb) :
             geo in ("RiRk", "RLR", "SLR", "RRR") ? (; kMin = 0.0, kMax = 1.0, num_cells_k = 4,
                                                      BCB = scb, BCT = scb) : (;)
        ex = geo in ("RR", "RRR") ? (; ex..., jMin = 0.0, jMax = 1.0, num_cells_j = 4,
                                     BCU = scb, BCD = scb) : ex
        gd = createGrid(SpringsteelGridParameters(; kw..., ex...))
        ge = createGrid(SpringsteelGridParameters(; kw..., ex..., wavenumber_cut = Dict{String,Symbol}()))
        gn = createGrid(SpringsteelGridParameters(; kw..., ex..., wavenumber_cut = Dict("default" => :none)))
        for g in (ge, gn)
            @test all(a.params == b.params && hash(a.params) == hash(b.params)
                      for (a, b) in zip(gd.ibasis.data, g.ibasis.data))
            @test isempty(g.ibasis.wn)
        end
        pts = getGridpoints(gd)
        f = [sum(sin((c + 1.3) * pts[i, c] / (maximum(pts[:, c]) + 1.0)) for c in 1:size(pts, 2)) +
             0.01 * _hash(i, 3.7, 0.2) for i in 1:size(pts, 1)]
        for g in (gd, ge, gn)
            g.physical[:, 1, 1] .= f
            spectralTransform!(g); gridTransform!(g)
        end
        @test gd.spectral == ge.spectral == gn.spectral
        @test gd.physical == ge.physical == gn.physical
    end

    @testset "refusals" begin
        @test_throws ArgumentError _grid("RL"; cut = Dict("default" => :ring_knot))
        @test_throws ArgumentError _grid("RL"; bcl = R3X)
        @test_throws ArgumentError createGrid(SpringsteelGridParameters(geometry = "R", iMin = 0.0,
            iMax = XMAX, num_cells = NC, vars = Dict("a" => 1), wavenumber_cut = Dict("default" => :ring_zeros)))
        @test_throws ArgumentError createGrid(SpringsteelGridParameters(geometry = "SL", iMin = 0.2,
            iMax = 2.9, num_cells = NC, vars = Dict("a" => 1), wavenumber_cut = Dict("default" => :ring_zeros)))
    end
end
