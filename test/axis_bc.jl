# Per-wavenumber axis boundary condition on the Fourier-azimuth cylinders RL, RLZ, RLR:
# `SpringsteelGridParameters(BCL_wavenumber = Dict(var => Dict(m => BC, ...)))` and the
# convenience `axis_regularity = Dict(var => :scalar | :vector)`.
#
# By default the left BC of a variable is applied to the radial spline of EVERY wavenumber.
# Regularity at r = 0 asks for a different one per wavenumber: a scalar behaves as r^|m|
# (m = 0 zero slope, m = 1 zero value, |m| ≥ 2 zero value and slope); a polar vector component
# (u_r, u_λ) as r^(|m|-1) (m = 0 zero value, |m| = 1 zero slope with a FREE value: flow across
# the axis, |m| ≥ 2 zero value). A Dirichlet u, v at the axis for all wavenumbers therefore
# forbids a uniform cross-axis flow (u_r = U cos(λ - λ0), u_λ = -U sin(λ - λ0), whose
# wavenumber-1 radial profile is the constant U) -- an error of 0.69 U -- and a Neumann scalar
# misrepresents r cos λ. With the per-wavenumber BC both are reproduced to rounding (their
# radial profiles are in the spline space and satisfy the BC). Wavenumbers |m| ≥ 2 cannot be
# exact on any setting: ring 1 cannot carry them, so their fit sees a zero there and the grid
# value at the inner rings lacks them (an error of r_1^|m|, the same for every BC).
@testset "Per-wavenumber axis boundary condition" begin
    R0, R1T0, R1T1, R2T10, R3X = CubicBSpline.R0, CubicBSpline.R1T0, CubicBSpline.R1T1,
                                 CubicBSpline.R2T10, CubicBSpline.R3X
    XMAX = 24.0e3; NC = 16; U = 7.0; λ0 = 0.4

    function _grid(geo; bcl = Dict("u" => R1T0, "v" => R1T0, "h" => R1T1), axis = nothing,
                   bclw = nothing, cut = nothing, weight = :none, wave = -1, nc = NC)
        zbc = geo == "RLZ" ? Dict("default" => Chebyshev.R0) : Dict("default" => R0)
        kz = geo == "RL" ? (;) : geo == "RLZ" ? (; kMin = 0.0, kMax = 1.0, kDim = 8) :
             (; kMin = 0.0, kMax = 1.0, num_cells_k = 4)
        opt = (; (axis === nothing ? (;) : (; axis_regularity = axis))...,
                 (bclw === nothing ? (;) : (; BCL_wavenumber = bclw))...,
                 (cut === nothing ? (;) : (; wavenumber_cut = cut))...,
                 (wave < 0 ? (;) : (; max_wavenumber = Dict("default" => wave)))...)
        createGrid(SpringsteelGridParameters(; geometry = geo, iMin = 0.0, iMax = XMAX,
            num_cells = nc, kz..., opt..., i_weight = weight, BCL = bcl,
            BCR = Dict("default" => R0), BCB = zbc, BCT = zbc,
            vars = Dict("u" => 1, "v" => 2, "h" => 3)))
    end
    zprof(z) = 1.0 + 0.5 * z
    # columns: u_r, u_λ (uniform flow across the axis), h (a regular scalar)
    function _fill!(g, hfun)
        pts = getGridpoints(g)
        ex = zeros(size(pts, 1), 3)
        for i in 1:size(pts, 1)
            r = pts[i, 1]; λ = pts[i, 2]; zp = size(pts, 2) == 3 ? zprof(pts[i, 3]) : 1.0
            ex[i, 1] = U * cos(λ - λ0) * zp
            ex[i, 2] = -U * sin(λ - λ0) * zp
            ex[i, 3] = hfun(r / XMAX, λ) * zp
        end
        g.physical[:, :, 1] .= ex
        spectralTransform!(g); gridTransform!(g)
        return ex
    end
    _err(g, ex, v) = maximum(abs.(g.physical[:, v, 1] .- ex[:, v])) / maximum(abs.(ex[:, v]))
    hscal(s, λ) = 2.0 + s * cos(λ) - 0.3 * s * sin(λ)

    @testset "$geo: uniform cross-axis flow and a regular scalar" for geo in ("RL", "RLZ", "RLR")
        g0 = _grid(geo)                                          # today: one BCL for every k
        e0 = _fill!(g0, hscal)
        @test _err(g0, e0, 1) > 0.5                              # Dirichlet u_r: flow blocked
        @test _err(g0, e0, 2) > 0.5
        @test _err(g0, e0, 3) > 1e-4                             # Neumann h: r cos λ missed
        g = _grid(geo; axis = Dict("u" => :vector, "v" => :vector, "h" => :scalar))
        e = _fill!(g, hscal)
        @test _err(g, e, 1) < 1e-12
        @test _err(g, e, 2) < 1e-12
        @test _err(g, e, 3) < 1e-12
        # the regular-grid and unstructured paths solve the same per-wavenumber splines
        pts = getGridpoints(g)
        q = pts[1:7:end, :]
        @test maximum(abs.(Springsteel.evaluate_unstructured(g, q)[:, 1] .- g.physical[1:7:end, 1, 1])) < 1e-11 * U
        # ... and the BCL_wavenumber table it stands for is the same transform, bitwise
        gt = _grid(geo; bclw = Dict("u" => Dict(0 => DirichletBC(), 1 => NeumannBC(), 2 => DirichletBC()),
                                    "v" => Dict(0 => R1T0, 1 => R1T1, 2 => R1T0),
                                    "h" => Dict(0 => NeumannBC(), 1 => DirichletBC(), 2 => CauchyBC(0.0, 0.0))))
        _fill!(gt, hscal)
        @test gt.spectral == g.spectral && gt.physical == g.physical
    end

    @testset "$geo: |m| ≥ 2: the axis BC holds and the accuracy is today's" for geo in ("RL", "RLR")
        # u_r ∝ r cos 2λ (a vector m = 2 behaves as r); h ∝ r² sin 2λ + r³ cos 3λ (a scalar:
        # zero value and slope). Their error is the ring capacity's (r_1^|m| at the inner rings)
        function run(g)
            pts = getGridpoints(g)
            fu = [(pts[i, 1] / XMAX) * cos(2pts[i, 2]) for i in 1:size(pts, 1)]
            fh = [(pts[i, 1] / XMAX)^2 * sin(2pts[i, 2]) + (pts[i, 1] / XMAX)^3 * cos(3pts[i, 2])
                  for i in 1:size(pts, 1)]
            g.physical[:, 1, 1] .= fu; g.physical[:, 2, 1] .= 0.0; g.physical[:, 3, 1] .= fh
            spectralTransform!(g); gridTransform!(g)
            return maximum(abs.(g.physical[:, 1, 1] .- fu)), maximum(abs.(g.physical[:, 3, 1] .- fh))
        end
        g = _grid(geo; axis = Dict("u" => :vector, "v" => :vector, "h" => :scalar))
        eu, eh = run(g)
        eu0, eh0 = run(_grid(geo))                              # today: R1T0 u, R1T1 h for all k
        @test eu <= 1.05 * eu0 && eh <= 1.05 * eh0
        b = g.params.b_iDim
        for k in 2:3, part in 2:3
            o = (2k - 3 + part) * b                              # (first vertical mode on RLR)
            s = Springsteel._wn_spline(g.ibasis, part, 3, k)
            a = CubicBSpline.SAtransform(s, g.spectral[(o + 1):(o + b), 3])
            sc = maximum(abs.(a))
            @test abs(CubicBSpline.SItransform(s.params, a, 0.0, 0)) < 1e-13 * sc
            @test abs(CubicBSpline.SItransform(s.params, a, 0.0, 1)) * XMAX < 1e-12 * sc
            su = Springsteel._wn_spline(g.ibasis, part, 1, k)
            au = CubicBSpline.SAtransform(su, g.spectral[(o + 1):(o + b), 1])
            @test abs(CubicBSpline.SItransform(su.params, au, 0.0, 0)) < 1e-13 * maximum(abs.(au))
        end
    end

    @testset "which spline each wavenumber uses" begin
        g = _grid("RL"; axis = Dict("u" => :vector, "h" => :scalar))
        ib = g.ibasis
        @test ib.data[1, 1].params.BCL == R1T0                   # u, m = 0
        @test ib.data[1, 3].params.BCL == R1T1                   # h, m = 0
        for part in 2:3
            @test Springsteel._wn_spline(ib, part, 1, 1).params.BCL == R1T1
            @test all(Springsteel._wn_spline(ib, part, 1, k).params.BCL == R1T0 for k in 2:g.params.iDim)
            @test Springsteel._wn_spline(ib, part, 3, 1).params.BCL == R1T0
            @test all(Springsteel._wn_spline(ib, part, 3, k).params.BCL == R2T10 for k in 2:g.params.iDim)
            # v sets nothing: its fits are the ordinary splines
            @test all(Springsteel._wn_spline(ib, part, 2, k) === ib.data[part, 2] for k in 1:g.params.iDim)
            # one spline (and buffer set) per distinct BC, shared by every wavenumber that has it
            @test length(unique(objectid, [Springsteel._wn_spline(ib, part, 3, k) for k in 1:g.params.iDim])) == 2
        end
        # BCL_wavenumber: an entry applies from its wavenumber up to the next; below the smallest
        # key the variable's BCL is kept
        g2 = _grid("RL"; bclw = Dict("h" => Dict(3 => R1T0, 5 => R0)))
        bcs = [Springsteel._wn_spline(g2.ibasis, 2, 3, k).params.BCL for k in 1:7]
        @test bcs == [R1T1, R1T1, R1T0, R1T0, R0, R0, R0]
        @test g2.ibasis.data[1, 3].params.BCL == R1T1
    end

    @testset "$geo: with i_weight = :radial" for geo in ("RL", "RLR")
        g = _grid(geo; axis = Dict("u" => :vector, "v" => :vector, "h" => :scalar), weight = :radial)
        e = _fill!(g, hscal)
        @test _err(g, e, 1) < 1e-12 && _err(g, e, 2) < 1e-12 && _err(g, e, 3) < 1e-12
    end

    @testset "$geo: with wavenumber_cut = :ring_zeros" for geo in ("RL", "RLZ", "RLR")
        g = _grid(geo; axis = Dict("u" => :vector, "v" => :vector, "h" => :scalar),
                  cut = Dict("default" => :ring_zeros))
        e = _fill!(g, hscal)
        # wavenumbers 0 and 1 are carried by every ring: the cross-axis flow is still exact
        @test _err(g, e, 1) < 1e-12 && _err(g, e, 2) < 1e-12
        # every wavenumber ≥ 2 spline has both the axis BC and the zeros at its non-carrying rings
        rm = g.ibasis.data[1, 1].mishPoints
        gp = g.params; K = gp.iDim
        b = gp.b_iDim
        for k in 2:6, part in 2:3
            s = Springsteel._wn_spline(g.ibasis, part, 3, k)
            @test s.params.BCL == R2T10 && s.params.zero_mish_left == k - 1
            o = (2k - 3 + part) * b                              # (first vertical mode)
            a = CubicBSpline.SAtransform(s, g.spectral[(o + 1):(o + b), 3])
            sc = maximum(abs.(a)) + 1e-300
            @test maximum(abs.(CubicBSpline.SItransform(s.params, a, rm[1:(k - 1)], 0))) < 1e-12 * sc
            @test abs(CubicBSpline.SItransform(s.params, a, 0.0, 0)) < 1e-12 * sc
            @test abs(CubicBSpline.SItransform(s.params, a, 0.0, 1)) * XMAX < 1e-11 * sc
        end
    end

    @testset "$geo: tiles carry the keys; the patch→tile path reproduces the patch" for geo in ("RL", "RLR")
        g = _grid(geo; axis = Dict("u" => :vector, "v" => :vector, "h" => :scalar),
                  cut = Dict("h" => :ring_zeros))
        _fill!(g, hscal)
        B = copy(g.spectral)
        tiles = calcTileSizes(g, 2)
        @test all(t.params.axis_regularity == g.params.axis_regularity for t in tiles)
        tp = getGridpoints(g)
        shared = SharedArray{Float64}(size(B)); shared .= B
        for t in tiles
            splineTransform!(shared, g, t)
            tileTransform!(shared, t, t.physical, t.spectral)
            ttp = getGridpoints(t)
            rows = [findfirst(i -> tp[i, :] == ttp[j, :], 1:size(tp, 1)) for j in 1:size(ttp, 1)]
            @test maximum(abs.(t.physical[:, :, 1] .- g.physical[rows, :, 1])) < 1e-11
        end
    end

    @testset "$geo: unset, empty and :none are the transform without the keys, bitwise" for
            geo in ("RL", "RLZ", "RLR")
        gd = _grid(geo)
        variants = (_grid(geo; axis = Dict{String,Symbol}()),
                    _grid(geo; axis = Dict("default" => :none)),
                    _grid(geo; bclw = Dict{String,Dict{Int,Any}}()),
                    _grid(geo; bclw = Dict("u" => Dict{Int,Any}())))
        ed = _fill!(gd, hscal)
        for g in variants
            @test isempty(g.ibasis.wn)
            @test all(a === b || (a.params == b.params) for (a, b) in zip(gd.ibasis.data, g.ibasis.data))
            _fill!(g, hscal)
            @test g.spectral == gd.spectral && g.physical == gd.physical
            if geo == "RL"
                @test regularGridTransform(g, [100.0, 5.0e3], [0.0, 1.0, 2.5]) ==
                      regularGridTransform(gd, [100.0, 5.0e3], [0.0, 1.0, 2.5])
            end
        end
    end

    @testset "multipatch chain: the keys go to the axis patch; the outer patch stays ordinary" begin
        config = Dict{Symbol,Any}(
            :topology   => :chain,
            :geometry   => "RL",
            :boundaries => [0.0, 12.0e3, 24.0e3],
            :cells      => 8,
            :vars       => Dict("u" => 1, "v" => 2),
            :BCL        => Dict("u" => R1T0, "v" => R1T0),
            :BCR        => Dict("u" => R0, "v" => R0),
            :axis_regularity => Dict("u" => :vector, "v" => :vector),
            :wavenumber_cut  => Dict("default" => :ring_zeros))
        mg = createMultiGrid(config)
        p1, p2 = mg.mpg.patches
        @test p1.params.axis_regularity == config[:axis_regularity] && !isempty(p1.ibasis.wn)
        @test isempty(p2.params.axis_regularity) && isempty(p2.ibasis.wn)
        for p in mg.mpg.patches
            pts = getGridpoints(p)
            for i in 1:size(pts, 1)
                p.physical[i, 1, 1] = U * cos(pts[i, 2] - λ0)
                p.physical[i, 2, 1] = -U * sin(pts[i, 2] - λ0)
            end
        end
        spectralTransform!(mg)
        multiGridTransform!(mg)
        for p in mg.mpg.patches
            pts = getGridpoints(p)
            @test maximum(abs(p.physical[i, 1, 1] - U * cos(pts[i, 2] - λ0)) for i in 1:size(pts, 1)) < 1e-10 * U
        end
    end

    @testset "refusals" begin
        @test_throws ArgumentError _grid("RL"; axis = Dict("u" => :vector), bclw = Dict("u" => Dict(1 => R1T1)))
        @test_throws ArgumentError _grid("RL"; axis = Dict("u" => :tensor))
        @test_throws ArgumentError _grid("RL"; bclw = Dict("u" => Dict(-1 => R1T1)))
        @test_throws ArgumentError _grid("RL"; bclw = Dict("u" => Dict(1 => DirichletBC(1.0))))
        @test_throws ArgumentError _grid("RL"; bclw = Dict("u" => Dict(1 => R3X)))
        @test_throws ArgumentError _grid("RL"; bclw = Dict("u" => Dict(1 => CubicBSpline.PERIODIC)))
        @test_throws ArgumentError _grid("RL"; bcl = Dict("u" => R3X, "v" => R1T0, "h" => R1T1),
                                        axis = Dict("u" => :vector))
        @test_throws ArgumentError createGrid(SpringsteelGridParameters(geometry = "R", iMin = 0.0,
            iMax = XMAX, num_cells = NC, vars = Dict("a" => 1), axis_regularity = Dict("a" => :scalar)))
        @test_throws ArgumentError createGrid(SpringsteelGridParameters(geometry = "SLR", iMin = 0.2,
            iMax = 2.9, num_cells = NC, kMin = 0.0, kMax = 1.0, num_cells_k = 4, vars = Dict("a" => 1),
            BCL_wavenumber = Dict("a" => Dict(1 => R1T1))))
    end
end
