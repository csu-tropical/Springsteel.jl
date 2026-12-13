@testset "Grid Relocation" begin

    # ── Test helpers ──────────────────────────────────────────────────────

    function make_rl_vortex(nc=10)
        gp = SpringsteelGridParameters(geometry="RL", iMin=0.0, iMax=10.0,
            num_cells=nc, vars=Dict("u"=>1),
            BCL=Dict("u"=>CubicBSpline.R0), BCR=Dict("u"=>CubicBSpline.R0),
            max_wavenumber=Dict("default"=>-1))
        g = createGrid(gp)
        pts = getGridpoints(g)
        for i in 1:size(pts, 1)
            r = pts[i, 1]
            g.physical[i, 1, 1] = exp(-r^2 / 4.0)
        end
        spectralTransform!(g)
        gridTransform!(g)
        return g
    end

    function make_rlz_vortex(nc=10, kDim=8)
        gp = SpringsteelGridParameters(geometry="RLZ", iMin=0.0, iMax=10.0,
            kMin=0.0, kMax=5.0, num_cells=nc, kDim=kDim,
            vars=Dict("u"=>1),
            BCL=Dict("u"=>CubicBSpline.R0), BCR=Dict("u"=>CubicBSpline.R0),
            BCB=Dict("u"=>Chebyshev.R0), BCT=Dict("u"=>Chebyshev.R0),
            max_wavenumber=Dict("default"=>-1))
        g = createGrid(gp)
        pts = getGridpoints(g)
        for i in 1:size(pts, 1)
            r = pts[i, 1]
            z = pts[i, 3]
            g.physical[i, 1, 1] = exp(-r^2 / 4.0) * cos(π * z / 5.0)
        end
        spectralTransform!(g)
        gridTransform!(g)
        return g
    end

    # ── RL basic relocation ───────────────────────────────────────────────

    @testset "RL relocate_grid basic" begin
        g = make_rl_vortex()
        g2 = relocate_grid(g, (0.5, 0.0); boundary=:azimuthal_mean)

        @test size(g2.physical) == size(g.physical)
        @test size(g2.spectral) == size(g.spectral)
        @test maximum(g2.physical[:, 1, 1]) > 0.0
        @test !any(isnan, g2.physical[:, 1, 1])
    end

    @testset "RL relocate_grid! in-place" begin
        g = make_rl_vortex()
        g_copy = createGrid(g.params)
        g_copy.physical .= g.physical
        g_copy.spectral .= g.spectral

        g2 = relocate_grid(g, (0.5, 0.0))
        ret = relocate_grid!(g_copy, (0.5, 0.0))

        @test ret === g_copy
        @test g2.physical[:, 1, 1] ≈ g_copy.physical[:, 1, 1] atol=1e-12
    end

    @testset "RL round-trip" begin
        g = make_rl_vortex(15)
        orig_phys = copy(g.physical[:, 1, 1])

        g2 = relocate_grid(g, (0.3, 0.2); boundary=:azimuthal_mean)
        g3 = relocate_grid(g2, (-0.3, -0.2); boundary=:azimuthal_mean)

        inner_mask = getGridpoints(g3)[:, 1] .< 8.0
        err = maximum(abs.(g3.physical[inner_mask, 1, 1] .- orig_phys[inner_mask]))
        @test err < 0.2
    end

    @testset "RL azimuthal mean preservation" begin
        g = make_rl_vortex(15)
        g2 = relocate_grid(g, (0.1, 0.0); boundary=:azimuthal_mean)

        pts = getGridpoints(g)
        pts2 = getGridpoints(g2)

        safe_r = 0.5 * g.params.iMax
        inner_mask = pts[:, 1] .< safe_r
        inner_mask2 = pts2[:, 1] .< safe_r

        mean_orig = sum(g.physical[inner_mask, 1, 1]) / count(inner_mask)
        mean_reloc = sum(g2.physical[inner_mask2, 1, 1]) / count(inner_mask2)

        @test abs(mean_orig - mean_reloc) / abs(mean_orig) < 0.1
    end

    # ── Boundary strategies ───────────────────────────────────────────────

    @testset "RL boundary :nan" begin
        g = make_rl_vortex()
        g2 = relocate_grid(g, (8.0, 0.0); boundary=:nan)
        @test any(isnan, g2.physical[:, 1, 1])
    end

    @testset "RL boundary :nearest" begin
        g = make_rl_vortex()
        g2 = relocate_grid(g, (8.0, 0.0); boundary=:nearest)
        @test !any(isnan, g2.physical[:, 1, 1])
    end

    @testset "RL boundary :azimuthal_mean" begin
        g = make_rl_vortex()
        g2 = relocate_grid(g, (8.0, 0.0); boundary=:azimuthal_mean)
        @test !any(isnan, g2.physical[:, 1, 1])
    end

    @testset "RL boundary :bc_respecting error on R0" begin
        g = make_rl_vortex()
        @test_throws ArgumentError relocate_grid(g, (8.0, 0.0); boundary=:bc_respecting)
    end

    @testset "RL boundary :bc_respecting with Dirichlet" begin
        gp = SpringsteelGridParameters(geometry="RL", iMin=0.0, iMax=10.0,
            num_cells=10, vars=Dict("u"=>1),
            BCL=Dict("u"=>CubicBSpline.R0),
            BCR=Dict("u"=>CubicBSpline.R1T0),
            max_wavenumber=Dict("default"=>-1))
        g = createGrid(gp)
        pts = getGridpoints(g)
        for i in 1:size(pts, 1)
            g.physical[i, 1, 1] = exp(-pts[i, 1]^2 / 4.0)
        end
        spectralTransform!(g)
        gridTransform!(g)
        g2 = relocate_grid(g, (8.0, 0.0); boundary=:bc_respecting)
        @test !any(isnan, g2.physical[:, 1, 1])
    end

    # ── grid_center diagnostic ──────────────────────────────────────────

    @testset "grid_center default" begin
        g = make_rl_vortex()
        @test grid_center(g) == (0.0, 0.0)
    end

    @testset "grid_center after relocation" begin
        g = make_rl_vortex()
        relocate_grid!(g, (1.0, 2.0))
        @test grid_center(g) == (1.0, 2.0)
        relocate_grid!(g, (0.5, -0.5))
        @test grid_center(g) == (1.5, 1.5)
    end

    @testset "grid_center RLZ" begin
        g = make_rlz_vortex()
        relocate_grid!(g, (1.0, 0.0))
        @test grid_center(g) == (1.0, 0.0)
    end

    # ── Error paths ───────────────────────────────────────────────────────

    @testset "relocate_grid on unsupported geometry" begin
        gp = SpringsteelGridParameters(geometry="R", iMin=0.0, iMax=1.0,
            num_cells=10, vars=Dict("u"=>1),
            BCL=Dict("u"=>CubicBSpline.R0), BCR=Dict("u"=>CubicBSpline.R0))
        g = createGrid(gp)
        @test_throws ArgumentError relocate_grid(g, (0.1, 0.0))
        @test_throws ArgumentError relocate_grid!(g, (0.1, 0.0))
    end

    @testset "Unknown boundary strategy" begin
        g = make_rl_vortex()
        @test_throws ArgumentError relocate_grid(g, (0.1, 0.0); boundary=:invalid)
    end

    # ── RLZ relocation ────────────────────────────────────────────────────

    @testset "RLZ relocate_grid basic" begin
        g = make_rlz_vortex()
        g2 = relocate_grid(g, (0.5, 0.0); boundary=:azimuthal_mean)

        @test size(g2.physical) == size(g.physical)
        @test size(g2.spectral) == size(g.spectral)
        @test maximum(g2.physical[:, 1, 1]) > 0.0
        @test !any(isnan, g2.physical[:, 1, 1])
    end

    @testset "RLZ relocate_grid! in-place" begin
        g = make_rlz_vortex()
        g_copy = createGrid(g.params)
        g_copy.physical .= g.physical
        g_copy.spectral .= g.spectral

        g2 = relocate_grid(g, (0.5, 0.0))
        relocate_grid!(g_copy, (0.5, 0.0))

        @test g2.physical[:, 1, 1] ≈ g_copy.physical[:, 1, 1] atol=1e-12
    end

    @testset "RLZ round-trip" begin
        g = make_rlz_vortex(10, 8)
        orig_phys = copy(g.physical[:, 1, 1])

        g2 = relocate_grid(g, (0.3, 0.2); boundary=:azimuthal_mean)
        g3 = relocate_grid(g2, (-0.3, -0.2); boundary=:azimuthal_mean)

        pts = getGridpoints(g3)
        inner_mask = pts[:, 1] .< 8.0
        err = maximum(abs.(g3.physical[inner_mask, 1, 1] .- orig_phys[inner_mask]))
        @test err < 0.2
    end

    # ── R2: Conservation and taper ────────────────────────────────────────

    @testset "RL k=0 conservation (axisymmetric)" begin
        gp = SpringsteelGridParameters(geometry="RL", iMin=0.0, iMax=10.0,
            num_cells=15, vars=Dict("u"=>1),
            BCL=Dict("u"=>CubicBSpline.R0), BCR=Dict("u"=>CubicBSpline.R0),
            max_wavenumber=Dict("default"=>-1))
        g = createGrid(gp)
        pts = getGridpoints(g)
        for i in 1:size(pts, 1)
            g.physical[i, 1, 1] = exp(-pts[i, 1]^2 / 4.0)
        end
        spectralTransform!(g)
        gridTransform!(g)
        spec_orig = copy(g.spectral[:, 1])

        g2 = relocate_grid(g, (0.1, 0.0); boundary=:azimuthal_mean)
        b_iDim = gp.b_iDim
        k0_orig = spec_orig[1:b_iDim]
        k0_reloc = g2.spectral[1:b_iDim, 1]

        @test maximum(abs.(k0_orig .- k0_reloc)) < 0.01
    end

    @testset "RL taper smoothness" begin
        g = make_rl_vortex(15)
        g_no_taper = relocate_grid(g, (5.0, 0.0); boundary=:azimuthal_mean, taper_width=0)
        g_taper    = relocate_grid(g, (5.0, 0.0); boundary=:azimuthal_mean, taper_width=3)

        @test !any(isnan, g_taper.physical[:, 1, 1])
        @test size(g_taper.physical) == size(g_no_taper.physical)
    end

    @testset "RLZ taper" begin
        g = make_rlz_vortex()
        g_taper = relocate_grid(g, (5.0, 0.0); boundary=:azimuthal_mean, taper_width=2)
        @test !any(isnan, g_taper.physical[:, 1, 1])
    end

    @testset "RLZ boundary strategies" begin
        g = make_rlz_vortex()
        g_nan = relocate_grid(g, (8.0, 0.0); boundary=:nan)
        @test any(isnan, g_nan.physical[:, 1, 1])

        g_near = relocate_grid(g, (8.0, 0.0); boundary=:nearest)
        @test !any(isnan, g_near.physical[:, 1, 1])

        g_azm = relocate_grid(g, (8.0, 0.0); boundary=:azimuthal_mean)
        @test !any(isnan, g_azm.physical[:, 1, 1])
    end

    # ── R3: Multigrid embedding and relocation ─────────────────────────────

    @testset "RL chain relocation" begin
        config = Dict{Symbol, Any}(
            :topology   => :chain,
            :geometry   => "RL",
            :boundaries => [0.0, 5.0, 10.0],
            :cells      => 5,
            :vars       => Dict("u" => 1),
            :BCL        => Dict("u" => NaturalBC()),
            :BCR        => Dict("u" => NaturalBC()),
        )
        mg = createMultiGrid(config)

        for patch in mg.mpg.patches
            pts = getGridpoints(patch)
            for i in 1:size(pts, 1)
                patch.physical[i, 1, 1] = exp(-pts[i, 1]^2 / 4.0)
            end
            spectralTransform!(patch)
            gridTransform!(patch)
        end

        relocate_grid!(mg, (0.5, 0.0); boundary=:azimuthal_mean)

        for patch in mg.mpg.patches
            @test !any(isnan, patch.physical[:, 1, 1])
            @test maximum(patch.physical[:, 1, 1]) > 0.0
        end
    end

    @testset "RL chain embedded in RR with outer lookup" begin
        outer_gp = SpringsteelGridParameters(geometry="RR",
            iMin=-20.0, iMax=20.0, jMin=-20.0, jMax=20.0,
            num_cells=20, vars=Dict("u"=>1),
            BCL=Dict("u"=>CubicBSpline.R0), BCR=Dict("u"=>CubicBSpline.R0),
            BCD=Dict("u"=>CubicBSpline.R0), BCU=Dict("u"=>CubicBSpline.R0),
            max_wavenumber=Dict("default"=>0))
        outer = createGrid(outer_gp)
        pts_outer = getGridpoints(outer)
        for i in 1:size(pts_outer, 1)
            x, y = pts_outer[i, 1], pts_outer[i, 2]
            outer.physical[i, 1, 1] = exp(-(x^2 + y^2) / 16.0)
        end
        spectralTransform!(outer)
        gridTransform!(outer)

        config = Dict{Symbol, Any}(
            :topology   => :chain,
            :geometry   => "RL",
            :boundaries => [0.0, 5.0, 10.0],
            :cells      => 5,
            :vars       => Dict("u" => 1),
            :BCL        => Dict("u" => NaturalBC()),
            :BCR        => Dict("u" => NaturalBC()),
        )
        mg = createMultiGrid(config; embedded_in=outer)
        @test haskey(mg.config, :embedded_in)

        for patch in mg.mpg.patches
            pts = getGridpoints(patch)
            for i in 1:size(pts, 1)
                patch.physical[i, 1, 1] = exp(-pts[i, 1]^2 / 4.0)
            end
            spectralTransform!(patch)
            gridTransform!(patch)
        end

        relocate_grid!(mg, (8.0, 0.0); boundary=:azimuthal_mean)

        outermost = mg.mpg.patches[end]
        @test !any(isnan, outermost.physical[:, 1, 1])
    end

    @testset "Snap quantization" begin
        outer_gp = SpringsteelGridParameters(geometry="RR",
            iMin=-20.0, iMax=20.0, jMin=-20.0, jMax=20.0,
            num_cells=10, vars=Dict("u"=>1),
            BCL=Dict("u"=>CubicBSpline.R0), BCR=Dict("u"=>CubicBSpline.R0),
            BCD=Dict("u"=>CubicBSpline.R0), BCU=Dict("u"=>CubicBSpline.R0),
            max_wavenumber=Dict("default"=>0))
        outer = createGrid(outer_gp)

        config = Dict{Symbol, Any}(
            :topology   => :chain,
            :geometry   => "RL",
            :boundaries => [0.0, 5.0, 10.0],
            :cells      => 5,
            :vars       => Dict("u" => 1),
            :BCL        => Dict("u" => NaturalBC()),
            :BCR        => Dict("u" => NaturalBC()),
        )
        mg = createMultiGrid(config; embedded_in=outer)

        dx, dy = Springsteel._compute_snap_quantum(outer)
        @test dx ≈ 4.0
        @test dy ≈ 4.0

        for patch in mg.mpg.patches
            pts = getGridpoints(patch)
            for i in 1:size(pts, 1)
                patch.physical[i, 1, 1] = exp(-pts[i, 1]^2 / 4.0)
            end
            spectralTransform!(patch)
            gridTransform!(patch)
        end

        relocate_grid!(mg, (1.5, 0.7); snap=:auto)
        @test !any(isnan, mg.mpg.patches[1].physical[:, 1, 1])
    end

    @testset "snap=:outer_nodes error without embedding" begin
        config = Dict{Symbol, Any}(
            :topology   => :chain,
            :geometry   => "RL",
            :boundaries => [0.0, 5.0, 10.0],
            :cells      => 5,
            :vars       => Dict("u" => 1),
            :BCL        => Dict("u" => NaturalBC()),
            :BCR        => Dict("u" => NaturalBC()),
        )
        mg = createMultiGrid(config)
        @test_throws ArgumentError relocate_grid!(mg, (1.0, 0.0); snap=:outer_nodes)
    end

    # ── Sine (odd-in-λ) terms of the fast relocation paths ────────────────
    #
    # The rings are FFTW half-complex: the sine slot of wavenumber k holds MINUS the sine
    # amplitude (ring transform of sin λ gives -1/2 there), so the synthesis is
    # a_0 + 2 Σ_k (a^c_k cos kλ − a^s_k sin kλ), as in evaluate_unstructured,
    # evaluate_grid_points and regularGridTransform. The RL and RLZ fast paths added the
    # sine term, so they evaluated the source at (x, −y): invisible for the axisymmetric
    # and x-shift-only tests above. These fields are odd in y, and are checked against the
    # analytic Cartesian field at the shifted points, in the value and derivative slots.
    @testset "Relocation sine terms (fields odd in y)" begin
        # P: a Cartesian polynomial (zero shift: no point leaves the domain). H: the same
        # polynomial under a Gaussian that is 2e-6 at r = 9, so the out-of-bounds fill of a
        # shifted grid (the k = 0 mean) matches the field and the whole grid can be checked.
        P(x, y)  = 1.0 + 0.3x - 0.2y + 0.02x * y
        Px(x, y) = 0.3 + 0.02y
        Py(x, y) = -0.2 + 0.02x
        σ2 = 6.25
        W(x, y)  = exp(-(x^2 + y^2) / σ2)
        H(x, y)  = P(x, y) * W(x, y)
        Hx(x, y) = (Px(x, y) - 2x / σ2 * P(x, y)) * W(x, y)
        Hy(x, y) = (Py(x, y) - 2y / σ2 * P(x, y)) * W(x, y)
        R = 10.0
        function make_cart(geo, f; nc = 10)
            kz = geo == "RL" ? (;) :
                (; kMin = 0.0, kMax = 1.0, kDim = 6,
                   BCB = Dict("default" => Chebyshev.R0), BCT = Dict("default" => Chebyshev.R0))
            g = createGrid(SpringsteelGridParameters(; geometry = geo, iMin = 0.0, iMax = R,
                num_cells = nc, vars = Dict("a" => 1),
                BCL = Dict("default" => CubicBSpline.R0), BCR = Dict("default" => CubicBSpline.R0),
                kz...))
            pts = getGridpoints(g)
            for i in 1:size(pts, 1)
                g.physical[i, 1, 1] = f(pts[i, 1] * cos(pts[i, 2]), pts[i, 1] * sin(pts[i, 2]))
            end
            spectralTransform!(g)
            gridTransform!(g)
            return g
        end
        # Exact value, ∂r, ∂λ at the target points of the field read at the shifted point
        function shifted_exact(g, sh, f, fx, fy)
            pts = getGridpoints(g)
            n = size(pts, 1)
            v = zeros(n); vr = zeros(n); vl = zeros(n)
            for i in 1:n
                r, l = pts[i, 1], pts[i, 2]
                x = r * cos(l) + sh[1];  y = r * sin(l) + sh[2]
                v[i]  = f(x, y)
                vr[i] = fx(x, y) * cos(l) + fy(x, y) * sin(l)
                vl[i] = -fx(x, y) * r * sin(l) + fy(x, y) * r * cos(l)
            end
            return v, vr, vl
        end

        for geo in ("RL", "RLZ")
            @testset "$geo zero shift reproduces the field" begin
                g = make_cart(geo, P)
                # a zero shift reads the grid's own values back (evaluation at the mish
                # points is exact to rounding) and refits them, so it must equal one more
                # transform round trip of the grid; the refit itself moves the values 9e-6
                g2 = relocate_grid(g, (0.0, 0.0))
                refit = deepcopy(g)
                spectralTransform!(refit)
                gridTransform!(refit)
                @test maximum(abs.(g2.physical .- refit.physical)) < 1e-10
                v, _, _ = shifted_exact(g, (0.0, 0.0), P, Px, Py)
                @test maximum(abs.(g2.physical[:, 1, 1] .- v)) < 1e-3
            end

            for sh in ((0.7, -0.4), (-0.5, 0.9))
                @testset "$geo shift $sh against the analytic field" begin
                    g = make_cart(geo, H; nc = 20)
                    g2 = relocate_grid(g, sh; boundary = :azimuthal_mean)
                    v, vr, vl = shifted_exact(g2, sh, H, Hx, Hy)
                    # spline accuracy of this field on 20 cells: a direct fit of the exact
                    # shifted values errs by 9e-4, 2e-2, 9e-4 in value, ∂r, ∂λ (the sine
                    # sign error was O(1) in each)
                    @test maximum(abs.(g2.physical[:, 1, 1] .- v))  < 3e-3
                    @test maximum(abs.(g2.physical[:, 1, 2] .- vr)) < 6e-2
                    @test maximum(abs.(g2.physical[:, 1, 4] .- vl)) < 3e-3

                    # the in-place form is the same path
                    g3 = make_cart(geo, H; nc = 20)
                    relocate_grid!(g3, sh; boundary = :azimuthal_mean)
                    @test g3.physical[:, 1, 1] ≈ g2.physical[:, 1, 1] atol = 1e-12

                    # the fast path agrees with the evaluate_unstructured path (_relocate_core!)
                    slow = createGrid(g.params)
                    Springsteel._relocate_core!(slow, g, sh; boundary = :azimuthal_mean,
                                                out_of_bounds = :nan)
                    # (they differ only in the out-of-bounds fill radius: measured 1e-6)
                    @test maximum(abs.(g2.physical[:, 1, 1] .- slow.physical[:, 1, 1])) < 1e-5

                    # and with a fit of the exact shifted values, in every horizontal slot
                    # (value, ∂r, ∂²r, ∂λ, ∂²λ; measured up to 3.3e-4, 1.3e-3, 7.1e-3, 9.2e-4, 4.8e-3)
                    tol_ideal = (3e-3, 5e-3, 3e-2, 3e-3, 2e-2)
                    ideal = createGrid(g.params)
                    ideal.physical[:, 1, 1] .= v
                    spectralTransform!(ideal)
                    gridTransform!(ideal)
                    for d in 1:5
                        @test maximum(abs.(g2.physical[:, 1, d] .- ideal.physical[:, 1, d])) < tol_ideal[d]
                    end
                end
            end
        end

        @testset "RL chain: patches with patchOffsetL > 0, zero shift" begin
            config = Dict{Symbol, Any}(
                :topology   => :chain,
                :geometry   => "RL",
                :boundaries => [0.0, 5.0, 10.0],
                :cells      => 5,
                :vars       => Dict("u" => 1),
                :BCL        => Dict("u" => NaturalBC()),
                :BCR        => Dict("u" => NaturalBC()),
            )
            mg = createMultiGrid(config)
            @test mg.mpg.patches[end].params.patchOffsetL > 0
            for patch in mg.mpg.patches
                pts = getGridpoints(patch)
                for i in 1:size(pts, 1)
                    patch.physical[i, 1, 1] = P(pts[i, 1] * cos(pts[i, 2]), pts[i, 1] * sin(pts[i, 2]))
                end
                spectralTransform!(patch)
                gridTransform!(patch)
            end
            # reference: one more transform round trip of each patch (uncoupled here, so
            # the outer patch's refit alone moves its values by 0.15)
            refits = [deepcopy(patch) for patch in mg.mpg.patches]
            for q in refits
                spectralTransform!(q)
                gridTransform!(q)
            end
            relocate_grid!(mg, (0.0, 0.0))
            for (p, patch) in enumerate(mg.mpg.patches)
                @test maximum(abs.(patch.physical .- refits[p].physical)) < 1e-10
            end
        end
    end

    # ── Out-of-bounds fill: RLZ level by level equals RL ───────────────────
    #
    # A field linear in z (exact in the Chebyshev column) relocated on RLZ must equal, at
    # every level, the RL relocation of its horizontal part times the level's factor, for
    # every boundary option. The RLZ fast path left the radial values of out-of-bounds points
    # at zero, so `:azimuthal_mean` and `:nearest` filled 0 where RL evaluates the source at
    # the clamped radius.
    @testset "RLZ out-of-bounds fill matches RL level by level" begin
        # The field does not vanish at iMax (so the fill value matters), except for
        # `:bc_respecting`, which needs a non-free outer BC (R1T0) and a field that obeys it.
        R = 10.0
        Pp(x, y) = 1.0 + 0.3x - 0.2y + 0.02x * y
        gz(z) = 1.0 + 0.5z
        function make_pair(bcr)
            Pq = bcr == CubicBSpline.R0 ? Pp : (x, y) -> Pp(x, y) * (R^2 - x^2 - y^2) / R^2
            bc = (; iMin = 0.0, iMax = R, num_cells = 10, vars = Dict("a" => 1),
                    BCL = Dict("default" => CubicBSpline.R0),
                    BCR = Dict("default" => bcr))
            g1 = createGrid(SpringsteelGridParameters(; geometry = "RL", bc...))
            g3 = createGrid(SpringsteelGridParameters(; geometry = "RLZ", bc...,
                    kMin = 0.0, kMax = 1.0, kDim = 6,
                    BCB = Dict("default" => Chebyshev.R0), BCT = Dict("default" => Chebyshev.R0)))
            p1 = getGridpoints(g1)
            for i in 1:size(p1, 1)
                g1.physical[i, 1, 1] = Pq(p1[i, 1] * cos(p1[i, 2]), p1[i, 1] * sin(p1[i, 2]))
            end
            p3 = getGridpoints(g3)
            for i in 1:size(p3, 1)
                g3.physical[i, 1, 1] = Pq(p3[i, 1] * cos(p3[i, 2]), p3[i, 1] * sin(p3[i, 2])) *
                                       gz(p3[i, 3])
            end
            spectralTransform!(g1); gridTransform!(g1)
            spectralTransform!(g3); gridTransform!(g3)
            return g1, g3
        end
        sh = (3.0, -2.0)
        for (bnd, tw) in ((:nan, 0), (:nearest, 0), (:azimuthal_mean, 0),
                          (:nearest, 2), (:azimuthal_mean, 2), (:bc_respecting, 0))
            @testset "$bnd, taper_width = $tw" begin
                g1, g3 = make_pair(bnd == :bc_respecting ? CubicBSpline.R1T0 : CubicBSpline.R0)
                r1 = relocate_grid(g1, sh; boundary = bnd, taper_width = tw)
                r3 = relocate_grid(g3, sh; boundary = bnd, taper_width = tw)
                nz = g3.params.kDim
                zs = g3.kbasis.data[1].mishPoints
                V3 = reshape(r3.physical[:, 1, 1], nz, :)
                @test size(V3, 2) == size(r1.physical, 1)
                if bnd == :nan
                    # NaN enters the refit, so both grids are NaN wherever the other is
                    @test all(isnan.(V3) .== isnan.(r1.physical[:, 1, 1]'))
                    @test any(isnan, V3)
                else
                    @test !any(isnan, V3)
                    err = maximum(abs(V3[z, h] - r1.physical[h, 1, 1] * gz(zs[z]))
                                  for z in 1:nz, h in 1:size(V3, 2))
                    # measured 9e-15 at most (6.6 for `:nearest`, 1.7 for `:azimuthal_mean`
                    # before the fix)
                    @test err < 1e-12
                end
            end
        end
    end

    @testset "relocate_grid (non-mutating) error on multigrid" begin
        config = Dict{Symbol, Any}(
            :topology   => :chain,
            :geometry   => "RL",
            :boundaries => [0.0, 5.0, 10.0],
            :cells      => 5,
            :vars       => Dict("u" => 1),
            :BCL        => Dict("u" => NaturalBC()),
            :BCR        => Dict("u" => NaturalBC()),
        )
        mg = createMultiGrid(config)
        @test_throws ArgumentError relocate_grid(mg, (1.0, 0.0))
    end

    # ── RLR relocation (spline radius × Fourier azimuth × spline vertical) ─
    #
    # A purely horizontal shift: the source is read at the shifted column, its vertical
    # B-spline coefficients pass through the vertical SA/SI evaluation unchanged in shape,
    # and the result is refit by the grid's own transform.
    @testset "RLR relocation" begin
        R = 10.0
        σ2 = 6.25
        P(x, y)  = 1.0 + 0.3x - 0.2y + 0.02x * y
        Px(x, y) = 0.3 + 0.02y
        Py(x, y) = -0.2 + 0.02x
        W(x, y)  = exp(-(x^2 + y^2) / σ2)
        # Non-separable in z and odd in y; (value, ∂x, ∂y, ∂z)
        function Ha(x, y, z)
            w = W(x, y); q = P(x, y) * (1 + 0.5z) + 0.4y * z^2
            return (w * q,
                    w * (Px(x, y) * (1 + 0.5z)) - 2x / σ2 * w * q,
                    w * (Py(x, y) * (1 + 0.5z) + 0.4z^2) - 2y / σ2 * w * q,
                    w * (0.5P(x, y) + 0.8y * z))
        end
        # Second variable, zero at z = 0 (R1T0 bottom BC) with a stronger vertical filter
        function Hb(x, y, z)
            v, vx, vy, vz = Ha(x, y, z)
            return (z * v, z * vx, z * vy, v + z * vz)
        end
        rlr_kw(; nc = 10, bcr = CubicBSpline.R0, extra...) = (; geometry = "RLR",
            iMin = 0.0, iMax = R, num_cells = nc, kMin = 0.0, kMax = 1.0, num_cells_k = 4,
            vars = Dict("a" => 1, "b" => 2), l_q = Dict("default" => 2.0, "b_k" => 3.0),
            BCL = Dict("default" => CubicBSpline.R0), BCR = Dict("default" => bcr),
            BCB = Dict("default" => CubicBSpline.R0, "b" => CubicBSpline.R1T0),
            BCT = Dict("default" => CubicBSpline.R0), extra...)
        function fill!_(g, fs, sh = (0.0, 0.0))
            pts = getGridpoints(g)
            for (v, f) in enumerate(fs), i in 1:size(pts, 1)
                r, l, z = pts[i, 1], pts[i, 2], pts[i, 3]
                g.physical[i, v, 1] = f(r * cos(l) + sh[1], r * sin(l) + sh[2], z)[1]
            end
            spectralTransform!(g)
            gridTransform!(g)
            return g
        end
        function roundtrip(g)
            q = deepcopy(g)
            spectralTransform!(q)
            gridTransform!(q)
            return q
        end

        @testset "zero shift equals a transform round trip (all slots, both variables)" begin
            for extra in ((;), (; wavenumber_cut = Dict("default" => :ring_zeros)),
                          (; axis_regularity = Dict("a" => :scalar, "b" => :scalar)),
                          (; max_wavenumber = Dict("default" => 3)))
                g = fill!_(createGrid(SpringsteelGridParameters(; rlr_kw(; extra...)...)), (Ha, Hb))
                ref = roundtrip(g)
                g2 = relocate_grid(g, (0.0, 0.0))
                @test size(g2.physical, 3) == 7
                @test maximum(abs.(g2.physical .- ref.physical)) < 1e-10
                relocate_grid!(g, (0.0, 0.0))
                @test maximum(abs.(g.physical .- ref.physical)) < 1e-10
            end
        end

        # measured maxima of |relocated − direct fit| per slot: a 4.4e-4, 1.5e-3, 8.1e-3,
        # 1.8e-3, 1.0e-2, 5.1e-4, 6.3e-4; b 1.9e-3, 2.6e-3, 8.0e-3, 2.9e-3, 9.0e-3, 2.4e-2, 0.10
        TOL_ID = ((1.1e-3, 3.8e-3, 2.0e-2, 4.5e-3, 2.5e-2, 1.3e-3, 1.6e-3),
                  (4.7e-3, 6.5e-3, 2.0e-2, 7.4e-3, 2.3e-2, 6.0e-2, 0.26))
        for sh in ((0.7, -0.4), (-0.5, 0.9))
            @testset "shift $sh: analytic, direct fit, slow path, in place" begin
                g = fill!_(createGrid(SpringsteelGridParameters(; rlr_kw(; nc = 20)...)), (Ha, Hb))
                g2 = relocate_grid(g, sh; boundary = :azimuthal_mean)
                ideal = fill!_(createGrid(g.params), (Ha, Hb), sh)
                pts = getGridpoints(g2)
                for (v, f) in enumerate((Ha, Hb))
                    ex = zeros(size(pts, 1), 4)       # value, ∂r, ∂λ, ∂z
                    for i in 1:size(pts, 1)
                        r, l, z = pts[i, 1], pts[i, 2], pts[i, 3]
                        h, hx, hy, hz = f(r * cos(l) + sh[1], r * sin(l) + sh[2], z)
                        ex[i, :] .= (h, hx * cos(l) + hy * sin(l),
                                     -hx * r * sin(l) + hy * r * cos(l), hz)
                    end
                    # Against the analytic field the relocation (a refit of the source fit)
                    # must stay within 3x the error of a direct fit of the exact shifted
                    # values (measured ratio 0.7-2.3; "b" has the stronger vertical filter,
                    # which the relocation applies twice: ∂z 0.079 against 0.055)
                    for (c, slot) in enumerate((1, 2, 4, 6))
                        e_rel = maximum(abs.(g2.physical[:, v, slot] .- ex[:, c]))
                        e_fit = maximum(abs.(ideal.physical[:, v, slot] .- ex[:, c]))
                        @test e_rel < 3 * e_fit
                    end
                    # and against that direct fit in every slot (value, ∂r, ∂²r, ∂λ, ∂²λ, ∂z,
                    # ∂²z), at 2.5x the largest difference measured over both shifts
                    for d in 1:7
                        @test maximum(abs.(g2.physical[:, v, d] .- ideal.physical[:, v, d])) < TOL_ID[v][d]
                    end
                end
                # fast and slow paths differ only in the out-of-bounds fill radius (measured
                # 1.4e-7 and 9.5e-7 on 10 cells, 8.9e-7 and 1.3e-6 on 20). Compared on the
                # 10-cell grid: the per-point slow path costs 8x as much on 20 cells.
                g10 = fill!_(createGrid(SpringsteelGridParameters(; rlr_kw()...)), (Ha, Hb))
                fast10 = relocate_grid(g10, sh; boundary = :azimuthal_mean)
                slow = createGrid(g10.params)
                Springsteel._relocate_core!(slow, g10, sh; boundary = :azimuthal_mean,
                                            out_of_bounds = :nan)
                @test maximum(abs.(fast10.physical[:, :, 1] .- slow.physical[:, :, 1])) < 1e-5
                g3 = deepcopy(g)
                relocate_grid!(g3, sh; boundary = :azimuthal_mean)
                @test g3.physical ≈ g2.physical atol = 1e-12
                @test grid_center(g3) == sh
            end
        end

        # Separable fields: the RLR relocation must be the RL relocation of the horizontal
        # part times the vertical profile carried through the vertical transform, for every
        # boundary option (fast and slow paths), to rounding.
        ga(z) = 1.0 + 0.5z + 0.3z^2 - 0.2z^3
        gb(z) = z * (1.0 - 0.4z)
        Pq(x, y) = P(x, y) * (R^2 - x^2 - y^2) / R^2
        # vertical profile after the source fit (SB → SA → SI) and one more refit
        function vprofile(g, v, gfun)
            k = deepcopy(g.kbasis.data[v])
            k.uMish .= gfun.(k.mishPoints)
            for _ in 1:2
                SBtransform!(k); SAtransform!(k); SItransform!(k)
            end
            return copy(k.uMish)
        end
        function separable_pair(bcr; embedded = false)
            hf = bcr == CubicBSpline.R0 ? P : Pq
            g3 = createGrid(SpringsteelGridParameters(; rlr_kw(; bcr = bcr)...))
            g1 = createGrid(SpringsteelGridParameters(; geometry = "RL", iMin = 0.0, iMax = R,
                    num_cells = 10, vars = Dict("a" => 1, "b" => 2),
                    BCL = Dict("default" => CubicBSpline.R0), BCR = Dict("default" => bcr)))
            fill!_(g3, ((x, y, z) -> (hf(x, y) * ga(z),), (x, y, z) -> (hf(x, y) * gb(z),)))
            p1 = getGridpoints(g1)
            for v in 1:2, i in 1:size(p1, 1)
                g1.physical[i, v, 1] = hf(p1[i, 1] * cos(p1[i, 2]), p1[i, 1] * sin(p1[i, 2]))
            end
            spectralTransform!(g1); gridTransform!(g1)
            return g1, g3
        end
        function check_separable(r1, r3)
            nz = r3.params.kDim
            for (v, gfun) in enumerate((ga, gb))
                prof = vprofile(r3, v, gfun)
                V3 = reshape(r3.physical[:, v, 1], nz, :)
                if any(isnan, r1.physical[:, v, 1])
                    @test all(isnan.(V3) .== isnan.(r1.physical[:, v, 1]'))
                else
                    @test !any(isnan, V3)
                    @test maximum(abs(V3[z, h] - r1.physical[h, v, 1] * prof[z])
                                  for z in 1:nz, h in 1:size(V3, 2)) < 1e-12
                end
            end
        end
        for (bnd, tw) in ((:nan, 0), (:nearest, 0), (:azimuthal_mean, 0),
                          (:nearest, 2), (:azimuthal_mean, 2), (:bc_respecting, 0))
            @testset "separable field equals RL ⊗ vertical profile: $bnd, taper_width = $tw" begin
                g1, g3 = separable_pair(bnd == :bc_respecting ? CubicBSpline.R1T0 : CubicBSpline.R0)
                r1 = relocate_grid(g1, (3.0, -2.0); boundary = bnd, taper_width = tw)
                r3 = relocate_grid(g3, (3.0, -2.0); boundary = bnd, taper_width = tw)
                check_separable(r1, r3)
            end
        end

        @testset "boundary options on RLR" begin
            g = fill!_(createGrid(SpringsteelGridParameters(; rlr_kw()...)), (Ha, Hb))
            @test any(isnan, relocate_grid(g, (8.0, 0.0); boundary = :nan).physical[:, 1, 1])
            for bnd in (:nearest, :azimuthal_mean)
                @test !any(isnan, relocate_grid(g, (8.0, 0.0); boundary = bnd).physical)
            end
            @test_throws ArgumentError relocate_grid(g, (8.0, 0.0); boundary = :bc_respecting)
            @test_throws ArgumentError relocate_grid(g, (0.1, 0.0); boundary = :invalid)
        end

        # Chains: the inner patch takes the fast path, the offset outer patch too (or the
        # outer-environment lookup when embedded); compared with the RL chain ⊗ profile.
        function chain_pair(; embedded)
            base = Dict{Symbol, Any}(:topology => :chain, :boundaries => [0.0, 5.0, 10.0],
                :cells => 5, :vars => Dict("a" => 1, "b" => 2),
                :BCL => Dict("a" => NaturalBC(), "b" => NaturalBC()),
                :BCR => Dict("a" => NaturalBC(), "b" => NaturalBC()))
            c1 = merge(base, Dict{Symbol, Any}(:geometry => "RL"))
            c3 = merge(base, Dict{Symbol, Any}(:geometry => "RLR", :kMin => 0.0, :kMax => 1.0,
                :num_cells_k => 4, :l_q => Dict("default" => 2.0, "b_k" => 3.0),
                :BCB => Dict("a" => CubicBSpline.R0, "b" => CubicBSpline.R1T0),
                :BCT => Dict("a" => CubicBSpline.R0, "b" => CubicBSpline.R0)))
            o1 = o3 = nothing
            if embedded
                okw = (; iMin = -20.0, iMax = 20.0, jMin = -20.0, jMax = 20.0, num_cells = 20,
                         vars = Dict("a" => 1, "b" => 2),
                         BCL = Dict("default" => CubicBSpline.R0), BCR = Dict("default" => CubicBSpline.R0),
                         BCD = Dict("default" => CubicBSpline.R0), BCU = Dict("default" => CubicBSpline.R0))
                o1 = createGrid(SpringsteelGridParameters(; geometry = "RR", okw...))
                o3 = createGrid(SpringsteelGridParameters(; geometry = "RRR", okw...,
                        kMin = 0.0, kMax = 1.0, num_cells_k = 4, l_q = Dict("default" => 2.0, "b_k" => 3.0),
                        BCB = Dict("default" => CubicBSpline.R0, "b" => CubicBSpline.R1T0),
                        BCT = Dict("default" => CubicBSpline.R0)))
                po = getGridpoints(o1)
                for v in 1:2, i in 1:size(po, 1); o1.physical[i, v, 1] = P(po[i, 1], po[i, 2]); end
                spectralTransform!(o1)
                po3 = getGridpoints(o3)
                for i in 1:size(po3, 1)
                    o3.physical[i, 1, 1] = P(po3[i, 1], po3[i, 2]) * ga(po3[i, 3])
                    o3.physical[i, 2, 1] = P(po3[i, 1], po3[i, 2]) * gb(po3[i, 3])
                end
                spectralTransform!(o3)
            end
            m1 = embedded ? createMultiGrid(c1; embedded_in = o1) : createMultiGrid(c1)
            m3 = embedded ? createMultiGrid(c3; embedded_in = o3) : createMultiGrid(c3)
            for p in m1.mpg.patches
                pp = getGridpoints(p)
                for v in 1:2, i in 1:size(pp, 1)
                    p.physical[i, v, 1] = P(pp[i, 1] * cos(pp[i, 2]), pp[i, 1] * sin(pp[i, 2]))
                end
                spectralTransform!(p); gridTransform!(p)
            end
            for p in m3.mpg.patches
                fill!_(p, ((x, y, z) -> (P(x, y) * ga(z),), (x, y, z) -> (P(x, y) * gb(z),)))
            end
            return m1, m3
        end
        @testset "chain with an offset patch: zero shift is a round trip" begin
            _, m3 = chain_pair(embedded = false)
            @test m3.mpg.patches[end].params.patchOffsetL > 0
            refs = [roundtrip(p) for p in m3.mpg.patches]
            relocate_grid!(m3, (0.0, 0.0))
            for (p, patch) in enumerate(m3.mpg.patches)
                @test maximum(abs.(patch.physical .- refs[p].physical)) < 1e-10
            end
        end
        for (embedded, tw) in ((false, 0), (false, 2), (true, 0), (true, 2))
            @testset "chain shift, embedded = $embedded, taper_width = $tw: RL chain ⊗ vertical profile" begin
                m1, m3 = chain_pair(; embedded)
                relocate_grid!(m1, (4.0, -2.0); boundary = :azimuthal_mean, taper_width = tw)
                relocate_grid!(m3, (4.0, -2.0); boundary = :azimuthal_mean, taper_width = tw)
                @test grid_center(m3) == grid_center(m1)
                for (p1, p3) in zip(m1.mpg.patches, m3.mpg.patches)
                    check_separable(p1, p3)
                end
            end
        end
    end

    # ── Relocation of coupled multigrids (after multiGridTransform!) ───────
    #
    # After multiGridTransform! every R3X child patch carries per-slot border coefficients in
    # the wavenumber registry (both sides for the fine middle patch of a coarse-fine-coarse
    # chain and for an embedded nest). A zero-shift relocate_grid! of the multigrid should
    # then equal one in-place transform round trip of each patch, which reads that registry.
    #
    # Patches without a registry entry (the outermost patch of a chain) did so to rounding
    # all along. The registry-carrying children did not (3.0e-2 to 5.3e-2 relative on RL, RLZ
    # and RLR, capped or not; single- and both-sided children alike) until the evaluation grid
    # (`_make_eval_grid`, a fresh `createGrid(source.params)`) was given a copy of the source's
    # registry entry: without it the child's coupled borders were read as zero. All 24 child
    # checks below fail again with that copy removed.
    @testset "coupled multigrid: zero shift vs per-patch round trips ($geom, $kind, cap $cap)" for
            geom in ("RL", "RLZ", "RLR"), kind in (:chain3, :cfc, :embedded), cap in (0, 112)
        vars = Dict("u" => 1)
        cfg = Dict{Symbol,Any}(:geometry => geom, :vars => vars,
            :BCL => Dict("u" => NaturalBC()), :BCR => Dict("u" => NaturalBC()))
        if kind === :embedded
            cfg[:topology] = :embedded
            cfg[:domains] = [(0.0, 10.0), (2.0, 6.0)]; cfg[:cells] = [10, 8]
        else
            cfg[:topology] = :chain; cfg[:cells] = 8
            cfg[:boundaries] = kind === :cfc ? [0.0, 4.0, 6.0, 10.0] : [0.0, 1.0, 3.0, 7.0]
        end
        cap > 0 && (cfg[:max_ring_points] = cap)
        if geom == "RLR"
            cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:num_cells_k] = 6
        elseif geom == "RLZ"
            cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:kDim] = 8
            cfg[:BCB] = Dict("u" => Chebyshev.R0); cfg[:BCT] = Dict("u" => Chebyshev.R0)
        end
        mg = createMultiGrid(cfg)
        fz(r, λ, z) = exp(-r / 3) * (1 + 0.5cos(λ) + 0.3sin(2λ) + 0.2cos(3λ)) * (1 + z + cos(3z))
        for p in mg.mpg.patches
            pts = getGridpoints(p)
            for i in axes(pts, 1)
                p.physical[i, 1, 1] = fz(pts[i, 1], pts[i, 2], size(pts, 2) == 3 ? pts[i, 3] : 0.0)
            end
        end
        spectralTransform!(mg)
        multiGridTransform!(mg)
        saved = [(copy(p.spectral), copy(p.physical)) for p in mg.mpg.patches]
        refs = map(mg.mpg.patches) do p
            spectralTransform!(p); gridTransform!(p)
            copy(p.physical[:, :, 1])
        end
        for (p, sv) in zip(mg.mpg.patches, saved)
            p.spectral .= sv[1]; p.physical .= sv[2]
        end
        coupled = [Springsteel._has_wavenumber_ahat(p) for p in mg.mpg.patches]
        @test any(coupled) && !all(coupled)
        relocate_grid!(mg, (0.0, 0.0))
        for (k, p) in enumerate(mg.mpg.patches)
            err = maximum(abs.(p.physical[:, :, 1] .- refs[k])) / maximum(abs, refs[k])
            @test err < 1e-12
        end
    end

    # ── Coupled children: per-point path, taper, out-of-bounds fill, repeats, registry ──
    #
    # The evaluation grid carries a deep copy of the source's registry entry for the duration
    # of one relocation only: the source's entry is not mutated, the copy and the evaluation
    # grid's ahat-cache entries are removed afterwards (also when the relocation throws), and a
    # grid relocated twice reads the registry again. The per-point path (`_relocate_core!`,
    # also behind `boundary = :bc_respecting`) reads it through `evaluate_unstructured`; its
    # wavenumber-0 out-of-bounds fill and taper restore each vertical stripe's k = 0 slot.
    function _coupled_reloc_mg(geom, kind, cap)
        cfg = Dict{Symbol,Any}(:geometry => geom, :vars => Dict("u" => 1),
            :BCL => Dict("u" => NaturalBC()), :BCR => Dict("u" => NaturalBC()))
        if kind === :embedded
            cfg[:topology] = :embedded
            cfg[:domains] = [(0.0, 10.0), (2.0, 6.0)]; cfg[:cells] = [10, 8]
        else
            cfg[:topology] = :chain; cfg[:cells] = 8
            cfg[:boundaries] = [0.0, 4.0, 6.0, 10.0]
        end
        cap > 0 && (cfg[:max_ring_points] = cap)
        if geom == "RLR"
            cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:num_cells_k] = 6
        elseif geom == "RLZ"
            cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:kDim] = 8
            cfg[:BCB] = Dict("u" => Chebyshev.R0); cfg[:BCT] = Dict("u" => Chebyshev.R0)
        end
        mg = createMultiGrid(cfg)
        for p in mg.mpg.patches
            pts = getGridpoints(p)
            for i in axes(pts, 1)
                z = size(pts, 2) == 3 ? pts[i, 3] : 0.0
                p.physical[i, 1, 1] = exp(-pts[i, 1] / 3) * (1 + z + cos(3z)) *
                    (1 + 0.5cos(pts[i, 2]) + 0.3sin(2pts[i, 2]) + 0.2cos(3pts[i, 2]))
            end
        end
        spectralTransform!(mg)
        multiGridTransform!(mg)
        return mg
    end
    function _roundtrip_keep!(p)
        saved = (copy(p.spectral), copy(p.physical))
        spectralTransform!(p); gridTransform!(p)
        ref = copy(p.physical[:, :, 1])
        p.spectral .= saved[1]; p.physical .= saved[2]
        return ref
    end
    _relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs, b)

    # The per-point path evaluates every target point on its own (evaluate_unstructured,
    # O(points × wavenumbers × vertical modes)), which on these offset patches (several
    # hundred wavenumber slots) costs seconds to tens of seconds per pass; it is checked on
    # one uncapped and one capped configuration per geometry (both child kinds), and the
    # fast path, the repeat and the registry hygiene on all of them. The per-point path's
    # registry hygiene after a throw is checked on an uncoupled grid (next testset).
    @testset "coupled child relocation: paths, taper, fill, repeat, registry ($geom, $kind, cap $cap)" for
            geom in ("RL", "RLZ", "RLR"), kind in (:cfc, :embedded), cap in (0, 112)
        REG = Springsteel._WN_AHAT_REGISTRY
        CACHE = Springsteel._AHAT_CACHE
        per_point = (kind, cap) in ((:cfc, 0), (:embedded, 112))
        mg = _coupled_reloc_mg(geom, kind, cap)
        p = mg.mpg.patches[findfirst(Springsteel._has_wavenumber_ahat, mg.mpg.patches)]
        is3d = geom != "RL"
        ref = _roundtrip_keep!(p)
        saved = (copy(p.spectral), copy(p.physical))
        restore!() = (p.spectral .= saved[1]; p.physical .= saved[2])
        snapshot = deepcopy(REG[objectid(p)])
        n_reg = length(REG); n_cache = length(CACHE)

        # The non-mutating relocate_grid returns a fresh createGrid(p.params), which has no
        # registry entry: its own refit applies the child's R3X BCs with zero border data
        # (0.5 to 1.0 relative here, as before the evaluation-grid fix). The evaluation is
        # right; the returned grid is not coupled. Recorded, not fixed: giving it the entry
        # would tie a registry entry's lifetime to a user-owned grid.
        @test_broken _relerr(relocate_grid(p, (0.0, 0.0)).physical[:, :, 1], ref) < 1e-12

        # the evaluation grid carries a copy of the entry, released afterwards
        spectral_copy = copy(p.spectral)
        ev = Springsteel._make_eval_grid(p, spectral_copy)
        @test Springsteel._wavenumber_ahat_matrix(ev, 1) == snapshot[1]
        @test Springsteel._wavenumber_ahat_matrix(ev, 1) !== REG[objectid(p)][1]   # a copy
        pts = getGridpoints(p)
        if per_point
            # per-point wavenumber-0 fill against the azimuthal mean of the coupled source
            # (an exact trapezoid mean over 2K + 3 azimuths, at 16 points across the grid)
            idx = unique(round.(Int, range(1, size(pts, 1); length = 16)))
            tgt = createGrid(p.params)
            try
                Springsteel._fill_oob_azimuthal_mean!(tgt, ev, spectral_copy, 1, p.params,
                                                      pts, idx, is3d)
            finally
                Springsteel._release_eval_grid!(ev)
            end
            nλ = 2 * (p.params.iDim + p.params.patchOffsetL) + 3
            λs = [2π * (j - 1) / nλ for j in 1:nλ]
            a0_err = 0.0
            for i in idx
                q = is3d ? hcat(fill(pts[i, 1], nλ), λs, fill(pts[i, 3], nλ)) :
                           hcat(fill(pts[i, 1], nλ), λs)
                a0 = sum(evaluate_unstructured(p, q; vars = ["u"])[:, 1]) / nλ
                a0_err = max(a0_err, abs(tgt.physical[i, 1, 1] - a0))
            end
            @test a0_err / maximum(abs, ref) < 1e-12
        else
            Springsteel._release_eval_grid!(ev)
        end
        @test !haskey(REG, objectid(ev))

        if per_point
            n_reg = length(REG); n_cache = length(CACHE)
            # per-point path, zero shift, in place, with a taper (outer two cells blended
            # with the wavenumber-0 part): equals the fast path, which equals one round trip
            # away from the taper (relocate_grid! of the multigrid, below)
            relocate_grid!(p, (0.0, 0.0); taper_width = 2)
            fast_t = copy(p.physical[:, :, 1]); restore!()
            Springsteel._relocate_core!(p, p, (0.0, 0.0); boundary = :azimuthal_mean,
                                        out_of_bounds = :nan, taper_width = 2)
            slow_t = copy(p.physical[:, :, 1]); restore!()
            @test _relerr(fast_t, ref) > 1e-3          # the taper acts
            @test _relerr(slow_t, fast_t) < 1e-12
            @test length(REG) == n_reg && length(CACHE) == n_cache
        end

        # relocated twice (fast path, through the multigrid): the second reads the registry again
        n_reg = length(REG); n_cache = length(CACHE)
        relocate_grid!(mg, (0.0, 0.0))
        ref2 = _roundtrip_keep!(p)
        relocate_grid!(mg, (0.0, 0.0))
        @test _relerr(p.physical[:, :, 1], ref2) < 1e-12
        # a shifted relocation, every fast-path out-of-bounds option
        for b in (:nearest, :azimuthal_mean, :nan)
            relocate_grid!(p, (0.4, -0.3); boundary = b, taper_width = 1)
        end

        # the source's entry is untouched and nothing outlives a relocation
        @test REG[objectid(p)] == snapshot
        @test length(REG) == n_reg
        @test length(CACHE) == n_cache
    end

    @testset "uncoupled relocation leaves no registry or cache entries ($geom)" for
            geom in ("RL", "RLZ", "RLR")
        REG = Springsteel._WN_AHAT_REGISTRY
        CACHE = Springsteel._AHAT_CACHE
        mg = _coupled_reloc_mg(geom, :cfc, 0)
        p = mg.mpg.patches[end]                      # outermost: no registry entry
        @test !Springsteel._has_wavenumber_ahat(p)
        n_reg = length(REG); n_cache = length(CACHE)
        g = relocate_grid(p, (0.4, -0.3))
        relocate_grid!(p, (0.4, -0.3); taper_width = 1)
        relocate_grid!(p, (0.4, -0.3); boundary = :nearest)
        @test !Springsteel._has_wavenumber_ahat(g)
        @test length(REG) == n_reg
        @test length(CACHE) == n_cache
        # a relocation that throws after the evaluation grid exists (free R0 outer BC under
        # :bc_respecting with out-of-bounds points) still releases it
        @test_throws ArgumentError relocate_grid(make_rl_vortex(), (8.0, 0.0);
                                                 boundary = :bc_respecting)
        @test length(REG) == n_reg
        @test length(CACHE) == n_cache
    end
end
