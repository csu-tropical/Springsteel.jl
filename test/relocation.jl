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
end
