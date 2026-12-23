# Capped azimuthal rings on the Fourier-azimuth cylinders RL, RLZ, RLR:
# `SpringsteelGridParameters(max_ring_points = N_cap, capped_ring_layout = ...)`.
#
# The present ring rule gives ring i (global index i' = i + patchOffsetL) N = 4 + 4 i' points,
# first point at ymin = π (i' - 1) / N, and wavenumbers k ≤ i' = N/4 - 1. A cap gives
# N_i = min(4 + 4 i', N_cap) and keeps the dealiasing relation k_max = N_i/4 - 1, so every ring
# inside the cap radius is today's ring and every ring beyond carries N_cap/4 - 1 wavenumbers.
# `max_wavenumber` truncates further. Beyond the cap the first-point offset follows the layout:
#   :cell_stagger  rings of one radial spline cell share azimuths; consecutive cells are
#                  shifted by half a sector (π / N_cap); the cell holding the first capped
#                  ring is aligned with the last uncapped ring (which already has N_cap points)
#   :aligned       every ring with N_cap points shares the azimuths of the first such ring
#   :ring_stagger  the present per-ring half-sector advance, ymin = π (i' - 1) / N_cap
#
# The default (max_ring_points = 0) is checked against the outputs recorded on the commit
# before the option existed (fixtures/make_ring_rule_fixtures.jl, ring_rule_default.jld2):
# bitwise on the recording platform, to a measured tolerance elsewhere, and on every platform
# the default-equivalent spellings must be bitwise equal to the default (see section 1).

include(joinpath(@__DIR__, "fixtures", "make_ring_rule_fixtures.jl"))

@testset "Capped azimuthal rings (max_ring_points, capped_ring_layout)" begin
    R0 = CubicBSpline.R0

    # ── expected ring rule, written out from the definition ────────────────────────────────
    exp_N(ri, cap) = cap == 0 ? 4 + 4ri : min(4 + 4ri, cap)
    exp_kcap(ri, cap) = exp_N(ri, cap) ÷ 4 - 1
    function exp_offset_index(ri, cap, layout, mubar)
        (cap == 0 || 4 + 4ri <= cap) && return ri - 1
        ric = cap ÷ 4 - 1
        layout === :ring_stagger && return ri - 1
        layout === :aligned && return ric - 1
        return (ric - 1) + ((ri - 1) ÷ mubar - (ric - 1) ÷ mubar)
    end
    exp_ymin(ri, cap, layout, mubar) = 0.5 * (2π / exp_N(ri, cap)) * exp_offset_index(ri, cap, layout, mubar)

    rl_gp(; kw...) = SpringsteelGridParameters(; geometry = "RL", iMin = 0.0, iMax = 60.0,
        num_cells = 12, vars = Dict("u" => 1), BCL = Dict("default" => R0),
        BCR = Dict("default" => R0), kw...)
    rlr_gp(; kw...) = SpringsteelGridParameters(; geometry = "RLR", iMin = 0.0, iMax = 45.0,
        num_cells = 9, kMin = 0.0, kMax = 10.0, num_cells_k = 3, vars = Dict("u" => 1, "w" => 2),
        BCL = Dict("default" => R0), BCR = Dict("default" => R0),
        BCB = Dict("default" => R0), BCT = Dict("default" => R0), kw...)
    rlz_gp(; kw...) = SpringsteelGridParameters(; geometry = "RLZ", iMin = 0.0, iMax = 45.0,
        num_cells = 9, kMin = 0.0, kMax = 10.0, kDim = 6, vars = Dict("u" => 1, "w" => 2),
        BCL = Dict("default" => R0), BCR = Dict("default" => R0),
        BCB = Dict("default" => Chebyshev.R0), BCT = Dict("default" => Chebyshev.R0), kw...)

    # spectral block of wavenumber k (part 1 = real/cos, 2 = imag/sin) at vertical mode z_b
    function wn_rows(grid, k, part; z_b = 1)
        b_iDim = grid.params.b_iDim
        kDim = grid.params.iDim + grid.params.patchOffsetL
        if grid.params.geometry == "RL"
            k == 0 && return 1:b_iDim
            s = (2k - 1 + (part - 1)) * b_iDim
            return (s + 1):(s + b_iDim)
        end
        base = (z_b - 1) * b_iDim * (1 + 2kDim)
        k == 0 && return (base + 1):(base + b_iDim)
        s = base + b_iDim + ((k - 1) * 2 + (part - 1)) * b_iDim
        return (s + 1):(s + b_iDim)
    end
    nzb(grid) = grid.params.geometry == "RL" ? 1 : grid.params.b_kDim

    # a field given in Cartesian x, y (and z), sampled on the grid
    function sample!(grid, f)
        pts = getGridpoints(grid)
        for i in axes(pts, 1), v in 1:length(grid.params.vars)
            r, λ = pts[i, 1], pts[i, 2]
            z = size(pts, 2) == 3 ? pts[i, 3] : 0.0
            grid.physical[i, v, 1] = f(r * cos(λ), r * sin(λ), z, v)
        end
        return grid
    end

    # ── 1. default options: the base-commit ring rule ──────────────────────────────────────
    #
    # The fixture (written at 985ee43, before the option existed) records the structural
    # outputs, fingerprints of the transform bits, the full spectral arrays and samples of the
    # physical, tile and regular-grid outputs, and the platform it was written on.
    #
    # (a) Every platform: the default and the default-equivalent spellings (cap 0 with two
    #     layouts, caps no ring reaches with every layout) are BITWISE equal to each other in
    #     this run. That is the platform-independent statement that the option is off by
    #     default: same code path, same bits.
    # (b) Every platform: the structural outputs (ring table, the exact ymin bits, sizes,
    #     gridpoints) equal the recording exactly. They are IEEE arithmetic on table constants
    #     (no BLAS, FFT or reductions) and were measured exact on aarch64 Julia 1.10/1.12/1.13
    #     and x86_64 Julia 1.12 (Rosetta), and in CI on Linux x86_64 Julia 1.10 and 1.13.
    # (c) On the recording platform (same arch, OS, CPU, Julia, FFTW and BLAS): the
    #     transform outputs equal the recorded bits (fingerprints of the full arrays).
    # (d) Every platform: the transform outputs equal the recorded values to a tolerance,
    #     relative to the array's largest magnitude. The bits differ across platforms (FFTW
    #     codelets and plans, OpenBLAS kernels, FMA contraction in Julia's libm and codegen).
    #     Measured against the recording (aarch64 Julia 1.12.5, Apple M3) on aarch64 Julia
    #     1.13.4 and on x86_64 Julia 1.12.7 (Rosetta, no FMA): spectral ≤ 2.1e-16; physical,
    #     tiles and regular grid ≤ 3.5e-13 (aarch64 Julia 1.10.12 reproduced the bits).
    #     Tolerances 1e-13 (spectral) and 1e-10 (outputs), ~500× and ~300× the measurement.
    #     One exception, measured 5.1e-9: the regular-grid z-derivatives of a Chebyshev
    #     vertical (RLZ) at the vertical endpoints, which `CItransform_matrix` evaluates at
    #     ξ = ±(1 - 1e-10) through 1/sin(t) and 1/sin³(t) (sin t ≈ 1.4e-5), amplifying the
    #     coefficient rounding by ~1e13. Those entries are held to 1e-6.
    #     Since 1.5.1 those end levels use the closed forms T'_n(±1), T''_n(±1); the RLZ
    #     regular-grid entries were amended in the fixture then (83 of the 1024 sampled
    #     entries, slots 6/7 at z = 0 and 10, max change 1.2e-7 = 3e-9 relative; every other
    #     recorded output bitwise unchanged). The looser tolerance is kept.
    ringrule_ref = JLD2.load(joinpath(@__DIR__, "fixtures", "ring_rule_default.jld2"))
    recorded_here = ringrule_ref["platform"] == ringrule_platform()
    TOL_SPECTRAL, TOL_OUTPUT, TOL_CHEB_ENDPOINT = 1e-13, 1e-10, 1e-6
    function within(sample, ref_sample, tol; loose = falses(length(ref_sample)), loose_tol = tol)
        isequal(isnan.(sample), isnan.(ref_sample)) || return false
        scale = maximum(x -> isnan(x) ? 0.0 : abs(x), ref_sample)
        for i in eachindex(sample)
            isnan(ref_sample[i]) && continue
            abs(sample[i] - ref_sample[i]) <= (loose[i] ? loose_tol : tol) * scale || return false
        end
        return true
    end
    # regular-grid sample entries that are z-derivatives (slots 6, 7) at a vertical endpoint
    function cheb_endpoint_entries(grid, regular)
        loose = falses(size(regular))
        grid.kbasis isa Springsteel.ChebyshevBasisArray || return loose[ringrule_sample_idx(length(regular))]
        z = getRegularGridpoints(grid)[:, 3]
        zmin, zmax = grid.params.kMin, grid.params.kMax
        for c in CartesianIndices(regular)
            p, _, slot = Tuple(c)
            loose[c] = slot in (6, 7) && (z[p] == zmin || z[p] == zmax)
        end
        return loose[ringrule_sample_idx(length(regular))]
    end

    @testset "default options reproduce the base-commit grids ($name)" for
            (name, (gp, opts)) in ringrule_cases()
        ref = ringrule_ref["cases"][name]
        maxri = gp.iDim + gp.patchOffsetL
        variants = Any[gp]
        for (cap, lay) in ((0, :cell_stagger), (0, :aligned), (4 + 4maxri, :aligned),
                           (8 + 4maxri, :cell_stagger), (4 + 4maxri, :ring_stagger))
            push!(variants, Springsteel._update_gp(gp; max_ring_points = cap, capped_ring_layout = lay))
        end
        runs = [run_case(g; opts...) for g in variants]
        d = runs[1]
        # (a) default-equivalent spellings: bitwise the plain default, in this run
        for e in runs[2:end]
            @test isequal(e["spectral"], d["spectral"])
            @test isequal(e["physical"], d["physical"])
            haskey(d, "tiles") && @test isequal(e["tiles"], d["tiles"])
            haskey(d, "regular") && @test isequal(e["regular"], d["regular"])
        end
        for e in runs
            # (b) structure: exact everywhere
            @test e["ring_yDim"] == ref["ring_yDim"]
            @test e["ring_kmax"] == ref["ring_kmax"]
            @test e["ring_bDim"] == ref["ring_bDim"]
            @test reinterpret(UInt64, e["ring_ymin"]) == reinterpret(UInt64, ref["ring_ymin"])
            @test e["jDim"] == ref["jDim"] && e["b_jDim"] == ref["b_jDim"]
            @test e["spectral_size"] == ref["spectral_size"] && e["physical_size"] == ref["physical_size"]
            @test e["gridpoints"] == ref["gridpoints"]
        end
        # (c) the recorded bits, on the recording platform
        if recorded_here
            @test d["spectral_bits"] == ref["spectral_bits"]
            @test d["physical_bits"] == ref["physical_bits"]
            haskey(ref, "tiles_bits") && @test d["tiles_bits"] == ref["tiles_bits"]
            haskey(ref, "regular_bits") && @test d["regular_bits"] == ref["regular_bits"]
        end
        # (d) the recorded values, every platform
        @test within(d["spectral"], ref["spectral"], TOL_SPECTRAL)
        @test within(ringrule_sample(d["physical"]), ref["physical_sample"], TOL_OUTPUT)
        if haskey(ref, "tiles_sample")
            @test [collect(size(t)) for t in d["tiles"]] == ref["tiles_sizes"]
            @test all(within(ringrule_sample(t), s, TOL_OUTPUT)
                      for (t, s) in zip(d["tiles"], ref["tiles_sample"]))
        end
        if haskey(ref, "regular_sample")
            loose = cheb_endpoint_entries(createGrid(gp), d["regular"])
            @test within(ringrule_sample(d["regular"]), ref["regular_sample"], TOL_OUTPUT;
                         loose = loose, loose_tol = TOL_CHEB_ENDPOINT)
        end
    end

    # ── 2. ring table of a capped grid ─────────────────────────────────────────────────────
    @testset "capped ring table: $geom, cap $cap, offset $off, max_wavenumber $mw" for
            geom in ("RL", "RLZ", "RLR"), cap in (16, 32, 44), off in (0, 12), mw in (-1, 5)
        mk = geom == "RL" ? rl_gp : geom == "RLZ" ? rlz_gp : rlr_gp
        gp = mk(; max_ring_points = cap, patchOffsetL = off, max_wavenumber = Dict("default" => mw))
        grid = createGrid(gp)
        iDim = grid.params.iDim
        rings = grid.jbasis.data
        for r in 1:iDim, col in 1:size(rings, 2)
            ri = r + off
            p = rings[r, col].params
            @test p.yDim == exp_N(ri, cap)
            @test p.bDim == 2 * exp_kcap(ri, cap) + 1
            @test p.kmax == (mw < 0 ? exp_kcap(ri, cap) : min(mw, exp_kcap(ri, cap)))
            @test p.ymin == exp_ymin(ri, cap, :cell_stagger, gp.mubar)
            @test length(rings[r, col].mishPoints) == p.yDim
        end
        @test grid.params.jDim == sum(exp_N(r + off, cap) for r in 1:iDim)
        @test grid.params.b_jDim == sum(2 * exp_kcap(r + off, cap) + 1 for r in 1:iDim)
        @test size(getGridpoints(grid), 1) == grid.params.jDim * max(1, grid.params.kDim)
        # the spectral layout is unchanged by the cap (wavenumbers above the cap hold zeros)
        ref = createGrid(mk(; patchOffsetL = off))
        @test size(grid.spectral) == size(ref.spectral)
        # rings inside the cap radius are today's rings
        for r in 1:iDim
            ri = r + off
            4 + 4ri <= cap || continue
            @test rings[r, 1].mishPoints == ref.jbasis.data[r, 1].mishPoints
        end
    end

    @testset "refusals" begin
        @test_throws ArgumentError createGrid(rl_gp(; max_ring_points = 30))   # not a multiple of 4
        @test_throws ArgumentError createGrid(rl_gp(; max_ring_points = 4))    # below the first ring
        @test_throws ArgumentError createGrid(rl_gp(; max_ring_points = -8))
        @test_throws ArgumentError createGrid(rl_gp(; max_ring_points = 16, capped_ring_layout = :bogus))
        @test_throws ArgumentError createGrid(SpringsteelGridParameters(geometry = "SL",
            iMin = 0.1, iMax = 3.0, num_cells = 6, max_ring_points = 16))
        @test_throws ArgumentError createGrid(SpringsteelGridParameters(geometry = "RZ",
            iMin = 0.0, iMax = 3.0, num_cells = 6, kMin = 0.0, kMax = 1.0, kDim = 6,
            max_ring_points = 16))
    end

    # ── 3. layouts: point coordinates are what the definition says ─────────────────────────
    sector(cap) = 2π / cap
    # azimuths equal as a SET on the circle, to rounding
    same_azimuths(a, b) = length(a) == length(b) &&
        maximum(abs(mod(x - y + π, 2π) - π) for (x, y) in zip(a, b)) < 1e-12
    shifted_by(a, b, d) = length(a) == length(b) &&
        maximum(abs(mod(y - x - d + π, 2π) - π) for (x, y) in zip(a, b)) < 1e-12

    @testset "layout $layout, cap $cap, offset $off" for
            layout in (:cell_stagger, :aligned, :ring_stagger), cap in (16, 32), off in (0, 9, 21)
        gp = rl_gp(; max_ring_points = cap, capped_ring_layout = layout, patchOffsetL = off)
        grid = createGrid(gp)
        mb = gp.mubar
        ric = cap ÷ 4 - 1                        # the first ring with N_cap points (uncapped)
        az(ri) = grid.jbasis.data[ri - off, 1].mishPoints
        # rings that exist in this patch and carry N_cap points
        capped = [ri for ri in (1 + off):(grid.params.iDim + off) if ri >= ric]
        # the transition ring itself is today's ring: π (ric - 1)/N_cap
        if ric in capped
            @test az(ric)[1] ≈ π * (ric - 1) / cap atol = 1e-14
        end
        # an absolute check against the definition on every capped ring
        for ri in capped
            @test az(ri)[1] ≈ exp_ymin(ri, cap, layout, mb) atol = 1e-13
            @test diff(az(ri)) ≈ fill(sector(cap), cap - 1)
        end
        for (a, b) in zip(capped[1:end-1], capped[2:end])
            if layout === :aligned
                @test same_azimuths(az(a), az(b))
            elseif layout === :ring_stagger
                @test shifted_by(az(a), az(b), sector(cap) / 2)
            else
                ca, cb = (a - 1) ÷ mb, (b - 1) ÷ mb
                if ca == cb
                    @test same_azimuths(az(a), az(b))           # one spline cell: one set of azimuths
                else
                    @test shifted_by(az(a), az(b), sector(cap) / 2)   # next cell: half a sector over
                end
            end
        end
        # :cell_stagger, explicitly: the capped rings of the transition cell sit on the
        # transition ring's azimuths
        if layout === :cell_stagger && ric in capped
            for ri in capped
                (ri - 1) ÷ mb == (ric - 1) ÷ mb && @test same_azimuths(az(ri), az(ric))
            end
        end
    end

    @testset "layout coordinates do not depend on how the radius is split into patches" begin
        for layout in (:cell_stagger, :aligned, :ring_stagger), cap in (16, 32)
            whole = createGrid(rl_gp(; max_ring_points = cap, capped_ring_layout = layout))
            for off in (0, 6, 15)          # a sub-patch starting at global ring off + 1
                part = createGrid(SpringsteelGridParameters(geometry = "RL", iMin = 5.0 * off / 3,
                    iMax = 60.0, num_cells = 12 - off ÷ 3, patchOffsetL = off, vars = Dict("u" => 1),
                    BCL = Dict("default" => R0), BCR = Dict("default" => R0),
                    max_ring_points = cap, capped_ring_layout = layout))
                for r in 1:part.params.iDim
                    @test part.jbasis.data[r, 1].mishPoints == whole.jbasis.data[r + off, 1].mishPoints
                    @test part.jbasis.data[r, 1].params == whole.jbasis.data[r + off, 1].params
                end
            end
        end
    end

    # ── 4. transforms on a capped grid ─────────────────────────────────────────────────────
    # A Cartesian polynomial of degree d has azimuthal wavenumbers ≤ d at every radius and is
    # regular at the axis; P(x, y) * exp(-r²/s) keeps that and is not a polynomial in r.
    poly(x, y, z, v) = 1.0 + 0.3x - 0.2y + 0.01x^2 - 0.02x * y + 0.004y^3 / (1 + v) +
                       1.0e-4 * x^4 - 2.0e-4 * x^2 * y^2 + 0.05z * x
    gpoly(x, y, z, v) = poly(x, y, z, v) * exp(-(x^2 + y^2) / 900.0)

    @testset "per-ring Fourier stage is exact for ring-band-limited data ($geom, cap $cap)" for
            geom in ("RL", "RLR"), cap in (16, 24)
        grid = createGrid((geom == "RL" ? rl_gp : rlr_gp)(; max_ring_points = cap))
        for r in 1:grid.params.iDim
            ring = grid.jbasis.data[r, 1]
            km = ring.params.kmax
            λ = ring.mishPoints
            u = [0.7 + sum(cos(k * x + 0.3k) / k + 0.5 * sin(k * x) for k in 1:km) for x in λ]
            ring.uMish .= u
            FBtransform!(ring)
            FAtransform!(ring)
            @test maximum(abs.(FItransform!(ring) .- u)) < 1e-13
            # the coefficients refer to λ = 0 whatever the ring's first-point offset
            f0 = 0.7 + sum(cos(0.3k) / k + 0.0 for k in 1:km; init = 0.0)
            M = Springsteel.Fourier.FItransform_matrix(ring, [0.0], 0)
            @test (M * ring.b)[1] ≈ f0 atol = 1e-12
        end
    end

    @testset "capped transform equals the uncapped one for azimuthally band-limited fields ($geom)" for
            geom in ("RL", "RLZ", "RLR")
        mk = geom == "RL" ? rl_gp : geom == "RLZ" ? rlz_gp : rlr_gp
        # degree-4 polynomial: k ≤ 4; cap 20 carries k ≤ 4
        for layout in (:cell_stagger, :aligned, :ring_stagger), f in (poly, gpoly)
            capped = sample!(createGrid(mk(; max_ring_points = 20, capped_ring_layout = layout)), f)
            full = sample!(createGrid(mk()), f)
            spectralTransform!(capped); spectralTransform!(full)
            scale = maximum(abs, full.spectral)
            @test maximum(abs.(capped.spectral .- full.spectral)) < 1e-12 * scale
            # and wavenumbers above the cap are exactly zero on the capped grid
            for k in 5:(capped.params.iDim + capped.params.patchOffsetL), part in 1:2, zb in 1:nzb(capped)
                @test all(iszero, capped.spectral[wn_rows(capped, k, part; z_b = zb), :])
            end
            # inverse on the capped grid = the uncapped spectral field evaluated at the capped
            # points (values and every derivative slot)
            geom == "RLZ" && continue        # no point evaluator for RLZ; spectral equality above
            gridTransform!(capped)
            pts = getGridpoints(capped)
            # (the evaluator sums every wavenumber at every radius; a ring sums only those it
            # carries, so truncate per point at the capped ring's kmax)
            kpt = reduce(vcat, [fill(capped.jbasis.data[r, 1].params.kmax,
                                     capped.jbasis.data[r, 1].params.yDim)
                                for r in 1:capped.params.iDim])
            ev = if geom == "RL"
                evaluate_grid_points(full, pts; kmax = kpt)
            else
                nz = capped.params.kDim
                evaluate_grid_points(full, pts[1:nz:end, 1:2], capped.kbasis.data[1].mishPoints;
                                     kmax = kpt)
            end
            for slot in 1:size(ev, 3)
                @test maximum(abs.(capped.physical[:, :, slot] .- ev[:, :, slot])) <
                      1e-10 * max(1.0, maximum(abs, ev[:, :, slot]))
            end
        end
    end

    @testset "derivatives of a regular band-limited field: capped error = uncapped error" begin
        # f = P(x, y) exp(-r²/s); analytic ∂f/∂r and ∂f/∂λ through x = r cos λ, y = r sin λ
        function dfs(r, λ)
            x, y = r * cos(λ), r * sin(λ)
            h = 1e-6
            fx = (gpoly(x + h, y, 0.0, 1) - gpoly(x - h, y, 0.0, 1)) / 2h
            fy = (gpoly(x, y + h, 0.0, 1) - gpoly(x, y - h, 0.0, 1)) / 2h
            return fx * cos(λ) + fy * sin(λ), r * (-fx * sin(λ) + fy * cos(λ))
        end
        errs = Dict{Tuple{Bool,Int},NTuple{3,Float64}}()
        for nc in (10, 20, 40), cap in (0, 20)
            g = createGrid(SpringsteelGridParameters(geometry = "RL", iMin = 0.0, iMax = 60.0,
                num_cells = nc, vars = Dict("u" => 1), BCL = Dict("default" => R0),
                BCR = Dict("default" => R0), max_ring_points = cap))
            sample!(g, gpoly)
            spectralTransform!(g); gridTransform!(g)
            pts = getGridpoints(g)
            ev = [gpoly(p[1] * cos(p[2]), p[1] * sin(p[2]), 0.0, 1) for p in eachrow(pts)]
            d = [dfs(p[1], p[2]) for p in eachrow(pts)]
            interior = [p[1] < 50.0 for p in eachrow(pts)]   # away from the free outer edge
            e0 = maximum(abs.(g.physical[interior, 1, 1] .- ev[interior]))
            er = maximum(abs.(g.physical[interior, 1, 2] .- first.(d)[interior]))
            el = maximum(abs.(g.physical[interior, 1, 4] .- last.(d)[interior]))
            errs[(cap > 0, nc)] = (e0, er, el)
        end
        for nc in (10, 20, 40)
            c, u = errs[(true, nc)], errs[(false, nc)]
            # the same spectral field sampled at other azimuths beyond the cap: the same errors
            # (measured: equal to 1e-14 relative; the largest errors sit inside the cap radius)
            @test all(isapprox(c[i], u[i]; rtol = 1e-6) for i in 1:3)
        end
        # convergence with radial refinement on the capped grid. Measured on this field and
        # BC (R0 at the axis, no axis_regularity), uncapped and capped alike: values ~3.1 / 2.8,
        # ∂λ ~3.7 / 3.2, ∂r ~1.7 / 1.6 per halving (the ∂r order is the present near-axis
        # behaviour of the wavenumber fits without axis regularity, not an effect of the cap)
        for (i, ord) in ((1, 2.5), (2, 1.4), (3, 2.5))
            @test log2(errs[(true, 10)][i] / errs[(true, 20)][i]) > ord
            @test log2(errs[(true, 20)][i] / errs[(true, 40)][i]) > ord
        end
    end

    @testset "a wavenumber above the cap is absent, not aliased" begin
        cap = 20                                # carries k ≤ 4
        g = createGrid(rl_gp(; max_ring_points = cap))
        # forward: a component at k = 6 (resolved by 20 points, above the carried band)
        sample!(g, (x, y, z, v) -> begin r = hypot(x, y); λ = atan(y, x)
            1.0 + 0.1x + (r / 60)^6 * cos(6λ + 0.4) end)
        spectralTransform!(g)
        ref = sample!(createGrid(rl_gp(; max_ring_points = cap)), (x, y, z, v) -> 1.0 + 0.1x)
        spectralTransform!(ref)
        @test maximum(abs.(g.spectral .- ref.spectral)) < 1e-13
        # inverse: analytic spectral input at k = 6 contributes nothing on the capped rings
        # inside the cap radius and beyond; only the rings that carry k = 6 would see it,
        # and on this grid none beyond i' = 4 does
        spec = zeros(size(g.spectral))
        spec[wn_rows(g, 0, 1), 1] .= 1.0
        spec[wn_rows(g, 6, 1), 1] .= 0.3
        spec[wn_rows(g, 6, 2), 1] .= -0.2
        spec0 = copy(spec); spec0[wn_rows(g, 6, 1), 1] .= 0.0; spec0[wn_rows(g, 6, 2), 1] .= 0.0
        g.spectral .= spec; gridTransform!(g); p6 = copy(g.physical)
        g.spectral .= spec0; gridTransform!(g); p0 = copy(g.physical)
        @test p6 == p0
    end

    @testset "integrals: ring quadrature of constant and r-weighted fields is exact" begin
        # Σ_i W_i r_i (2π/N_i) Σ_j f_ij with the Gauss weights of the radial mish: exact for
        # f = 1 (π R²) and f = x² + y (π R⁴/4) when the ring azimuths are N_i equally spaced
        # points (any offset), whatever the cap and layout
        R = 60.0
        for cap in (0, 16, 32), layout in (:cell_stagger, :aligned, :ring_stagger)
            g = createGrid(rl_gp(; max_ring_points = cap, capped_ring_layout = layout))
            DX = R / g.params.num_cells
            W = [DX * CubicBSpline.gaussweight[mod1(r, 3)] for r in 1:g.params.iDim]
            pts = getGridpoints(g)
            I1 = 0.0; I2 = 0.0; row = 0
            for r in 1:g.params.iDim
                N = g.jbasis.data[r, 1].params.yDim
                for j in 1:N
                    row += 1
                    rr, λ = pts[row, 1], pts[row, 2]
                    x, y = rr * cos(λ), rr * sin(λ)
                    I1 += W[r] * rr * (2π / N)
                    I2 += W[r] * rr * (2π / N) * (x^2 + y)
                end
            end
            @test I1 ≈ π * R^2 rtol = 1e-13
            @test I2 ≈ π * R^4 / 4 rtol = 1e-13
        end
    end

    @testset "ring_zeros and axis_regularity on a capped grid ($geom, offset $off)" for
            geom in ("RL", "RLR"), off in (0, 9)
        mk = geom == "RL" ? rl_gp : rlr_gp
        kw = (; wavenumber_cut = Dict("default" => :ring_zeros), patchOffsetL = off)
        capped = createGrid(mk(; kw..., max_ring_points = 20))     # carries k ≤ 4
        full = createGrid(mk(; kw...))
        kDim = capped.params.iDim + off
        for k in 1:kDim
            sp = Springsteel._wn_spline(capped.ibasis, 2, 1, k)
            # k ≤ 4: zero at the rings that cannot carry k (the leading i' < k), as uncapped;
            # above the cap's capacity no ring carries k and no constraint is taken
            @test sp.params.zero_mish_left == (k <= 4 ? clamp(k - 1 - off, 0, capped.params.iDim) : 0)
            k <= 4 && @test sp.params == Springsteel._wn_spline(full.ibasis, 2, 1, k).params
        end
        sample!(capped, gpoly); sample!(full, gpoly)
        spectralTransform!(capped); spectralTransform!(full)
        # gpoly has k ≤ 4: the k ≤ 4 blocks agree with the uncapped ring_zeros grid
        for zb in 1:nzb(capped), k in 0:4, part in (k == 0 ? (1,) : (1, 2))
            rows = wn_rows(capped, k, part; z_b = zb)
            @test maximum(abs.(capped.spectral[rows, :] .- full.spectral[rows, :])) <
                  1e-12 * maximum(abs, full.spectral)
        end
        gridTransform!(capped)
        @test all(isfinite, capped.physical)
    end

    @testset "max_wavenumber on a capped grid removes exactly the wavenumbers above it" begin
        for geom in ("RL", "RLR"), M in (2, 3)
            mk = geom == "RL" ? rl_gp : rlr_gp
            a = sample!(createGrid(mk(; max_ring_points = 24)), gpoly)
            b = sample!(createGrid(mk(; max_ring_points = 24, max_wavenumber = Dict("default" => M))), gpoly)
            spectralTransform!(a); spectralTransform!(b)
            kDim = a.params.iDim + a.params.patchOffsetL
            for zb in 1:nzb(a)
                @test a.spectral[wn_rows(a, 0, 1; z_b = zb), :] == b.spectral[wn_rows(b, 0, 1; z_b = zb), :]
                for k in 1:kDim, part in 1:2
                    rows = wn_rows(a, k, part; z_b = zb)
                    if k <= M
                        @test a.spectral[rows, :] == b.spectral[rows, :]
                    else
                        @test all(iszero, b.spectral[rows, :])
                    end
                end
            end
        end
    end

    # ── 5. tiles and patches of a capped grid ──────────────────────────────────────────────
    @testset "tiled capped grid = the single patch ($geom, cap $cap, $layout)" for
            geom in ("RL", "RLZ", "RLR"), cap in (16, 28), layout in (:cell_stagger, :aligned)
        mk = geom == "RL" ? rl_gp : geom == "RLZ" ? rlz_gp : rlr_gp
        patch = createGrid(mk(; max_ring_points = cap, capped_ring_layout = layout))
        fill_physical!(patch)
        spectralTransform!(patch)
        B = copy(patch.spectral)
        gridTransform!(patch)
        nz = max(1, patch.params.kDim)
        ring_rows(grid) = [grid.jbasis.data[r, 1].params.yDim * nz for r in 1:grid.params.iDim]
        for ntiles in (2, 3)
            tiles = try
                calcTileSizes(patch, ntiles)
            catch e
                e isa DomainError || rethrow(); continue
            end
            shared = SharedArray{Float64}(size(B)); shared[:, :] .= B
            # tile sizes are counted in the capped ring sizes
            @test sum(t.params.jDim for t in tiles) == patch.params.jDim
            for tile in tiles
                splineTransform!(shared, patch, tile)
                phys = zeros(Float64, size(tile.physical))
                tileTransform!(shared, tile, phys, tile.spectral)
                r0 = tile.params.patchOffsetL - patch.params.patchOffsetL
                row0 = sum(ring_rows(patch)[1:r0]; init = 0)
                rows = (row0 + 1):(row0 + size(phys, 1))
                for r in 1:tile.params.iDim
                    @test tile.jbasis.data[r, 1].params == patch.jbasis.data[r + r0, 1].params
                end
                ref = patch.physical[rows, :, :]
                @test maximum(abs.(phys .- ref)) < 1e-10 * maximum(abs, ref)
            end
        end
    end

    @testset "createMultiGrid passes the cap to every patch" begin
        config = Dict{Symbol,Any}(
            :topology => :chain, :geometry => "RL", :boundaries => [0.0, 30.0, 60.0],
            :cells => 6, :vars => Dict("u" => 1),
            :BCL => Dict("u" => R0), :BCR => Dict("u" => R0),
            :max_ring_points => 24, :capped_ring_layout => :aligned)
        mg = createMultiGrid(config)
        for p in mg.mpg.patches
            @test p.params.max_ring_points == 24 && p.params.capped_ring_layout === :aligned
            for r in 1:p.params.iDim
                @test p.jbasis.data[r, 1].params.yDim == exp_N(r + p.params.patchOffsetL, 24)
            end
        end
        # and the default config leaves the patches uncapped
        delete!(config, :max_ring_points); delete!(config, :capped_ring_layout)
        mg0 = createMultiGrid(config)
        @test all(p.params.max_ring_points == 0 for p in mg0.mpg.patches)
    end

    @testset "relocation runs on the capped rings" begin
        # RL, zero shift: relocation evaluates the spectral field at every ring point of the
        # target (its own synthesis, every wavenumber) and refits; on a capped grid that must
        # be the same evaluation at the same points, through the same refit. The field is even
        # in y: the RL fast relocation path (_relocate_rl_fast!) synthesises the sine part
        # with the opposite sign to evaluate_grid_points / regularGridTransform, on capped and
        # uncapped grids alike (measured: 88 vs 3e-3 analytic error for 1 + 0.3x - 0.2y +
        # 0.02xy, with and without a cap; that synthesis line is unchanged from 985ee43) -- a
        # pre-existing issue outside the ring rule.
        peven(x, y, z, v) = 1.0 + 0.3x + 0.01y^2 - 2.0e-4 * x^2 * y^2 + 1.0e-4 * x^3
        capped = sample!(createGrid(rl_gp(; max_ring_points = 20)), peven)
        spectralTransform!(capped)
        rc = relocate_grid(capped, (0.0, 0.0); boundary = :azimuthal_mean)
        ref = createGrid(capped.params)
        ref.physical[:, :, 1] .= evaluate_grid_points(capped, getGridpoints(capped))[:, :, 1]
        spectralTransform!(ref); gridTransform!(ref)
        @test maximum(abs.(rc.physical[:, :, 1] .- ref.physical[:, :, 1])) <
              1e-12 * maximum(abs, ref.physical[:, :, 1])
        # RLZ: the ring sizes and the flat indexing follow the capped rings
        cz = sample!(createGrid(rlz_gp(; max_ring_points = 20)), poly)
        spectralTransform!(cz)
        rz = relocate_grid(cz, (2.0, -1.0); boundary = :azimuthal_mean)
        @test size(rz.physical) == size(cz.physical)
        @test all(isfinite, rz.physical[:, :, 1])
    end

    # Relocation (RL, RLZ and the RLR fast path) on capped grids, every layout. The cap falls
    # inside the grid (ring 5 of 30), so rings of both kinds are relocated. A zero shift must be
    # one transform round trip on the fast and the per-point (slow) paths; under a shift the
    # two paths must agree (they differ only in the out-of-bounds fill radius, so the field is
    # a Gaussian that is ~1e-7 at the outer boundary), and relocate_grid! must equal
    # relocate_grid. Measured: zero shift 6.1e-14 fast and 2.2e-15 slow, fast vs slow under the
    # shift 6.5e-8 (absolute, field ~1; the same on every layout).
    @testset "relocation on capped rings: $geom, $layout" for
            geom in ("RL", "RLZ", "RLR"), layout in (:cell_stagger, :aligned, :ring_stagger)
        frel(x, y, z) = exp(-(x^2 + y^2) / 25.0) * (1.0 + 0.3x - 0.2y + 0.02x * y) * (1 + 0.3z)
        kw = Dict{Symbol,Any}(:geometry => geom, :iMin => 0.0, :iMax => 20.0, :num_cells => 10,
            :vars => Dict("a" => 1), :BCL => Dict("default" => R0), :BCR => Dict("default" => R0),
            :max_ring_points => 24, :capped_ring_layout => layout)
        if geom == "RLZ"
            kw[:kMin] = 0.0; kw[:kMax] = 2.0; kw[:kDim] = 6
            kw[:BCB] = Dict("default" => Chebyshev.R0); kw[:BCT] = Dict("default" => Chebyshev.R0)
        elseif geom == "RLR"
            kw[:kMin] = 0.0; kw[:kMax] = 2.0; kw[:num_cells_k] = 3
            kw[:BCB] = Dict("default" => R0); kw[:BCT] = Dict("default" => R0)
        end
        g = createGrid(SpringsteelGridParameters(; kw...))
        @test any(g.jbasis.data[r, 1].params.yDim == 24 for r in 1:g.params.iDim)
        @test any(g.jbasis.data[r, 1].params.yDim < 24 for r in 1:g.params.iDim)
        pts = getGridpoints(g)
        for i in axes(pts, 1)
            r, l = pts[i, 1], pts[i, 2]
            g.physical[i, 1, 1] = frel(r * cos(l), r * sin(l), size(pts, 2) == 3 ? pts[i, 3] : 0.0)
        end
        spectralTransform!(g); gridTransform!(g)
        ref = deepcopy(g); spectralTransform!(ref); gridTransform!(ref)

        z_fast = relocate_grid(g, (0.0, 0.0))
        @test maximum(abs.(z_fast.physical .- ref.physical)) < 1e-10
        z_slow = createGrid(g.params)
        Springsteel._relocate_core!(z_slow, g, (0.0, 0.0); boundary = :azimuthal_mean,
                                    out_of_bounds = :nan)
        @test maximum(abs.(z_slow.physical[:, :, 1] .- ref.physical[:, :, 1])) < 1e-10

        sh = (1.3, -0.7)
        fast = relocate_grid(g, sh)
        slow = createGrid(g.params)
        Springsteel._relocate_core!(slow, g, sh; boundary = :azimuthal_mean, out_of_bounds = :nan)
        @test maximum(abs.(fast.physical[:, :, 1] .- slow.physical[:, :, 1])) < 1e-6
        gi = deepcopy(g)
        relocate_grid!(gi, sh)
        @test gi.physical == fast.physical
    end

    @testset "save_grid / load_grid round-trips the cap" begin
        g = createGrid(rl_gp(; max_ring_points = 16, capped_ring_layout = :ring_stagger))
        sample!(g, gpoly); spectralTransform!(g)
        f = tempname() * ".jld2"
        save_grid(f, g)
        h = load_grid(f)
        @test h.params.max_ring_points == 16 && h.params.capped_ring_layout === :ring_stagger
        @test getGridpoints(h) == getGridpoints(g)
        @test h.spectral == g.spectral
        rm(f; force = true)
    end
end
