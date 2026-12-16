# Per-patch ring caps on multigrids: `createMultiGrid(:max_ring_points => [N₁, N₂, …])`.
#
# Each patch applies its own cap to its own global ring index (patchOffsetL), so at an
# interface the two sides can carry different ring point counts and different top
# wavenumbers K = N/4 - 1. The coupling rule that makes every such pair exact:
#
#   * the primary (coarse) side sends the R3X border trio of every wavenumber the SECONDARY
#     carries (k ≤ K_s); wavenumbers above K_s are not sent. A secondary keeps no border data
#     for a wavenumber none of its rings carries, so its rings, `evaluate_grid_points`,
#     relocation and tiles all see the same field (before this rule a secondary with a
#     smaller cap kept the primary's k > K_s borders in its registry: invisible on the rings,
#     present in every per-point evaluation -- measured 0.11 to 0.28 of the field's size in
#     section 3 -- and aliased back onto the rings by relocation when the caps differ by 4x);
#   * a wavenumber the secondary carries but the primary does not (K_p < k ≤ K_s) gets a
#     zero border trio: the primary's field has no such content at the interface, and R3X
#     makes the secondary match the primary there (value, ∂r, ∂²r). This is the rule the
#     uncapped chain has always applied to the wavenumbers of a finer outer secondary.
#
# So the multigrid reproduces exactly any field each patch can hold whose components above
# the primary's K vanish to third order at that primary's interface. The analytic fields
# below are built that way: cubic radial profiles (exact for the cubic B-splines at l_q = 0)
# for every wavenumber, and (r - r_iface)³ profiles for the wavenumbers that only the
# secondary of an interface carries.

@testset "Per-patch ring caps on multigrids" begin

    # ── configurations ──────────────────────────────────────────────────────────────────────

    function pc_config(geom, topology, spans, cells, caps; layouts = nothing, nvars = 1)
        vars = nvars == 1 ? Dict("u" => 1) : Dict("u" => 1, "w" => 2)
        cfg = Dict{Symbol,Any}(:topology => topology, :geometry => geom, :cells => cells,
            :vars => vars, :l_q => Dict("default" => 0.0),
            :BCL => Dict(k => NaturalBC() for k in keys(vars)),
            :BCR => Dict(k => NaturalBC() for k in keys(vars)))
        caps === nothing || (cfg[:max_ring_points] = caps)
        layouts === nothing || (cfg[:capped_ring_layout] = layouts)
        cfg[topology === :chain ? :boundaries : :domains] = spans
        if geom == "RLZ"
            cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:kDim] = 4
            cfg[:BCB] = Dict(k => Chebyshev.R0 for k in keys(vars))
            cfg[:BCT] = Dict(k => Chebyshev.R0 for k in keys(vars))
        elseif geom == "RLR"
            cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:num_cells_k] = 2
        end
        return cfg
    end

    # Ring capacity (top wavenumber N/4 - 1) of ring r of a patch, and its range over the patch
    ring_N(g, r) = g.jbasis.data[r, 1].params.yDim
    kcap(g, r) = ring_N(g, r) ÷ 4 - 1
    kmin_patch(g) = kcap(g, 1)
    kmax_patch(g) = kcap(g, g.params.iDim)

    # ── analytic fields ─────────────────────────────────────────────────────────────────────
    #
    # F(r, λ, z) = q(z) Σ_c A_c(r) cos(k_c λ + 0.37 k_c); every A_c is a cubic in r.
    qz(z) = 1.0 + 0.4z
    free(k) = (k, r -> (1 + 0.5(r / 64) - 0.3(1 + 0.1k) * (r / 64)^2 + 0.2(r / 64)^3) / (1 + k))
    pinned(k, r0) = (k, r -> ((r - r0) / 16)^3 / (1 + k))
    function F(comps, r, λ, z, kmax)
        s = 0.0
        for (k, A) in comps
            k <= kmax || continue
            s += A(r) * (k == 0 ? 1.0 : cos(k * λ + 0.37k))
        end
        return s * qz(z)
    end
    # sample every patch with the components its rings can hold without aliasing (k < N/2 on
    # the patch's smallest ring); the patch's own transform then drops K < k < N/2
    function fill_mg!(mg, comps)
        for g in mg.mpg.patches
            pts = getGridpoints(g)
            kfill = ring_N(g, 1) ÷ 2 - 1
            for i in axes(pts, 1), v in 1:length(g.params.vars)
                z = size(pts, 2) == 3 ? pts[i, 3] : 0.0
                g.physical[i, v, 1] = v * F(comps, pts[i, 1], pts[i, 2], z, kfill)
            end
        end
        spectralTransform!(mg)
        multiGridTransform!(mg)
        return mg
    end
    # largest error of each patch against the field truncated to the patch's top wavenumber
    function patch_errors(mg, comps)
        errs = Float64[]
        for g in mg.mpg.patches
            pts = getGridpoints(g)
            K = kmin_patch(g)
            @assert kmax_patch(g) >= maximum(first, comps) || K == kmax_patch(g)
            e = 0.0
            for i in axes(pts, 1), v in 1:length(g.params.vars)
                z = size(pts, 2) == 3 ? pts[i, 3] : 0.0
                e = max(e, abs(g.physical[i, v, 1] - v * F(comps, pts[i, 1], pts[i, 2], z, K)))
            end
            push!(errs, e)
        end
        return errs
    end

    # per-point evaluation on a patch (RL, RLR) at its own gridpoints = its ring values
    function ring_consistency(g)
        geom = g.params.geometry
        geom == "RLZ" && return 0.0                      # no per-point evaluator for RLZ
        pts = getGridpoints(g)
        if geom == "RL"
            e = evaluate_grid_points(g, pts)
            return maximum(abs, e[:, :, 1] .- g.physical[:, :, 1])
        end
        cols = unique(pts[:, 1:2]; dims = 1)
        zq = getGridpoints(g)[1:g.params.kDim, 3]
        e = evaluate_grid_points(g, cols, zq)
        # rows of physical: ring by ring, λ then z — the same as the column order here
        return maximum(abs, e[:, :, 1] .- g.physical[:, :, 1])
    end

    # C² continuity at every interface: both sides evaluated at the interface radius, summed
    # to the secondary's top wavenumber (the band the interface couples), slots value, ∂r, ∂²r
    function interface_jumps(mg)
        jumps = Float64[]
        for itf in mg.mpg.interfaces
            p, s = itf.primary, itf.secondary
            p.params.geometry == "RLZ" && continue
            r_if = itf.metadata.secondary_side === :left ? s.params.iMin : s.params.iMax
            λs = collect(range(0, 2π; length = 41))[1:40]
            pts = hcat(fill(r_if, length(λs)), λs)
            km = fill(kmax_patch(s), length(λs))
            if p.params.geometry == "RL"
                ep = evaluate_grid_points(p, pts; kmax = km)
                es = evaluate_grid_points(s, pts; kmax = km)
            else
                zq = [0.3, 1.1]
                ep = evaluate_grid_points(p, pts, zq; kmax = km)
                es = evaluate_grid_points(s, pts, zq; kmax = km)
            end
            push!(jumps, maximum(abs, ep[:, :, 1:3] .- es[:, :, 1:3]) / max(1.0, maximum(abs, ep[:, :, 1:3])))
        end
        return jumps
    end

    # ── 1. configuration: scalar or one value per patch ─────────────────────────────────────

    @testset "per-patch caps and layouts reach their patches" begin
        cfg = pc_config("RL", :chain, [8.0, 16.0, 32.0, 64.0], 4, [16, 32, 0];
                        layouts = [:aligned, :ring_stagger, :cell_stagger])
        mg = createMultiGrid(cfg)
        @test [p.params.max_ring_points for p in mg.mpg.patches] == [16, 32, 0]
        @test [p.params.capped_ring_layout for p in mg.mpg.patches] == [:aligned, :ring_stagger, :cell_stagger]
        # tuples, strings and a scalar layout with a per-patch cap
        cfg[:max_ring_points] = (16, 32, 64); cfg[:capped_ring_layout] = "aligned"
        mg = createMultiGrid(cfg)
        @test [p.params.max_ring_points for p in mg.mpg.patches] == [16, 32, 64]
        @test all(p.params.capped_ring_layout === :aligned for p in mg.mpg.patches)
        cfg[:capped_ring_layout] = ["aligned", "cell_stagger", "ring_stagger"]
        mg = createMultiGrid(cfg)
        @test [p.params.capped_ring_layout for p in mg.mpg.patches] == [:aligned, :cell_stagger, :ring_stagger]
        # embedded: one value per domain
        ecfg = pc_config("RLR", :embedded, [(8.0, 40.0), (16.0, 32.0)], [16, 16], [32, 16])
        @test [p.params.max_ring_points for p in createMultiGrid(ecfg).mpg.patches] == [32, 16]
    end

    @testset "per-patch cap refusals" begin
        base = pc_config("RL", :chain, [8.0, 16.0, 32.0], 4, [16, 32])
        msg(cfg) = try createMultiGrid(cfg); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
        bad(caps) = (c = copy(base); c[:max_ring_points] = caps; msg(c))
        @test occursin("one value per patch", bad([16, 32, 64]))       # 3 values, 2 patches
        @test occursin("one value per patch", bad([16]))
        @test occursin("patch 2", bad([16, 30]))                        # not a multiple of 4
        @test occursin("patch 1", bad([4, 32]))                         # below ring 1's 8 points
        @test occursin("patch 2", bad([16, -8]))
        @test occursin("patch 1", bad([16.5, 32]))                      # not an integer
        @test occursin("patch 2", bad([16, "32"]))
        badl(l) = (c = copy(base); c[:capped_ring_layout] = l; msg(c))
        @test occursin("one value per patch", badl([:aligned]))
        @test occursin("patch 2", badl([:aligned, :bogus]))
        @test occursin("patch 1", badl([3, :aligned]))
        e = pc_config("RL", :embedded, [(8.0, 40.0), (16.0, 32.0)], [16, 16], [32, 16, 8])
        @test occursin("one value per patch", msg(e))
        # a per-patch cap on a geometry without a capped ring rule is refused by the patch
        s = pc_config("SL", :chain, [0.1, 0.5, 1.3], 4, [16, 32])
        @test_throws ArgumentError createMultiGrid(s)
    end

    # ── 2. existing scalar-cap configurations are unchanged ────────────────────────────────
    #
    # (a) a scalar and the same value spelled once per patch are the same grids, bitwise;
    # (b) the coupling now stops at the secondary's top wavenumber. With one cap for the whole
    #     radius no primary carries a wavenumber above its secondary's top one, so the border
    #     trios the coupling used to send above it were exact zeros (asserted here against a
    #     functional solve of the primary, no shared state), and leaving them out changes no
    #     bit; the uncapped grids are untouched (their top wavenumber is iDim + patchOffsetL).

    # the border trio the coupling would send for wavenumber k (cos, sin) at vertical level zb
    function sent_trio(itf, v, k, part; zb = 1)
        meta, g = itf.metadata, itf.primary
        has = Springsteel._has_wavenumber_ahat(g)
        b_iDim = g.params.b_iDim
        kDp = g.params.iDim + g.params.patchOffsetL
        sp = Springsteel._wn_spline(g.ibasis, part + 1, v, k)
        if meta.scheme === :reused_2d
            first = (2k - 2 + part) * b_iDim + 1
            slot = 2k + part - 1
        else
            spz = 1 + 2kDp
            first = (zb - 1) * b_iDim * spz + b_iDim + (2(k - 1) + part - 1) * b_iDim + 1
            slot = (zb - 1) * spz + 2(k - 1) + part
        end
        b = g.spectral[first:first + b_iDim - 1, v]
        ahat = has ? Vector(Springsteel._get_wavenumber_ahat(g, v, slot)) : copy(sp.ahat)
        return meta.coupling_matrix * Springsteel.CubicBSpline.SAtransform(sp, b, ahat)[collect(meta.primary_node_indices)]
    end

    scalar_cases = [
        ("chain, cap inside patch 2", :chain, [0.0, 1.0, 3.0, 7.0], 8, 112),
        ("coarse-fine-coarse", :chain, [0.0, 4.0, 6.0, 10.0], 8, 112),
        ("embedded", :embedded, [(0.0, 10.0), (2.0, 6.0)], [10, 8], 40),
        ("stepped-looking annuli, one cap", :chain, [8.0, 16.0, 32.0], 8, 32)]
    @testset "scalar cap unchanged: $geom, $name" for geom in ("RL", "RLZ", "RLR"),
            (name, topo, spans, cells, cap) in scalar_cases
        comps = [free(k) for k in 0:6]
        a = fill_mg!(createMultiGrid(pc_config(geom, topo, spans, cells, cap; nvars = 2)), comps)
        np = length(a.mpg.patches)
        b = fill_mg!(createMultiGrid(pc_config(geom, topo, spans, cells, fill(cap, np); nvars = 2)), comps)
        for (pa, pb) in zip(a.mpg.patches, b.mpg.patches)
            @test pa.physical == pb.physical && pa.spectral == pb.spectral
        end
        nz = 0
        for itf in a.mpg.interfaces
            meta = itf.metadata
            kp = itf.primary.params.iDim + itf.primary.params.patchOffsetL
            old = min(kp, meta.kDim_s)                           # the former coupling range
            @test meta.kDim_couple == min(old, kmax_patch(itf.secondary))
            nzb = meta.scheme === :reused_2d ? 1 : meta.b_kDim
            for v in 1:meta.nvars, k in (meta.kDim_couple + 1):old, part in 1:2, zb in 1:nzb
                @test all(==(0.0), sent_trio(itf, v, k, part; zb = zb))
                nz += 1
            end
        end
    end

    @testset "uncapped multigrids: coupling range unchanged ($geom)" for geom in ("RL", "RLZ", "RLR")
        mg = createMultiGrid(pc_config(geom, :chain, [0.0, 4.0, 6.0, 10.0], 8, nothing))
        for itf in mg.mpg.interfaces
            kp = itf.primary.params.iDim + itf.primary.params.patchOffsetL
            @test itf.metadata.kDim_couple == min(kp, itf.metadata.kDim_s)
        end
    end

    # ── 3. interfaces between patches with different caps ──────────────────────────────────
    #
    # Chains of annuli start at r = 8 (global rings from 13 or 25 on), so every capped ring holds
    # its patch's cap (the first ring is already at or above it) and every uncapped ring carries
    # more than 15 wavenumbers. (A patch whose ring count still grows inside it is a different
    # matter: a wavenumber its inner rings do not carry is fitted through zeros there, so the
    # per-point evaluation at those rings is not their ring value -- on one patch, capped or
    # not, as before.) Tolerances 1e-12 relative to the field's size; measured (aarch64, Julia
    # 1.12) exactness ≤ 2.8e-14, ring consistency ≤ 7.5e-15, interface jumps ≤ 3.4e-15. Without
    # the coupling stopping at K_s the ring consistency of every secondary with a smaller top
    # wavenumber than its primary was 0.11 to 0.28 (all other numbers unchanged).
    A3 = [8.0, 16.0, 32.0, 64.0]          # DX 1, 2, 4: each inner patch is the secondary
    A2 = [8.0, 16.0, 32.0]
    CFC = [8.0, 24.0, 32.0, 48.0]         # DX 2, 1, 2: the middle patch receives on both sides
    EMB = [(8.0, 40.0), (16.0, 32.0)]     # DX 2 outer, 1 inner
    low(K) = [free(k) for k in 0:K]
    interface_cases = [
        # name, topology, spans, cells, caps, components, exact?
        ("stepped, doubling outward", :chain, A3, 8, [16, 32, 64], low(15), true),
        ("caps x4 outward", :chain, A2, 8, [16, 64], low(15), true),
        ("capped inside uncapped", :chain, A2, 8, [16, 0], low(15), true),
        ("uncapped inside capped", :chain, A2, 8, [0, 32],
            vcat(low(7), [pinned(k, 16.0) for k in (9, 12)]), true),
        ("cap decreasing outward", :chain, A2, 8, [32, 16],
            vcat(low(3), [pinned(k, 16.0) for k in 4:7]), true),
        ("coarse-fine-coarse, increasing", :chain, CFC, 8, [16, 32, 64],
            vcat(low(3), [pinned(k, 24.0) for k in 4:7], [free(k) for k in 8:15]), true),
        ("coarse-fine-coarse, decreasing", :chain, CFC, 8, [48, 32, 16],
            vcat(low(3), [pinned(k, 32.0) for k in 4:7], [free(k) for k in 8:11]), true),
        ("embedded, outer carries more", :embedded, EMB, [16, 16], [32, 16], low(7), true),
        ("embedded, uncapped outer", :embedded, EMB, [16, 16], [0, 16], low(7), true),
        # the inner nest carries k = 4..7 that the outer cannot send; both its borders are
        # then held at zero for those wavenumbers, which no cubic profile satisfies at both
        # ends: exact for the band both carry, C² continuous and ring-consistent above it
        ("embedded, inner carries more", :embedded, EMB, [16, 16], [16, 32], low(3), true),
        ("embedded, inner carries more (k 4..7 present)", :embedded, EMB, [16, 16], [16, 32], low(7), false),
        ("embedded, uncapped inner", :embedded, EMB, [16, 16], [16, 0], low(7), false)]

    @testset "$geom: $name" for geom in ("RL", "RLZ", "RLR"),
            (name, topo, spans, cells, caps, comps, exact) in interface_cases
        mg = fill_mg!(createMultiGrid(pc_config(geom, topo, spans, cells, caps)), comps)
        # ring counts follow each patch's own cap on its own global ring index
        for (g, cap) in zip(mg.mpg.patches, caps)
            off = g.params.patchOffsetL
            @test [ring_N(g, r) for r in 1:g.params.iDim] ==
                  [cap == 0 ? 4 + 4(r + off) : min(4 + 4(r + off), cap) for r in 1:g.params.iDim]
        end
        scale = maximum(abs, mg.mpg.patches[end].physical[:, :, 1])
        if exact
            @test maximum(patch_errors(mg, comps)) < 1e-12 * scale
        else
            # the primary (outer domain) is exact; the inner nest is not compared to F
            # (measured 0.21 of the field's size: k = 4..7 held at zero at both its borders)
            @test patch_errors(mg, comps)[1] < 1e-12 * scale
        end
        for g in mg.mpg.patches
            @test ring_consistency(g) < 1e-12 * scale
        end
        geom == "RLZ" || @test maximum(interface_jumps(mg)) < 1e-12
    end

    # ── 4. the stepped configuration ────────────────────────────────────────────────────────
    #
    # Annuli of constant ring count, the cap doubling from one annulus to the next: every ring
    # of a patch has exactly its cap, and a field with structure up to EACH patch's own top
    # wavenumber (here 3, 7, 15, 31) round-trips through multiGridTransform! in that patch.
    @testset "stepped annuli: constant count per patch ($geom)" for geom in ("RL", "RLZ", "RLR")
        caps = [16, 32, 64, 128]
        mg = createMultiGrid(pc_config(geom, :chain, [8.0, 16.0, 32.0, 64.0, 128.0], 6, caps;
                                       nvars = 2))
        for (g, cap) in zip(mg.mpg.patches, caps)
            @test all(ring_N(g, r) == cap for r in 1:g.params.iDim)
            @test kmin_patch(g) == kmax_patch(g) == cap ÷ 4 - 1
        end
        @test length(getGridpoints(mg.mpg.patches[2])) ÷ (geom == "RL" ? 2 : 3) ==
              mg.mpg.patches[2].params.iDim * 32 * max(1, mg.mpg.patches[2].params.kDim)
        comps = low(31)
        fill_mg!(mg, comps)
        scale = maximum(abs, mg.mpg.patches[end].physical[:, :, 1])
        errs = patch_errors(mg, comps)
        @test maximum(errs) < 1e-12 * scale              # measured ≤ 1.3e-14
        for g in mg.mpg.patches
            @test ring_consistency(g) < 1e-12 * scale
        end
        geom == "RLZ" || @test maximum(interface_jumps(mg)) < 1e-12
    end

    # ── 5. relocation, save/load and tiles of a per-patch-capped multigrid ─────────────────

    # Zero shift is a transform round trip on every patch (measured ≤ 4.4e-15 relative). With
    # caps ×4 the inner patch's former k > K borders reached k ≥ N/2 and aliased into its own
    # band on relocation (measured 5.1e-3 relative on RL, RLZ and RLR before the coupling
    # stopped at K_s; caps ×2 stay below N/2 and were not affected).
    @testset "relocate_grid! on per-patch caps ($geom, caps $caps)" for
            geom in ("RL", "RLZ", "RLR"), caps in ([16, 32], [16, 64])
        mg = fill_mg!(createMultiGrid(pc_config(geom, :chain, A2, 6, caps)), low(15))
        before = [copy(g.physical[:, :, 1]) for g in mg.mpg.patches]
        scale = maximum(abs, before[end])
        relocate_grid!(mg, (0.0, 0.0))
        for (g, ref) in zip(mg.mpg.patches, before)
            @test maximum(abs, g.physical[:, :, 1] .- ref) < 1e-12 * scale
        end
        # a shift: every patch relocates as the same patch on its own would (an identical
        # multigrid, relocated patch by patch; the coupled borders live in a registry keyed by
        # the grid object, so a deepcopy would not carry them)
        mg2 = fill_mg!(createMultiGrid(pc_config(geom, :chain, A2, 6, caps)), low(15))
        mg3 = fill_mg!(createMultiGrid(pc_config(geom, :chain, A2, 6, caps)), low(15))
        relocate_grid!(mg2, (0.7, -0.4))
        for (g, s) in zip(mg2.mpg.patches, mg3.mpg.patches)
            relocate_grid!(s, (0.7, -0.4))
            @test isequal(g.physical[:, :, 1], s.physical[:, :, 1])
            @test all(isfinite, g.physical[:, :, 1])
        end
    end

    @testset "save_grid / load_grid round-trips each patch's cap ($geom)" for geom in ("RL", "RLR")
        mg = fill_mg!(createMultiGrid(pc_config(geom, :chain, A2, 6, [16, 32];
                                                layouts = [:aligned, :ring_stagger])), low(7))
        for g in mg.mpg.patches
            f = tempname() * ".jld2"
            save_grid(f, g)
            h = load_grid(f)
            @test h.params.max_ring_points == g.params.max_ring_points
            @test h.params.capped_ring_layout === g.params.capped_ring_layout
            @test h.params.patchOffsetL == g.params.patchOffsetL
            @test getGridpoints(h) == getGridpoints(g)
            @test h.spectral == g.spectral
            rm(f; force = true)
        end
    end

    # The tiles of each patch reproduce the patch. On RLZ only the patch that receives no border
    # data is compared: the RLZ three-argument splineTransform!(shared, patch, tile) does not
    # reload the coupled borders of an R3X child (the RL and RLR ones do). That is independent
    # of the cap -- measured 4.1 on an uncapped RLZ chain as well -- and is left as it is.
    @testset "tiles of per-patch-capped patches ($geom)" for geom in ("RL", "RLZ", "RLR")
        mg = fill_mg!(createMultiGrid(pc_config(geom, :chain, A2, 8, [16, 32])), low(7))
        for patch in mg.mpg.patches
            geom == "RLZ" && any(itf.secondary === patch for itf in mg.mpg.interfaces) && continue
            nz = max(1, patch.params.kDim)
            rows_of(r) = ring_N(patch, r) * nz
            B = copy(patch.spectral)
            tiles = calcTileSizes(patch, 2)
            shared = SharedArray{Float64}(size(B)); shared[:, :] .= B
            for tile in tiles
                @test tile.params.max_ring_points == patch.params.max_ring_points
                splineTransform!(shared, patch, tile)
                phys = zeros(Float64, size(tile.physical))
                tileTransform!(shared, tile, phys, tile.spectral)
                r0 = tile.params.patchOffsetL - patch.params.patchOffsetL
                row0 = sum(rows_of(r) for r in 1:r0; init = 0)
                ref = patch.physical[(row0 + 1):(row0 + size(phys, 1)), :, 1]
                @test maximum(abs, phys[:, :, 1] .- ref) < 1e-10 * maximum(abs, ref)
            end
        end
    end
end
