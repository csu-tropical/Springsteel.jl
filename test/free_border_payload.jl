# The secondary's FREE-FIT border payload: `compute_free_border_payload[!](meta, secondary)`.
#
# The mirror of `compute_interface_payload` for the other end of an interface: for every slot
# the parent's payload carries, the border trio of the secondary's own fit of its B-vector with
# the interface side's rank-3 constraint removed (R0 there, every other spline parameter and
# the other side's BC and border data the secondary's). Same `InterfacePayload` layout, slot
# order and normalisation (secondary-basis border coefficients), so a caller can blend the two
# elementwise and hand the blend to `apply_interface_payload!`.
#
# The reference for "free fit" here is independent of the implementation: a CLONE of the
# secondary grid built by `createGrid` from the secondary's own parameters with the freed
# side's BC replaced by NaturalBC (R0), transformed from the same B.
#
# Covered: per-mode grids (R, RZ, RR, RiRk, RRR), reused-spline grids (RL, RLZ, RLR, SL, SLZ,
# SLR), chains with the secondary on either side, two-sided secondaries (coarse-fine-coarse,
# embedded), ring caps (scalar and unequal per patch), and the axis patch with per-wavenumber
# splines (axis_regularity, wavenumber_cut = :ring_zeros). The RLZ three-argument tile
# `splineTransform!` does not read a child's border data (known, pre-existing); nothing here
# goes through it.

using Springsteel
using Random
using SharedArrays
using Test

const _FB_SS = Springsteel
const _FB_CB = Springsteel.CubicBSpline

# ── configurations ─────────────────────────────────────────────────────────────────────────

function fb_config(geom, topology, spans, cells; caps = nothing, nvars = 2, l_q = nothing,
                   extra = Dict{Symbol,Any}())
    vars = nvars == 1 ? Dict("u" => 1) : Dict("u" => 1, "w" => 2)
    cfg = Dict{Symbol,Any}(:topology => topology, :geometry => geom, :cells => cells,
        :vars => vars,
        :BCL => Dict(k => NaturalBC() for k in keys(vars)),
        :BCR => Dict(k => NaturalBC() for k in keys(vars)))
    l_q === nothing || (cfg[:l_q] = Dict("default" => l_q))
    caps === nothing || (cfg[:max_ring_points] = caps)
    cfg[topology === :chain ? :boundaries : :domains] = spans
    if geom in ("RZ", "RLZ", "SLZ")
        cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:kDim] = 4
        cfg[:BCB] = Dict(k => Chebyshev.R0 for k in keys(vars))
        cfg[:BCT] = Dict(k => Chebyshev.R0 for k in keys(vars))
    end
    if geom in ("RiRk", "RLR", "SLR", "RRR")
        cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:num_cells_k] = 2
    end
    if geom in ("RR", "RRR")
        cfg[:jMin] = 0.0; cfg[:jMax] = 3.0; cfg[:num_cells_j] = 3
    end
    merge!(cfg, extra)
    return cfg
end

# ── slots of an interface payload (the test's own copy of the layout) ──────────────────────
#
# (payload column, variable, spline, first spectral row, registry slot or nothing) for every
# slot the parent's payload fills: every mode of a per-mode grid; k = 0 and k ≤ kDim_couple of
# a reused-spline grid. Read from grid `g` (the secondary or its clone, same layout).
function fb_slots(meta, g)
    out = Tuple{Int,Int,_FB_CB.Spline1D,Int,Union{Nothing,Int}}[]
    b = g.params.b_iDim
    nv = meta.nvars
    if meta.scheme === :per_mode
        sdata = reshape(g.ibasis.data, :, nv)
        for v in 1:nv, l in 1:meta.n_modes
            push!(out, (l, v, sdata[l, v], (l - 1) * b + 1, nothing))
        end
    elseif meta.scheme === :reused_2d
        for v in 1:nv
            push!(out, (1, v, g.ibasis.data[1, v], 1, 0))
            for k in 1:meta.kDim_couple
                push!(out, (2k + 1, v, _FB_SS._wn_spline(g.ibasis, 2, v, k), (2k - 1) * b + 1, 2k))
                push!(out, (2k + 2, v, _FB_SS._wn_spline(g.ibasis, 3, v, k), 2k * b + 1, 2k + 1))
            end
        end
    else
        spz = 1 + 2meta.kDim_s
        for v in 1:nv, zb in 1:meta.b_kDim
            base = (zb - 1) * b * spz
            zs = (zb - 1) * spz
            push!(out, (zs + 1, v, g.ibasis.data[1, v], base + 1, zs))
            for k in 1:meta.kDim_couple
                p = 2(k - 1)
                push!(out, (zs + 2 + p, v, _FB_SS._wn_spline(g.ibasis, 2, v, k),
                            base + b + p * b + 1, zs + 1 + p))
                push!(out, (zs + 3 + p, v, _FB_SS._wn_spline(g.ibasis, 3, v, k),
                            base + b + (p + 1) * b + 1, zs + 2 + p))
            end
        end
    end
    return out
end

# The fit `gridTransform!` makes of one slot of `g`: the slot's B with its border data (the
# registry slot when the grid has one, else the spline's own ahat). Functional: reads only.
function fb_fit(g, spline, r1, v, reg, spectral = g.spectral)
    n = length(spline.a)
    b = Vector{Float64}(spectral[r1:r1 + n - 1, v])
    if !_FB_CB._has_ahat(spline)
        return _FB_CB.SAtransform(spline, b)
    end
    ahat = (reg !== nothing && _FB_SS._has_wavenumber_ahat(g)) ?
           Vector(_FB_SS._get_wavenumber_ahat(g, v, reg)) : copy(spline.ahat)
    return _FB_CB.SAtransform(spline, b, ahat)
end

fb_pos(side, n) = side === :left ? (1:3) : (n - 2:n)

# A clone of `g` whose `sides` carry NaturalBC (R0): the secondary's own free fit.
function fb_free_clone(g, sides)
    gp = g.params
    kw = Dict{Symbol,Any}(f => getfield(gp, f) for f in fieldnames(typeof(gp)))
    for s in sides
        kw[s === :left ? :BCL : :BCR] = Dict(k => NaturalBC() for k in keys(gp.vars))
    end
    c = createGrid(SpringsteelGridParameters(; kw...))
    c.spectral .= g.spectral
    return c
end

# The interfaces whose secondary is `g`
fb_links(mg, g) = [itf for itf in mg.mpg.interfaces if itf.secondary === g]

# The free clone of the secondary of `itf`, with the border data of every NON-freed R3X side
# (the parent payloads of the secondary's other interfaces) applied, as on the secondary.
function fb_clone_for(mg, itf, sides)
    s = itf.secondary
    c = fb_free_clone(s, sides)
    for o in fb_links(mg, s)
        o.metadata.secondary_side in sides && continue
        apply_interface_payload!(o.metadata, c, compute_interface_payload(o.metadata, o.primary))
    end
    return c
end

# Reference free payload: the clone's fit of every slot, its trio on the interface side.
function fb_ref_free(meta, clone)
    border = zeros(3, meta.n_slots, meta.nvars)
    for (col, v, sp, r1, reg) in fb_slots(meta, clone)
        a = fb_fit(clone, sp, r1, v, reg)
        border[:, col, v] = a[fb_pos(meta.secondary_side, length(a))]
    end
    return border
end

# Every per-slot fit of `g` minus the clone's, relative to the largest coefficient.
function fb_slot_fit_diff(meta, g, clone)
    d = 0.0; s = 0.0
    for ((col, v, sp, r1, reg), (_, _, spc, _, regc)) in zip(fb_slots(meta, g), fb_slots(meta, clone))
        a = fb_fit(g, sp, r1, v, reg)
        ac = fb_fit(clone, spc, r1, v, regc)
        d = max(d, maximum(abs, a .- ac)); s = max(s, maximum(abs, ac))
    end
    return d / max(s, 1.0)
end

reldiff(x, y) = maximum(abs, x .- y) / max(maximum(abs, y), 1e-300)

# Does the payload couple every slot the secondary can hold content in? Then a whole
# gridTransform! of the secondary can be compared with the clone's.
function fb_couples_all(meta, g)
    meta.scheme === :per_mode && return true
    return meta.kDim_couple >= _FB_SS._secondary_top_wavenumber(g, meta.kDim_s)
end

# ── fields ─────────────────────────────────────────────────────────────────────────────────

Xc(x) = 1.0 + 0.3x - 0.05x^2 + 0.004x^3                 # cubic: exact for the splines
function fb_fill_cartesian!(mg)
    for g in mg.mpg.patches
        pts = getGridpoints(g)
        geom = g.params.geometry
        for i in axes(pts, 1), v in 1:length(g.params.vars)
            p = pts[i, :]
            f = Xc(p[1])
            geom in ("RR", "RRR") && (f *= 1.0 - 0.2p[2])
            geom in ("RZ", "RiRk") && (f *= 1.0 + 0.4p[2])
            geom == "RRR" && (f *= 1.0 + 0.4p[3])
            g.physical[i, v, 1] = v * f
        end
    end
    spectralTransform!(mg)
    multiGridTransform!(mg)
    return mg
end

# cylindrical: q(z) Σ A_k(r) cos(k λ + 0.37 k), every A_k a cubic in r (capped_rings_multipatch)
qz(z) = 1.0 + 0.4z
fb_free(k) = (k, r -> (1 + 0.5(r / 64) - 0.3(1 + 0.1k) * (r / 64)^2 + 0.2(r / 64)^3) / (1 + k))
fb_pinned(k, r0) = (k, r -> ((r - r0) / 16)^3 / (1 + k))
fb_low(K) = [fb_free(k) for k in 0:K]
function fb_F(comps, r, λ, z, kmax)
    s = 0.0
    for (k, A) in comps
        k <= kmax || continue
        s += A(r) * (k == 0 ? 1.0 : cos(k * λ + 0.37k))
    end
    return s * qz(z)
end
function fb_fill_cyl!(mg, comps)
    for g in mg.mpg.patches
        pts = getGridpoints(g)
        kfill = g.jbasis.data[1, 1].params.yDim ÷ 2 - 1
        for i in axes(pts, 1), v in 1:length(g.params.vars)
            z = size(pts, 2) == 3 ? pts[i, 3] : 0.0
            g.physical[i, v, 1] = v * fb_F(comps, pts[i, 1], pts[i, 2], z, kfill)
        end
    end
    spectralTransform!(mg)
    multiGridTransform!(mg)
    return mg
end

# smooth but not representable: exercises every slot and the filter
function fb_fill_rough!(mg; seed = 7)
    rng = MersenneTwister(seed)
    c = randn(rng, 6)
    for g in mg.mpg.patches
        pts = getGridpoints(g)
        for i in axes(pts, 1), v in 1:length(g.params.vars)
            p = pts[i, :]
            f = sin(c[1] + 0.7p[1]) + 0.3cos(c[2] + 1.3p[1])
            length(p) >= 2 && (f *= 1.0 + 0.3sin(c[3] + 2p[2]) + 0.2cos(c[4] + 3p[2]))
            length(p) >= 3 && (f *= 1.0 + 0.2p[3] + 0.1sin(c[5] * p[3]))
            g.physical[i, v, 1] = v * f + 0.1v
        end
    end
    spectralTransform!(mg)
    multiGridTransform!(mg)
    return mg
end

# ── grid families ──────────────────────────────────────────────────────────────────────────

const FB_CART = ("R", "RZ", "RR", "RiRk", "RRR")
const FB_CYL = ("RL", "RLZ", "RLR")
const FB_SPH = ("SL", "SLZ", "SLR")

fb_spans(geom) = geom in FB_SPH ? [0.3, 1.0, 2.4] : [1.0, 4.0, 10.0]

# chains with the secondary on the right (inner patch finer) and on the left (outer finer),
# a coarse-fine-coarse chain (middle patch receives on both sides) and an embedded nest
function fb_layouts(geom)
    sph = geom in FB_SPH
    sph && return [("chain, secondary right", :chain, [0.3, 1.0, 2.4], [7, 7]),
                   ("chain, secondary left", :chain, [0.3, 1.0, 2.4], [4, 16])]
    return [("chain, secondary right", :chain, [1.0, 4.0, 10.0], [6, 6]),
            ("chain, secondary left", :chain, [1.0, 4.0, 10.0], [3, 12]),
            ("coarse-fine-coarse", :chain, [8.0, 24.0, 32.0, 48.0], [8, 8, 8]),
            ("embedded", :embedded, [(8.0, 40.0), (16.0, 32.0)], [16, 16])]
end

# ═══════════════════════════════════════════════════════════════════════════════════════════

@testset "Free-fit border payload (compute_free_border_payload)" begin

    measured = Dict{String,Float64}()
    note!(key, x) = (measured[key] = max(get(measured, key, 0.0), x))

    # ── (a) layout identity ─────────────────────────────────────────────────────────────────
    @testset "layout identical to the parent payload: $geom, $name" for
            geom in (FB_CART..., FB_CYL..., FB_SPH...), (name, topo, spans, cells) in fb_layouts(geom)
        mg = fb_fill_rough!(createMultiGrid(fb_config(geom, topo, spans, cells)))
        for itf in mg.mpg.interfaces
            meta = itf.metadata
            P = compute_interface_payload(meta, itf.primary)
            F = compute_free_border_payload(meta, itf.secondary)
            @test F isa InterfacePayload
            @test typeof(F.border) == typeof(P.border)
            @test size(F.border) == size(P.border)
            @test (F.scheme, F.side, F.nvars, F.n_slots) == (P.scheme, P.side, P.nvars, P.n_slots)
            # the same slots are filled (the coupled ones); the rest are zero in both
            filled = falses(meta.n_slots, meta.nvars)
            for (col, v, _, _, _) in fb_slots(meta, itf.secondary)
                filled[col, v] = true
            end
            unfilled = [(c, v) for c in 1:meta.n_slots, v in 1:meta.nvars if !filled[c, v]]
            @test all(iszero(F.border[j, c, v]) for (c, v) in unfilled, j in 1:3)
            @test all(iszero(P.border[j, c, v]) for (c, v) in unfilled, j in 1:3)
            # in-place = allocating, bitwise
            G = Springsteel._allocate_payload(meta)
            G.border .= NaN
            @test compute_free_border_payload!(G, meta, itf.secondary) === G
            @test G.border == F.border
            # the payload is accepted by the border-data path
            apply_interface_payload!(meta, itf.secondary, F)
        end
    end

    # ── (b) consistency: an exactly representable field equal on both patches gives F = P ───
    @testset "F = P for a shared exact field: $geom, $name" for geom in FB_CART,
            (name, topo, spans, cells) in fb_layouts(geom)
        mg = fb_fill_cartesian!(createMultiGrid(fb_config(geom, topo, spans, cells; l_q = 0.0)))
        for itf in mg.mpg.interfaces
            P = compute_interface_payload(itf.metadata, itf.primary)
            F = compute_free_border_payload(itf.metadata, itf.secondary)
            r = reldiff(F.border, P.border)
            note!("consistency per_mode", r)
            @test r < 1e-11
        end
    end

    A3 = [8.0, 16.0, 32.0, 64.0]
    A2 = [8.0, 16.0, 32.0]
    CFC = [8.0, 24.0, 32.0, 48.0]
    EMB = [(8.0, 40.0), (16.0, 32.0)]
    cyl_cases = [
        # name, topology, spans, cells, caps, components
        ("uncapped chain", :chain, A2, 8, nothing, fb_low(7)),
        ("uncapped coarse-fine-coarse", :chain, CFC, 8, nothing, fb_low(7)),
        ("uncapped embedded", :embedded, EMB, [16, 16], nothing, fb_low(7)),
        ("scalar cap", :chain, A2, 8, 32, fb_low(7)),
        ("stepped caps, doubling outward", :chain, A3, 8, [16, 32, 64], fb_low(15)),
        ("caps x4 outward", :chain, A2, 8, [16, 64], fb_low(15)),
        ("capped inside uncapped", :chain, A2, 8, [16, 0], fb_low(15)),
        ("uncapped inside capped", :chain, A2, 8, [0, 32],
            vcat(fb_low(7), [fb_pinned(k, 16.0) for k in (9, 12)])),
        ("cap decreasing outward", :chain, A2, 8, [32, 16],
            vcat(fb_low(3), [fb_pinned(k, 16.0) for k in 4:7])),
        ("coarse-fine-coarse, unequal caps", :chain, CFC, 8, [16, 32, 64],
            vcat(fb_low(3), [fb_pinned(k, 24.0) for k in 4:7], [fb_free(k) for k in 8:15])),
        ("embedded, outer carries more", :embedded, EMB, [16, 16], [32, 16], fb_low(7)),
        ("embedded, inner carries more", :embedded, EMB, [16, 16], [16, 32], fb_low(3))]

    @testset "F = P for a shared exact field: $geom, $name" for geom in FB_CYL,
            (name, topo, spans, cells, caps, comps) in cyl_cases
        mg = fb_fill_cyl!(createMultiGrid(fb_config(geom, topo, spans, cells; caps = caps, l_q = 0.0)),
                          comps)
        for itf in mg.mpg.interfaces
            P = compute_interface_payload(itf.metadata, itf.primary)
            F = compute_free_border_payload(itf.metadata, itf.secondary)
            r = reldiff(F.border, P.border)
            note!("consistency $geom", r)
            @test r < 1e-11
        end
    end

    # ── (c) the free fit, and the round trip through the border-data path ───────────────────
    function check_round_trip(mg; free_both = false, tag = "")
        for itf in mg.mpg.interfaces
            meta = itf.metadata
            s = itf.secondary
            two = length(fb_links(mg, s)) == 2
            sides = (free_both && two) ? (:left, :right) : (meta.secondary_side,)
            F = compute_free_border_payload(meta, s; free_sides = sides)
            clone = fb_clone_for(mg, itf, sides)
            # not a trivial pass: on these fields the free fit is far from the parent's trio
            P = compute_interface_payload(meta, itf.primary)
            @test reldiff(F.border, P.border) > 1e-6
            # F is the clone's (the free fit's) border trio, slot by slot
            r = reldiff(F.border, fb_ref_free(meta, clone))
            note!("free fit vs R0 clone$tag", r)
            @test r < 1e-10
            # feed F back (on both freed sides when both are freed)
            apply_interface_payload!(meta, s, F)
            if length(sides) == 2
                o = only(x for x in fb_links(mg, s) if x !== itf)
                apply_interface_payload!(o.metadata, s,
                    compute_free_border_payload(o.metadata, s; free_sides = sides))
            end
            r = fb_slot_fit_diff(meta, s, clone)
            note!("round trip per slot$tag", r)
            @test r < 1e-10
            if fb_couples_all(meta, s) && (length(sides) == 2 || !two ||
                    all(fb_couples_all(o.metadata, s) for o in fb_links(mg, s)))
                gridTransform!(s); gridTransform!(clone)
                r = reldiff(s.physical, clone.physical)
                note!("round trip gridTransform!$tag", r)
                @test r < 1e-10
            end
            # restore the secondary's parent border data for the next interface
            for o in fb_links(mg, s)
                apply_interface_payload!(o.metadata, s, compute_interface_payload(o.metadata, o.primary))
            end
            _FB_SS._clear_wavenumber_ahat!(clone)
        end
    end

    @testset "round trip: $geom, $name" for geom in (FB_CART..., FB_CYL..., FB_SPH...),
            (name, topo, spans, cells) in fb_layouts(geom)
        mg = fb_fill_rough!(createMultiGrid(fb_config(geom, topo, spans, cells)))   # l_q 2 (default)
        check_round_trip(mg)
    end

    @testset "round trip, both sides freed: $geom" for geom in (FB_CART..., FB_CYL...)
        for (name, topo, spans, cells) in fb_layouts(geom)[3:4]
            mg = fb_fill_rough!(createMultiGrid(fb_config(geom, topo, spans, cells)))
            check_round_trip(mg; free_both = true, tag = " (both sides)")
        end
    end

    @testset "round trip with ring caps: $geom, $name" for geom in FB_CYL,
            (name, topo, spans, cells, caps, _) in cyl_cases
        mg = fb_fill_rough!(createMultiGrid(fb_config(geom, topo, spans, cells; caps = caps)))
        check_round_trip(mg; tag = " (caps)")
    end

    # the axis patch: per-wavenumber splines (axis regularity BCs, ring-zero constraints) and
    # the interface on its right; inner patch finer, so it is the secondary
    @testset "round trip on the axis patch (per-wavenumber splines): $geom, caps $caps" for
            geom in FB_CYL, caps in (nothing, [16, 32])
        extra = Dict{Symbol,Any}(:axis_regularity => Dict("u" => :scalar, "w" => :vector),
                                 :wavenumber_cut => Dict("default" => :ring_zeros),
                                 :max_wavenumber => Dict("default" => 6))
        mg = createMultiGrid(fb_config(geom, :chain, [0.0, 8.0, 24.0], 8; caps = caps, extra = extra))
        s = mg.mpg.interfaces[1].secondary
        @test s === mg.mpg.patches[1] && !isempty(s.ibasis.wn)
        @test any(sp.params.zero_mish_left > 0 for sp in s.ibasis.wn)
        fb_fill_rough!(mg)
        check_round_trip(mg; tag = " (axis)")
    end

    # ── (d) blend: (1 - a) P + a F gives (1 - a) pinned fit + a free fit ─────────────────────
    @testset "blend is the same blend of the fits: $geom" for geom in (FB_CART..., FB_CYL..., FB_SPH...)
        name, topo, spans, cells = fb_layouts(geom)[1]
        mg = fb_fill_rough!(createMultiGrid(fb_config(geom, topo, spans, cells)))
        itf = mg.mpg.interfaces[1]
        meta, s = itf.metadata, itf.secondary
        P = compute_interface_payload(meta, itf.primary)
        F = compute_free_border_payload(meta, s)
        fits(pl) = begin
            apply_interface_payload!(meta, s, pl)
            gridTransform!(s)
            ([fb_fit(s, sp, r1, v, reg) for (_, v, sp, r1, reg) in fb_slots(meta, s)], copy(s.physical))
        end
        aP, phP = fits(P)
        aF, phF = fits(F)
        for a in (0.3, 0.9)
            B = Springsteel._allocate_payload(meta)
            B.border .= (1 - a) .* P.border .+ a .* F.border
            aB, phB = fits(B)
            r = maximum(reldiff(aB[i], (1 - a) .* aP[i] .+ a .* aF[i]) for i in eachindex(aB))
            note!("blend per slot", r)
            @test r < 1e-11
            if fb_couples_all(meta, s)
                r = reldiff(phB, (1 - a) .* phP .+ a .* phF)
                note!("blend gridTransform!", r)
                @test r < 1e-11
            end
        end
        apply_interface_payload!(meta, s, P)
    end

    # the blend on the tiled path that reads a child's border data (RL, RLR; 3-arg
    # splineTransform!): the tile's A-coefficients of every coupled slot are the free fit's
    @testset "tiled child sees the fed-back free fit: $geom" for geom in ("RL", "RLR")
        mg = fb_fill_rough!(createMultiGrid(fb_config(geom, :chain, A2, 8; caps = [16, 32])))
        itf = mg.mpg.interfaces[1]
        meta, s = itf.metadata, itf.secondary
        B = copy(s.spectral)
        F = compute_free_border_payload(meta, s)
        clone = fb_clone_for(mg, itf, (meta.secondary_side,))
        apply_interface_payload!(meta, s, F)
        shared = SharedArray{Float64}(size(B)); shared[:, :] .= B
        tile = calcTileSizes(s, 2)[1]
        splineTransform!(shared, s, tile)          # writes the patch's A into s.spectral
        d = 0.0
        for ((_, v, sp, r1, reg), (_, _, spc, _, regc)) in zip(fb_slots(meta, s), fb_slots(meta, clone))
            n = length(sp.a)
            d = max(d, reldiff(s.spectral[r1:r1 + n - 1, v], fb_fit(clone, spc, r1, v, regc)))
        end
        note!("tiled round trip", d)
        @test d < 1e-10
        s.spectral .= B
        apply_interface_payload!(meta, s, compute_interface_payload(meta, itf.primary))
        _FB_SS._clear_wavenumber_ahat!(clone)
    end

    # ── (e) no mutation of either patch ─────────────────────────────────────────────────────
    function snapshot(g)
        sps = vcat(vec(g.ibasis.data), vec(g.ibasis.wn))
        reg = _FB_SS._has_wavenumber_ahat(g) ?
              Dict(v => copy(M) for (v, M) in _FB_SS._WN_AHAT_REGISTRY[objectid(g)]) : nothing
        return (copy(g.spectral), copy(g.physical),
                [(copy(sp.b), copy(sp.a), copy(sp.ahat)) for sp in sps], reg)
    end
    @testset "no mutation: $geom" for geom in (FB_CART..., FB_CYL..., FB_SPH...)
        for (name, topo, spans, cells) in fb_layouts(geom)
            mg = fb_fill_rough!(createMultiGrid(fb_config(geom, topo, spans, cells)))
            before = [snapshot(g) for g in mg.mpg.patches]
            for itf in mg.mpg.interfaces
                compute_free_border_payload(itf.metadata, itf.secondary)
                length(fb_links(mg, itf.secondary)) == 2 &&
                    compute_free_border_payload(itf.metadata, itf.secondary; free_sides = (:left, :right))
            end
            after = [snapshot(g) for g in mg.mpg.patches]
            @test isequal(before, after)
        end
    end

    # ── (f) existing behaviour unchanged when the function is not called (or is) ────────────
    @testset "multigrid transforms bitwise unchanged: $geom" for geom in (FB_CART..., FB_CYL...)
        name, topo, spans, cells = fb_layouts(geom)[3]
        mk() = fb_fill_rough!(createMultiGrid(fb_config(geom, topo, spans, cells)))
        mA = mk(); mB = mk()
        for itf in mB.mpg.interfaces
            compute_free_border_payload(itf.metadata, itf.secondary)
        end
        multiGridTransform!(mA); multiGridTransform!(mB)
        @test all(gA.physical == gB.physical for (gA, gB) in zip(mA.mpg.patches, mB.mpg.patches))
        @test all(compute_interface_payload(iA.metadata, iA.primary).border ==
                  compute_interface_payload(iB.metadata, iB.primary).border
                  for (iA, iB) in zip(mA.mpg.interfaces, mB.mpg.interfaces))
    end

    # ── B from an explicit array (the tiled / distributed callers' B) ───────────────────────
    @testset "explicit B array: $geom" for geom in ("RiRk", "RL", "RLR")
        name, topo, spans, cells = fb_layouts(geom)[1]
        mg = fb_fill_rough!(createMultiGrid(fb_config(geom, topo, spans, cells)))
        itf = mg.mpg.interfaces[1]
        meta, s = itf.metadata, itf.secondary
        F0 = compute_free_border_payload(meta, s)
        @test compute_free_border_payload(meta, s, s.spectral).border == F0.border
        shared = SharedArray{Float64}(size(s.spectral)); shared[:, :] .= s.spectral
        @test compute_free_border_payload(meta, s, shared).border == F0.border
        B2 = 2.0 .* s.spectral
        F2 = compute_free_border_payload(meta, s, B2)
        keep = copy(s.spectral); s.spectral .= B2
        @test F2.border == compute_free_border_payload(meta, s).border
        s.spectral .= keep
    end

    # ── refusals ────────────────────────────────────────────────────────────────────────────
    @testset "refusals" begin
        mg = fb_fill_rough!(createMultiGrid(fb_config("RL", :chain, A2, 8)))
        itf = mg.mpg.interfaces[1]
        meta, s, p = itf.metadata, itf.secondary, itf.primary
        other = meta.secondary_side === :left ? :right : :left
        @test_throws ArgumentError compute_free_border_payload(meta, p)          # not the secondary's layout
        @test_throws ArgumentError compute_free_border_payload(meta, s; free_sides = (other,))
        @test_throws ArgumentError compute_free_border_payload(meta, s; free_sides = (:top,))
        @test_throws ArgumentError compute_free_border_payload(meta, s, zeros(3, 2))
        mgz = createMultiGrid(fb_config("RLZ", :chain, A2, 8))
        @test_throws ArgumentError compute_free_border_payload(mgz.mpg.interfaces[1].metadata, s)
        bad = InterfacePayload(meta.scheme, meta.secondary_side, meta.nvars, meta.n_slots - 2,
                               zeros(3, meta.n_slots - 2, meta.nvars))
        @test_throws ArgumentError compute_free_border_payload!(bad, meta, s)
        bad = InterfacePayload(meta.scheme, other, meta.nvars, meta.n_slots,
                               zeros(3, meta.n_slots, meta.nvars))
        @test_throws ArgumentError compute_free_border_payload!(bad, meta, s)
    end

    for k in sort(collect(keys(measured)))
        println("  free border payload, measured max relative difference: ", rpad(k, 44),
                " ", measured[k])
    end
end
