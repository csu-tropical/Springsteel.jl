# Interface payloads must not depend on leftover state in the shared splines.
#
# The Fourier-azimuth grids (RL, RLZ, RLR, SL, SLZ, SLR) solve every wavenumber, every
# vertical level of a variable on the same few radial splines, so a spline's `ahat` holds
# whichever slot was solved last. A patch that is itself an R3X child keeps its per-slot
# border data in the wavenumber registry; the payload it sends to its own child (the middle
# patch of a 3+ patch chain) must be solved with that slot's `ahat`, as `gridTransform!`
# does. Likewise a child that receives on BOTH sides (embedded nest, or the finest patch of
# a coarse-fine-coarse chain) must keep both sides' border trios in every slot.
#
# The reference payload here is solved with the functional `SAtransform(spline, b, ahat)`
# from the parent's spectral stripe and the registry slot, so it reads no shared state.

using Springsteel
using Random
using Test

const _PS_SS = Springsteel
const _PS_CB = Springsteel.CubicBSpline

function _ps_ref_payload(meta, g)
    border = zeros(3, meta.n_slots, meta.nvars)
    has = _PS_SS._has_wavenumber_ahat(g)
    b_iDim = g.params.b_iDim
    kDp = g.params.iDim + g.params.patchOffsetL
    C = meta.coupling_matrix
    idx = collect(meta.primary_node_indices)
    solve(sp, v, first, slot) = begin
        b = g.spectral[first:first + b_iDim - 1, v]
        ahat = has ? Vector(_PS_SS._get_wavenumber_ahat(g, v, slot)) : copy(sp.ahat)
        C * _PS_CB.SAtransform(sp, b, ahat)[idx]
    end
    for v in 1:meta.nvars
        if meta.scheme === :per_mode
            sdata = reshape(g.ibasis.data, :, meta.nvars)
            for l in 1:meta.n_modes
                sp = sdata[l, v]
                border[:, l, v] = C * _PS_CB.SAtransform(sp,
                    g.spectral[(l - 1) * b_iDim + 1:l * b_iDim, v], copy(sp.ahat))[idx]
            end
        elseif meta.scheme === :reused_2d
            border[:, 1, v] = solve(g.ibasis.data[1, v], v, 1, 0)
            for k in 1:meta.kDim_couple
                border[:, 2k + 1, v] = solve(_PS_SS._wn_spline(g.ibasis, 2, v, k), v,
                                             (2k - 1) * b_iDim + 1, 2k)
                border[:, 2k + 2, v] = solve(_PS_SS._wn_spline(g.ibasis, 3, v, k), v,
                                             2k * b_iDim + 1, 2k + 1)
            end
        else
            spz_p = 1 + 2kDp
            spz_s = 1 + 2meta.kDim_s
            for zb in 1:meta.b_kDim
                base = (zb - 1) * b_iDim * spz_p
                border[:, (zb - 1) * spz_s + 1, v] =
                    solve(g.ibasis.data[1, v], v, base + 1, (zb - 1) * spz_p)
                for k in 1:meta.kDim_couple
                    p = 2(k - 1)
                    border[:, (zb - 1) * spz_s + 2k, v] =
                        solve(_PS_SS._wn_spline(g.ibasis, 2, v, k), v,
                              base + b_iDim + p * b_iDim + 1, (zb - 1) * spz_p + 1 + p)
                    border[:, (zb - 1) * spz_s + 2k + 1, v] =
                        solve(_PS_SS._wn_spline(g.ibasis, 3, v, k), v,
                              base + b_iDim + (p + 1) * b_iDim + 1, (zb - 1) * spz_p + 2 + p)
                end
            end
        end
    end
    return border
end

# Overwrite every transform spline's working state with noise: what another variable,
# level or wavenumber (or an evaluation) left behind. Only `ahat`, `b` and `a` matter to a
# payload; the registry is not touched.
function _ps_dirty!(g, rng)
    for sp in g.ibasis.data
        sp.ahat .= randn(rng, length(sp.ahat))
        sp.b .= randn(rng, length(sp.b))
        sp.a .= randn(rng, length(sp.a))
    end
    for sp in g.ibasis.wn
        sp.ahat .= randn(rng, length(sp.ahat))
    end
end

_ps_f3(r, λ, z) = exp(-r / 3) * (1 + 0.5cos(λ) + 0.3sin(2λ) + 0.2cos(3λ)) * (1 + z + cos(3z))
_ps_f2(r, λ)    = exp(-r / 3) * (1 + 0.5cos(λ) + 0.3sin(2λ) + 0.2cos(3λ))

function _ps_fill!(mg, nv)
    for p in mg.mpg.patches
        pts = getGridpoints(p)
        for v in 1:nv, i in 1:size(pts, 1)
            nd = size(pts, 2)
            p.physical[i, v, 1] = v * (nd == 3 ? _ps_f3(pts[i, 1], pts[i, 2], pts[i, 3]) :
                                       nd == 2 ? _ps_f2(pts[i, 1], pts[i, 2]) : exp(-pts[i, 1] / 3))
        end
    end
    spectralTransform!(mg)
    return mg
end

function _ps_axis!(cfg, geom, vars)
    if geom in ("RLR", "SLR")
        cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:num_cells_k] = 6
    elseif geom in ("RLZ", "SLZ")
        cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:kDim] = 8
        cfg[:BCB] = Dict(k => Chebyshev.R0 for k in keys(vars))
        cfg[:BCT] = Dict(k => Chebyshev.R0 for k in keys(vars))
    elseif geom == "RiRk"
        cfg[:kMin] = 0.0; cfg[:kMax] = 2.0; cfg[:num_cells_k] = 6
    end
    return cfg
end

function _ps_chain(geom, bnds; nv = 2, cells = 8, cap = 0)
    vars = nv == 1 ? Dict("u" => 1) : Dict("u" => 1, "w" => 2)
    cfg = Dict{Symbol,Any}(:topology => :chain, :geometry => geom, :boundaries => bnds,
        :cells => cells, :vars => vars,
        :BCL => Dict(k => NaturalBC() for k in keys(vars)),
        :BCR => Dict(k => NaturalBC() for k in keys(vars)))
    cap > 0 && (cfg[:max_ring_points] = cap)
    return _ps_fill!(createMultiGrid(_ps_axis!(cfg, geom, vars)), nv)
end

function _ps_embedded(geom; cap = 0)
    vars = Dict("u" => 1)
    cfg = Dict{Symbol,Any}(:topology => :embedded, :geometry => geom,
        :domains => [(0.0, 10.0), (2.0, 6.0)], :cells => [10, 8], :vars => vars,
        :BCL => Dict("u" => NaturalBC()), :BCR => Dict("u" => NaturalBC()))
    cap > 0 && (cfg[:max_ring_points] = cap)
    return _ps_fill!(createMultiGrid(_ps_axis!(cfg, geom, vars)), 1)
end

# Every patch caps its own GLOBAL ring index i' = r + patchOffsetL; returns how many patches
# hold both uncapped and capped rings (the cap falls inside them).
function _ps_check_cap(mg, cap)
    mixed = 0
    for p in mg.mpg.patches
        off = p.params.patchOffsetL
        N = [p.jbasis.data[r, 1].params.yDim for r in 1:p.params.iDim]
        @test N == [min(4 + 4(r + off), cap) for r in 1:p.params.iDim]
        mixed += (any(<(cap), N) && any(==(cap), N))
    end
    return mixed
end

# Every interface of a multigrid: the payload applied by multiGridTransform!, a fresh
# compute, and a compute after the shared splines were dirtied all equal the reference;
# two computes in a row are bitwise identical.
function _ps_check_chain(mg; rng = MersenneTwister(7))
    multiGridTransform!(mg)
    for itf in mg.mpg.interfaces
        meta = itf.metadata
        g = itf.primary
        R = _ps_ref_payload(meta, g)
        tol = 1e-12 * maximum(abs, R)
        @test maximum(abs, itf._payload_buf.border .- R) <= tol
        P1 = compute_interface_payload(meta, g).border
        @test maximum(abs, P1 .- R) <= tol
        P2 = compute_interface_payload(meta, g).border
        @test P2 == P1                                        # idempotent
        _ps_dirty!(g, rng)
        P3 = compute_interface_payload(meta, g).border
        @test maximum(abs, P3 .- R) <= tol
    end
end

const _PS_RADIAL = Dict(3 => [0.0, 1.0, 3.0, 7.0], 4 => [0.0, 1.0, 3.0, 7.0, 15.0])
const _PS_COLAT  = Dict(3 => [0.0, 0.2, 0.6, 1.4], 4 => [0.0, 0.1, 0.3, 0.7, 1.5])

@testset "Interface payloads independent of shared-spline state" begin

    @testset "$geom $(n)-patch chain (wavenumbers ≥ 1, several levels)" for
            geom in ("RL", "RLZ", "RLR", "SL", "SLZ", "SLR"), n in (3, 4)
        bnds = geom[1] == 'S' ? _PS_COLAT[n] : _PS_RADIAL[n]
        _ps_check_chain(_ps_chain(geom, bnds))
    end

    @testset "$geom 2-patch chain" for geom in ("RL", "RLZ", "RLR")
        _ps_check_chain(_ps_chain(geom, [0.0, 1.0, 3.0]))
    end

    @testset "per-mode $geom 3-patch chain (dedicated splines, regression guard)" for
            geom in ("R", "RiRk")
        mg = _ps_chain(geom, [0.0, 1.0, 3.0, 7.0]; nv = 2)
        multiGridTransform!(mg)
        for itf in mg.mpg.interfaces
            R = _ps_ref_payload(itf.metadata, itf.primary)
            tol = 1e-12 * maximum(abs, R)
            @test maximum(abs, itf._payload_buf.border .- R) <= tol
            P1 = compute_interface_payload(itf.metadata, itf.primary).border
            @test P1 == compute_interface_payload(itf.metadata, itf.primary).border
            @test maximum(abs, P1 .- R) <= tol
        end
    end

    # A child receiving on both sides keeps both trios in every registry slot.
    function check_both_sides(mg)
        multiGridTransform!(mg)
        nchecked = 0
        for g in mg.mpg.patches
            ifs = [itf for itf in mg.mpg.interfaces if itf.secondary === g]
            length(ifs) == 2 || continue
            for itf in ifs
                meta = itf.metadata
                P = itf._payload_buf.border
                worst = 0.0
                for v in 1:meta.nvars, s in 1:meta.n_slots
                    col = _PS_SS._get_wavenumber_ahat(g, v, s - 1)
                    n = length(col)
                    trio = meta.secondary_side === :left ? col[1:3] : col[n-2:n]
                    worst = max(worst, maximum(abs, trio .- P[:, s, v]))
                end
                @test worst <= 1e-14 * max(1.0, maximum(abs, P))
            end
            # and the payloads themselves are right
            for itf in ifs
                R = _ps_ref_payload(itf.metadata, itf.primary)
                @test maximum(abs, itf._payload_buf.border .- R) <= 1e-12 * maximum(abs, R)
            end
            nchecked += 1
        end
        @test nchecked == 1
    end

    @testset "$geom both-sides child: coarse-fine-coarse chain" for geom in ("RL", "RLZ", "RLR")
        check_both_sides(_ps_chain(geom, [0.0, 4.0, 6.0, 10.0]; nv = 1))
    end

    @testset "$geom both-sides child: embedded" for geom in ("RL", "RLZ", "RLR")
        check_both_sides(_ps_embedded(geom))
    end

    # Capped rings (max_ring_points) on the reused-spline cylinders: the cap falls inside a
    # middle or inner patch, which caps its own global ring index; the payload kernels index
    # registry slots by wavenumber, not by ring, so the fix must hold unchanged.
    @testset "capped rings: $geom 3-patch chain (cap 112 inside patch 2)" for
            geom in ("RL", "RLZ", "RLR")
        mg = _ps_chain(geom, _PS_RADIAL[3]; cap = 112)
        @test _ps_check_cap(mg, 112) == 1
        _ps_check_chain(mg)
    end
    @testset "capped rings: $geom both-sides child, coarse-fine-coarse (cap 112)" for
            geom in ("RL", "RLZ", "RLR")
        mg = _ps_chain(geom, [0.0, 4.0, 6.0, 10.0]; nv = 1, cap = 112)
        @test _ps_check_cap(mg, 112) == 1
        check_both_sides(mg)
        _ps_check_chain(mg)
    end
    @testset "capped rings: $geom both-sides child, embedded (cap 40)" for
            geom in ("RL", "RLZ", "RLR")
        mg = _ps_embedded(geom; cap = 40)
        @test _ps_check_cap(mg, 40) >= 1
        check_both_sides(mg)
        _ps_check_chain(mg)
    end

    # The fix must keep a child whose BOTH borders are fed alive across steps: repeat the
    # transform cycle and require identical registries (no slot drifts to another's data).
    @testset "RLR both-sides child: repeated cycles are stable" begin
        mg = _ps_embedded("RLR")
        multiGridTransform!(mg)
        inner = mg.mpg.patches[2]
        M1 = copy(_PS_SS._WN_AHAT_REGISTRY[objectid(inner)][1])
        multiGridTransform!(mg)
        @test _PS_SS._WN_AHAT_REGISTRY[objectid(inner)][1] == M1
    end
end
