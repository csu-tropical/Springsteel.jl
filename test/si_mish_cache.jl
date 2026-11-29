# SI / SIx / SIxx at a spline's own mish points use basis weights tabulated once per
# spline template. These tests require the tabulated path to be BITWISE the per-point
# `basis()` evaluation it replaces (the arbitrary-points method, which is unchanged),
# for every boundary condition, cell count, quadrature and derivative order, and that
# calls with any other points behave exactly as before.

@testset "SI at the mish: tabulated basis weights" begin
    CB = CubicBSpline
    bits(x::Float64) = reinterpret(UInt64, x)
    bits(x::Float32) = reinterpret(UInt32, x)
    sameb(x, y) = length(x) == length(y) && all(bits(x[i]) == bits(y[i]) for i in eachindex(x, y))

    # Every cubic B-spline BC the package defines. PERIODIC only pairs with itself.
    bcs = [CB.R0, CB.R1T0, CB.R1T1, CB.R1T2, CB.R2T10, CB.R2T20, CB.R3, CB.R3X, CB.R1T1X]
    pairs = vcat([(l, r) for l in bcs for r in bcs], [(CB.PERIODIC, CB.PERIODIC)])
    rules = vcat([(m, :gauss) for m in 1:CB._MAX_GAUSS_MUBAR], [(m, :regular) for m in (1, 2, 3, 4, 7)])
    domains = [(0.0, 1.0), (-1.3, 2.9), (0.0, 300000.0), (1.0e-3, 1.7e-3)]
    ncells  = [1, 2, 3, 4, 7, 20]

    coeffs(n, s) = [sin(1.37 * i + s) * 10.0^(mod(i, 5) - 2) + (iseven(i) ? -0.0 : 0.25) for i in 1:n]

    ncase = 0; nbad = 0; nnocache = 0; nshared = 0; nskip = 0
    for (BCL, BCR) in pairs, (mb, quad) in rules, (x0, x1) in domains, nc in ncells
        # Keep the sweep affordable: every BC pair on two sizes, every size on a few pairs.
        (nc in (3, 20) || (BCL === BCR)) || continue
        sp = CB.SplineParameters(xmin = x0, xmax = x1, num_cells = nc, mubar = mb,
                                 quadrature = quad, BCL = BCL, BCR = BCR)
        s = try
            CB.Spline1D(sp)
        catch e
            # rejected as degenerate (too few cells for the BC set), or numerically singular
            # (one quadrature point in one cell); anything else is a real failure
            e isa ArgumentError || nameof(typeof(e)) === :PosDefException || rethrow()
            nskip += 1
            continue
        end
        s._mish_weights === nothing && (nnocache += 1)
        s._mish_weights === CB.Spline1D(sp)._mish_weights && (nshared += 1)
        s.a .= coeffs(sp.bDim, x0 + nc + mb)
        pts = collect(s.mishPoints)            # a different array: the per-point path
        n = sp.mishDim
        ref = [CB.SItransform(sp, s.a, pts, zeros(n), d) for d in 0:2]

        ncase += 1
        # in place, at the mish
        CB.SItransform!(s);                          nbad += !sameb(s.uMish, ref[1])
        u = fill(NaN, n); CB.SItransform(s, u);      nbad += !sameb(u, ref[1])
        u = fill(NaN, n); CB.SIxtransform(s, u);     nbad += !sameb(u, ref[2])
        u = fill(NaN, n); CB.SIxxtransform(s, u);    nbad += !sameb(u, ref[3])
        # allocating, at the mish
        nbad += !sameb(CB.SIxtransform(s), ref[2])
        nbad += !sameb(CB.SIxxtransform(s), ref[3])
        # explicit points that ARE the mish (identity)
        u = fill(NaN, n); CB.SItransform(s, s.mishPoints, u);    nbad += !sameb(u, ref[1])
        u = fill(NaN, n); CB.SIxtransform(s, s.mishPoints, u);   nbad += !sameb(u, ref[2])
        u = fill(NaN, n); CB.SIxxtransform(s, s.mishPoints, u);  nbad += !sameb(u, ref[3])
        # explicit points EQUAL to, but not, the mish (per-point path) — unchanged
        u = fill(NaN, n); CB.SIxtransform(s, pts, u);            nbad += !sameb(u, ref[2])
        # non-Vector{Float64} outputs: a view, and Float32 (rounded at every partial sum
        # in v1.3.0, so must still be)
        buf = fill(NaN, n + 2); CB.SIxtransform(s, view(buf, 2:n+1)); nbad += !sameb(buf[2:n+1], ref[2])
        r32 = CB.SItransform(sp, s.a, pts, zeros(Float32, n), 2)
        u32 = zeros(Float32, n); CB.SIxxtransform(s, u32);       nbad += !sameb(u32, r32)
        # a longer output: only the first mishDim entries are written
        u = fill(7.0, n + 3); CB.SItransform(s, u)
        nbad += !(sameb(u[1:n], ref[1]) && all(==(7.0), u[n+1:end]))
        # the integral path evaluates at the mish too
        f = [cos(0.7 * i) for i in 1:n]
        uI = zeros(n); CB.SIInttransform!(s, f, uI, 0.5)
        uR = CB.SItransform(sp, s.a, pts, zeros(n), 0) .+ 0.5   # s.a now holds aInt
        nbad += !sameb(uI, uR)
    end
    @test ncase > 300
    @test nbad == 0
    @test nnocache == 0          # every mish in the sweep is tabulated
    @test nshared == ncase       # one table per template, shared like mishPoints
    clear_basis_caches!()

    # Non-finite coefficients propagate exactly as before (NaN, ±Inf, -0.0).
    sp = CB.SplineParameters(xmin = 0.0, xmax = 1.0, num_cells = 6, BCL = CB.R0, BCR = CB.R0)
    s = CB.Spline1D(sp)
    nbad = 0
    for special in (NaN, Inf, -Inf, -0.0), at in (1, 2, 5, sp.bDim)
        s.a .= 0.0; s.a[at] = special
        for d in 0:2
            ref = CB.SItransform(sp, s.a, collect(s.mishPoints), zeros(sp.mishDim), d)
            u = zeros(sp.mishDim)
            d == 0 ? CB.SItransform(s, u) : d == 1 ? CB.SIxtransform(s, u) : CB.SIxxtransform(s, u)
            nbad += !sameb(u, ref)
        end
    end
    @test nbad == 0

    # Arbitrary points: unchanged, including the domain check and short outputs.
    s.a .= coeffs(sp.bDim, 0.3)
    xs = [0.0, 1.0e-12, 0.25, 1/3, 0.5, 0.999999, 1.0]
    @test sameb(CB.SItransform(s, xs, zeros(length(xs))),
                CB.SItransform(sp, s.a, xs, zeros(length(xs)), 0))
    @test_throws DomainError CB.SItransform(s, [0.5, 1.0 + 1e-9], zeros(2))
    @test_throws DomainError CB.SIxtransform(s, [-1e-9], zeros(1))
    @test_throws BoundsError CB.SItransform(s, zeros(sp.mishDim - 1))
    @test_throws BoundsError CB.SIxtransform(s, zeros(sp.mishDim - 1))

    # Steady-state calls at the mish do not allocate.
    u = zeros(sp.mishDim)
    CB.SItransform!(s); CB.SIxtransform(s, u); CB.SIxxtransform(s, u)
    @test (@allocated CB.SItransform!(s)) == 0
    @test (@allocated CB.SIxtransform(s, u)) == 0
    @test (@allocated CB.SIxxtransform(s, u)) == 0
end

@testset "SI at the mish: weight-table edge cases" begin
    CB = CubicBSpline
    sp = CB.SplineParameters(xmin = 0.0, xmax = 1.0, num_cells = 5, mubar = 3,
                             quadrature = :gauss, BCL = CB.R1T1, BCR = CB.R1T1)
    s = CB.Spline1D(sp)
    s.a .= [sin(0.9 * i) + 0.1 * i for i in 1:sp.bDim]

    # A BC the Gamma builder does not recognise has no (rank, rows) entry; GammaBC
    # itself is what raises for it.
    @test CB._bc_rank_rows(Dict("not-a-bc" => 0), :left) === nothing
    @test CB._bc_rank_rows(Dict("not-a-bc" => 0), :right) === nothing

    # A point that makes the per-point path throw (NaN cannot be converted to a node
    # index) yields no table, so such a spline keeps the per-point path and its errors.
    @test CB._build_mish_weights(sp, [0.25, NaN]) === nothing

    # Points at and next to the left edge touch fewer than four basis functions. The
    # tabulated sum over those short rows is bitwise the per-point evaluation.
    pts = [sp.xmin, sp.xmin + 1.0e-9, sp.xmax - 1.0e-9, sp.xmax]
    W = CB._build_mish_weights(sp, pts)
    @test W !== nothing
    @test any(!=(4), W.nterm)
    for d in 0:2
        u = zeros(length(pts))
        CB._si_mish_weights!(u, s.a, W, d + 1)
        ref = CB.SItransform(sp, s.a, pts, zeros(length(pts)), d)
        @test all(reinterpret(UInt64, u) .== reinterpret(UInt64, ref))
    end
end
