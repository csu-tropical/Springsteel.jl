# Chebyshev calculus against exact polynomial calculus.
#
# A Chebyshev1D column holds `zDim = M + 1` A-coefficients in the DCT-I (Chebyshev-Gauss-
# Lobatto) convention of `CItransform`:
#
#     u(ξ) = a[1] T_0(ξ) + 2 Σ_{k=2}^{M} a[k] T_{k-1}(ξ) + a[M+1] T_M(ξ),
#     ξ = (z - offset) / scale,  scale = -(zmax - zmin)/2,  offset = (zmin + zmax)/2,
#
# i.e. the first and the LAST coefficient carry half the weight of the others. Every
# derivative and integral of the column is a polynomial too, so it is checked here against
# the exact calculus of that polynomial at every node, endpoints included, with closed forms
# T'_n(±1) = (±1)^(n+1) n², T''_n(±1) = (±1)^n n²(n²-1)/3 written out independently of the
# package. Up to v1.5.0 the derivative recurrence gave the last coefficient full weight: the
# error, a_M T'_M(ξ)/scale, vanishes at the interior nodes but is (M² |a_M| / |scale|) at the
# two end levels, and its derivative made d²u/dz² wrong at every node.

using Springsteel
using Test
using LinearAlgebra

const _CC = Springsteel.Chebyshev

_cc_T(n, x) = cos(n * acos(clamp(x, -1.0, 1.0)))
function _cc_Tp(n, x)
    n == 0 && return 0.0
    abs(abs(x) - 1) < 1e-14 && return sign(x)^(n + 1) * n^2
    return n * sin(n * acos(x)) / sqrt(1 - x^2)
end
function _cc_Tpp(n, x)
    n < 2 && return 0.0
    abs(abs(x) - 1) < 1e-14 && return sign(x)^n * n^2 * (n^2 - 1) / 3
    t = acos(x); s = sin(t)
    return (-n^2 * cos(n * t) * s + n * sin(n * t) * cos(t)) / s^3
end
_cc_w(k, N) = (k == 1 || k == N) ? 1.0 : 2.0
_cc_xi(cp, z) = (z - 0.5 * (cp.zmin + cp.zmax)) / (-0.5 * (cp.zmax - cp.zmin))
# exact value / d/dz / d²/dz² of the polynomial held by `a`, at physical z
function _cc_exact(cp, a, z, order)
    N = length(a); x = _cc_xi(cp, z); sc = -0.5 * (cp.zmax - cp.zmin)
    f = order == 0 ? _cc_T : order == 1 ? _cc_Tp : _cc_Tpp
    return sum(_cc_w(k, N) * a[k] * f(k - 1, x) for k in 1:N) / sc^order
end
# exact antiderivative (in z) of the polynomial held by `a`, zero at zmin (ξ = +1)
function _cc_exact_int(cp, a, z)
    N = length(a); sc = -0.5 * (cp.zmax - cp.zmin)
    c = [_cc_w(k, N) * a[k] for k in 1:N]              # plain Chebyshev coefficients c_0..c_M
    F(y) = c[1] * _cc_T(1, y) + (N > 1 ? c[2] * _cc_T(2, y) / 4 : 0.0) +
           sum((c[j+1] * (_cc_T(j + 1, y) / (2(j + 1)) - _cc_T(j - 1, y) / (2(j - 1))) for j in 2:N-1); init = 0.0)
    return sc * (F(_cc_xi(cp, z)) - F(1.0))
end
_cc_rel(got, ex) = maximum(abs.(got .- ex)) / max(maximum(abs, ex), 1e-300)

const _CC_BCS = [(_CC.R0, _CC.R0), (_CC.R1T0, _CC.R0), (_CC.R1T1, _CC.R0), (_CC.R0, _CC.R1T0),
                 (_CC.R0, _CC.R1T1), (_CC.R1T0, _CC.R1T0), (_CC.R1T1, _CC.R1T1),
                 (_CC.R1T0, _CC.R1T1), (_CC.R1T1, _CC.R1T0)]
_cc_name(bc) = first(keys(bc)) == "R0" ? "R0" : first(keys(bc)) == "α0" ? "R1T0" : "R1T1"

# c(z) = z(L - z) r(z) with r linear: c(0) = c(L) = 0, c'(0) = gB, c'(L) = gT
_cfix(z, L, gB, gT)   = z * (L - z) * (gB / L + (-(gT + gB) / L^2) * z)
_cfixz(z, L, gB, gT)  = (L - 2z) * (gB / L - (gT + gB) / L^2 * z) + z * (L - z) * (-(gT + gB) / L^2)
_cfixzz(z, L, gB, gT) = -2 * (gB / L - (gT + gB) / L^2 * z) + 2 * (L - 2z) * (-(gT + gB) / L^2)

@testset "Chebyshev calculus is exact for the represented polynomial" begin

    @testset "d/dz and d²/dz² at every node ($(_cc_name(b))/$(_cc_name(t)), bDim $bD of 17)" for
            (b, t) in _CC_BCS, bD in (17, 12)
        cp = _CC.ChebyshevParameters(zmin = 0.5, zmax = 2.5, zDim = 17, bDim = bD, BCB = b, BCT = t)
        col = _CC.Chebyshev1D(cp)
        col.uMish .= exp.(-0.7 .* col.mishPoints) .+ 0.2 .* col.mishPoints .^ 2 .+ 0.4 .* cos.(2.9 .* col.mishPoints)
        _CC.CBtransform!(col); _CC.CAtransform!(col)
        a = copy(col.a); z = col.mishPoints
        ex1 = [_cc_exact(cp, a, zi, 1) for zi in z]
        ex2 = [_cc_exact(cp, a, zi, 2) for zi in z]
        @test _cc_rel(_CC.CItransform!(col), [_cc_exact(cp, a, zi, 0) for zi in z]) < 1e-13
        ux = _CC.CIxtransform(col)
        @test _cc_rel(ux, ex1) < 1e-12
        @test abs(ux[1] - ex1[1]) / maximum(abs, ex1) < 1e-12        # zmin
        @test abs(ux[end] - ex1[end]) / maximum(abs, ex1) < 1e-12    # zmax
        ux2 = zeros(cp.zDim); _CC.CIxtransform(col, ux2)
        @test ux2 == ux
        @test _CC.CIxtransform(cp, col.fftPlan, a, zeros(cp.zDim)) == ux
        uxx = _CC.CIxxtransform(col)
        @test _cc_rel(uxx, ex2) < 1e-11
        uxx2 = zeros(cp.zDim); _CC.CIxxtransform(col, uxx2)
        @test uxx2 == uxx
        # the boundary conditions hold in the derivative the transform reports
        b == _CC.R1T1 && @test abs(ux[1])   < 1e-12 * maximum(abs, ux)
        t == _CC.R1T1 && @test abs(ux[end]) < 1e-12 * maximum(abs, ux)
        # the output buffer's last entry is set, not inherited from earlier contents
        dirty = fill(1.0e3, cp.zDim)
        @test _CC.CIxtransform(cp, col.fftPlan, a, dirty) == ux
    end

    @testset "polynomials of degree M (a_M ≠ 0) and a smooth function" begin
        M = 12
        cp = _CC.ChebyshevParameters(zmin = -1.0, zmax = 3.0, zDim = M + 1, bDim = M + 1,
                                     BCB = _CC.R0, BCT = _CC.R0)
        col = _CC.Chebyshev1D(cp)
        p(z)   = (z - 0.3)^M / 50.0 + 2z^3 - z
        pz(z)  = M * (z - 0.3)^(M - 1) / 50.0 + 6z^2 - 1
        pzz(z) = M * (M - 1) * (z - 0.3)^(M - 2) / 50.0 + 12z
        # unfiltered DCT-I interpolant (CBtransform's bDim == zDim filter damps the top
        # coefficients by exp(-36 (k/N)^36), which would hide a_M)
        col.a .= (col.fftPlan * p.(col.mishPoints)) ./ (2 * M)
        @test abs(col.a[end]) > 1e-2                          # the top coefficient is not small
        @test _cc_rel(_CC.CIxtransform(col), pz.(col.mishPoints)) < 1e-12
        @test _cc_rel(_CC.CIxxtransform(col), pzz.(col.mishPoints)) < 1e-11
        # smooth, non-polynomial: spectral accuracy at every node, endpoints included
        cp2 = _CC.ChebyshevParameters(zmin = 0.0, zmax = 2.0, zDim = 25, bDim = 25,
                                      BCB = _CC.R0, BCT = _CC.R0)
        col2 = _CC.Chebyshev1D(cp2)
        col2.uMish .= sin.(1.3 .* col2.mishPoints) .* exp.(0.4 .* col2.mishPoints)
        _CC.CBtransform!(col2); _CC.CAtransform!(col2)
        g1(z) = (1.3cos(1.3z) + 0.4sin(1.3z)) * exp(0.4z)
        g2(z) = ((0.16 - 1.69) * sin(1.3z) + 2 * 0.4 * 1.3 * cos(1.3z)) * exp(0.4z)
        @test _cc_rel(_CC.CIxtransform(col2), g1.(col2.mishPoints)) < 1e-11
        @test _cc_rel(_CC.CIxxtransform(col2), g2.(col2.mishPoints)) < 1e-9
    end

    @testset "indefinite integral (C0 at zmin), N = $N" for N in (5, 8, 17)
        cp = _CC.ChebyshevParameters(zmin = 1.0, zmax = 4.0, zDim = N, bDim = N,
                                     BCB = _CC.R0, BCT = _CC.R0)
        col = _CC.Chebyshev1D(cp)
        z = col.mishPoints
        for a in ([1.0; zeros(N - 1)], [zeros(N - 2); 1.0; 0.0], [zeros(N - 1); 1.0],
                  [sin(1.7k) for k in 1:N])
            ex = [_cc_exact_int(cp, a, zi) for zi in z]
            got = _CC.CIInttransform(cp, col.fftPlan, a, 0.0)
            @test _cc_rel(got, ex) < 1e-13
            @test _CC.CIInttransform(cp, col.fftPlan, a, 2.5) ≈ got .+ 2.5 atol = 1e-13
        end
        # ∫(d/dz u) = u - u(zmin) at every node, for any coefficients
        a = [cos(0.9k) / k for k in 1:N]
        col.a .= a
        u = copy(_CC.CItransform!(col))
        ax = _CC.CIxcoefficients(cp, a, zeros(N))
        @test _cc_rel(_CC.CIInttransform(cp, col.fftPlan, ax, u[1]), u) < 1e-12
        # d/dz(∫u) = u when ∫u is representable (a_M = 0)
        a0 = [a[1:N-1]; 0.0]
        col.a .= a0
        u0 = copy(_CC.CItransform!(col))
        aint = _CC.CIIntcoefficients(cp, a0, 0.0)
        @test _cc_rel(col.fftPlan * _CC.CIxcoefficients(cp, aint, zeros(N)), u0) < 1e-12
        # the column form uses the column's own coefficients
        col.a .= a
        @test _CC.CIInttransform(col, 0.0) == _CC.CIInttransform(cp, col.fftPlan, a, 0.0)
    end

    @testset "solver basis matrices agree with dct_matrix's coefficient convention" begin
        for N in (6, 13)
            L = 3.0
            D0 = _CC.dct_matrix(N); D1 = _CC.dct_1st_derivative(N, L); D2 = _CC.dct_2nd_derivative(N, L)
            cp = _CC.ChebyshevParameters(zmin = 0.0, zmax = L, zDim = N, bDim = N,
                                         BCB = _CC.R0, BCT = _CC.R0)
            col = _CC.Chebyshev1D(cp)
            a = [cos(1.1k) + 0.3 for k in 1:N]
            col.a .= a
            z = col.mishPoints
            @test _cc_rel(D0 * a, [_cc_exact(cp, a, zi, 0) for zi in z]) < 1e-13
            @test _cc_rel(D1 * a, [_cc_exact(cp, a, zi, 1) for zi in z]) < 1e-12
            @test _cc_rel(D2 * a, [_cc_exact(cp, a, zi, 2) for zi in z]) < 1e-11
            @test _cc_rel(D1 * a, _CC.CIxtransform(col)) < 1e-12
            @test _cc_rel(D2 * a, _CC.CIxxtransform(col)) < 1e-11
        end
    end

    @testset "off-mish evaluators at and near the endpoints" begin
        cp = _CC.ChebyshevParameters(zmin = 0.0, zmax = 2.0, zDim = 16, bDim = 16,
                                     BCB = _CC.R0, BCT = _CC.R0)
        col = _CC.Chebyshev1D(cp)
        a = [sin(0.8k) / sqrt(k) for k in 1:16]
        col.a .= a
        pts = [0.0, 1e-7, 0.3, 1.0, 1.7, 2.0 - 1e-7, 2.0]
        for order in 0:2
            ex = [_cc_exact(cp, a, zi, order) for zi in pts]
            @test _cc_rel(_CC.CItransform_matrix(col, pts, order) * a, ex) < 1e-10
            out = zeros(length(pts))
            fn! = order == 0 ? Springsteel._cheb_eval_pts! : order == 1 ? Springsteel._cheb_dz_pts! :
                  Springsteel._cheb_dzz_pts!
            fn!(col, pts, out)
            @test _cc_rel(out, ex) < 1e-10
        end
    end

    @testset "Z grid: regularGridTransform at the mish == gridTransform ($(_cc_name(b))/$(_cc_name(t)))" for
            (b, t) in _CC_BCS
        gp = SpringsteelGridParameters(geometry = "Z", iMin = 0.0, iMax = 2.0, iDim = 16, b_iDim = 16,
                                       BCL = Dict("u" => b), BCR = Dict("u" => t), vars = Dict("u" => 1))
        g = createGrid(gp)
        zs = vec(getGridpoints(g))
        g.physical[:, 1, 1] .= exp.(-0.5 .* zs) .+ 0.3 .* sin.(2.0 .* zs)
        spectralTransform!(g); gridTransform!(g)
        reg = regularGridTransform(g, zs)
        for s in 1:3
            @test _cc_rel(reg[:, 1, s], g.physical[:, 1, s]) < 1e-11
        end
    end

    # Boundary conditions. `CAtransform` maps B- to A-coefficients by a = b + gammaBC' b. For
    # every BC combination the result must satisfy each wall's condition EXACTLY for any
    # input (the true value / slope of the represented polynomial), both walls at once for the
    # two-sided combinations. The correction a - b lies in the span of one fixed direction per
    # constrained wall (the directions that define the projection):
    #   Dirichlet (R1T0), bottom / top:  d = 1 / (-1)^n               (as since v1.0)
    #   Neumann   (R1T1), bottom / top:  d = 1/c / (-1)^n / c,  c = (2, 1, ..., 1, 2)
    # i.e. the correction directions of Wang et al. (1993)'s global-coefficient method, now
    # applied against the TRUE slope Σ_k w_k a_k (±1)^(n+1) n² (w = (1, 2, ..., 2, 1)).
    @testset "BC projection: walls enforced, Wang directions ($(_cc_name(b))/$(_cc_name(t)), N = $N)" for
            (b, t) in _CC_BCS, N in (6, 9, 17, 64)
        cp = _CC.ChebyshevParameters(zmin = 0.0, zmax = 3.0, zDim = N, bDim = N, BCB = b, BCT = t)
        col = _CC.Chebyshev1D(cp)
        n = collect(0:N-1); w = [_cc_w(k, N) for k in 1:N]
        c = [k == 1 || k == N ? 2.0 : 1.0 for k in 1:N]
        funcs = Vector{Vector{Float64}}(); dirs = Vector{Vector{Float64}}()
        b == _CC.R1T0 && (push!(funcs, w); push!(dirs, ones(N)))                          # u(zmin)
        b == _CC.R1T1 && (push!(funcs, w .* n .^ 2); push!(dirs, 1.0 ./ c))                # u'(ξ = +1)
        t == _CC.R1T0 && (push!(funcs, w .* (-1.0) .^ n); push!(dirs, (-1.0) .^ n))       # u(zmax)
        t == _CC.R1T1 && (push!(funcs, w .* (-1.0) .^ (n .+ 1) .* n .^ 2);
                          push!(dirs, (-1.0) .^ n ./ c))                                  # u'(ξ = -1)
        for trial in 1:3
            bb = [sin(1.3k * trial) + 0.2cos(0.7k^2) for k in 1:N]
            a = _CC.CAtransform(col, bb)
            scale = maximum(abs, bb) * N^2
            for g in funcs
                @test abs(sum(g .* a)) < 1e-12 * scale
            end
            if isempty(funcs)
                @test a == bb
            else
                # the correction is a combination of the walls' directions: a - b = D λ
                D = hcat(dirs...)
                r = a .- bb
                λ = D \ r
                @test maximum(abs.(D * λ .- r)) < 1e-12 * max(maximum(abs, r), 1e-300)
            end
            # idempotent: an admissible input is left unchanged
            @test maximum(abs.(_CC.CAtransform(col, a) .- a)) < 1e-12 * maximum(abs, a)
        end
        # and through the transform: the derivative / value the column REPORTS at each wall
        col.uMish .= cos.(0.9 .* col.mishPoints) .+ 0.3 .* col.mishPoints
        _CC.CBtransform!(col); _CC.CAtransform!(col)
        u = copy(_CC.CItransform!(col)); ux = _CC.CIxtransform(col)
        b == _CC.R1T0 && @test abs(u[1])     < 1e-12
        b == _CC.R1T1 && @test abs(ux[1])    < 1e-11
        t == _CC.R1T0 && @test abs(u[end])   < 1e-12
        t == _CC.R1T1 && @test abs(ux[end])  < 1e-11
    end

    @testset "every BC combination enforces both walls for every size (zDim 3 to 64)" begin
        for (b, t) in _CC_BCS, N in 3:64
            cp = _CC.ChebyshevParameters(zmin = 0.0, zmax = 1.0, zDim = N, bDim = N, BCB = b, BCT = t)
            col = _CC.Chebyshev1D(cp)
            n = collect(0:N-1); w = [_cc_w(k, N) for k in 1:N]
            bb = [cos(0.37k^2) for k in 1:N]
            a = _CC.CAtransform(col, bb)
            s = maximum(abs, bb) * N^2
            ok = true
            b == _CC.R1T0 && (ok &= abs(sum(w .* a)) < 1e-11 * s)
            b == _CC.R1T1 && (ok &= abs(sum(w .* a .* n .^ 2)) < 1e-11 * s)
            t == _CC.R1T0 && (ok &= abs(sum(w .* a .* (-1.0) .^ n)) < 1e-11 * s)
            t == _CC.R1T1 && (ok &= abs(sum(w .* a .* (-1.0) .^ (n .+ 1) .* n .^ 2)) < 1e-11 * s)
            @test ok
        end
    end

    @testset "the Dirichlet-only projections are unchanged" begin
        # R1T0 alone and R1T0/R1T0 already enforced their walls exactly; their gammaBC must be
        # what it was (the explicit construction of v1.5.0, written out here)
        for N in (6, 17)
            g1 = ones(N); g1[2:N-1] .*= 2.0; g1 .*= (-0.5 / (N - 1))
            cp = _CC.ChebyshevParameters(zmin = 0.0, zmax = 1.0, zDim = N, bDim = N,
                                         BCB = _CC.R1T0, BCT = _CC.R0)
            @test _CC.calcGammaBC(cp) == g1
            gT = [-1.0 * (-1.0)^(i - 1) * (-1.0)^(j - 1) / (N - 1) for i in 1:N, j in 1:N]
            gT[1, :] .*= 0.5; gT[N, :] .*= 0.5
            cp = _CC.ChebyshevParameters(zmin = 0.0, zmax = 1.0, zDim = N, bDim = N,
                                         BCB = _CC.R0, BCT = _CC.R1T0)
            @test _CC.calcGammaBC(cp) == gT
            cp = _CC.ChebyshevParameters(zmin = 0.0, zmax = 1.0, zDim = N, bDim = N,
                                         BCB = _CC.R1T0, BCT = _CC.R1T0)
            gBT = copy(gT); for j in 1:N; gBT[:, j] .+= g1; end
            @test _CC.calcGammaBC(cp) == gBT
        end
    end

    @testset "spectral convergence for a non-polynomial function ($(_cc_name(b))/$(_cc_name(t)))" for
            (b, t) in _CC_BCS
        # f satisfies every wall condition used here: f(0) = f(L) = 0 needs the Dirichlet
        # walls, f'(0) = f'(L) = 0 the Neumann ones; build f per combination.
        L = 2.0
        f, fz, fzz = if (b, t) == (_CC.R0, _CC.R0)
            (z -> exp(0.6z) * cos(1.7z), z -> exp(0.6z) * (0.6cos(1.7z) - 1.7sin(1.7z)),
             z -> exp(0.6z) * ((0.36 - 2.89) * cos(1.7z) - 2 * 0.6 * 1.7 * sin(1.7z)))
        else
            # p(z) = s(z) * q(z), q a Gaussian bump; s handles the walls
            sB = b == _CC.R1T0 ? (z -> z) : b == _CC.R1T1 ? (z -> 1 + z^2) : (z -> 1.0)
            sT = t == _CC.R1T0 ? (z -> L - z) : t == _CC.R1T1 ? (z -> 1 + (L - z)^2) : (z -> 1.0)
            q(z) = exp(-(z - 0.8)^2)
            F(z) = sB(z) * sT(z) * q(z)
            h = 1e-4
            # derivatives by complex-free Richardson on an analytic function (accurate to ~1e-12)
            D1(z) = (8 * (F(z + h) - F(z - h)) - (F(z + 2h) - F(z - 2h))) / (12h)
            D2(z) = (-F(z + 2h) + 16F(z + h) - 30F(z) + 16F(z - h) - F(z - 2h)) / (12h^2)
            # Neumann walls need f'(wall) = 0 exactly: subtract a cubic correction
            gB = b == _CC.R1T1 ? D1(0.0) : 0.0
            gT = t == _CC.R1T1 ? D1(L) : 0.0
            # c(z) with c(0) = c(L) = 0 (keeps Dirichlet walls), c'(0) = gB, c'(L) = gT
            c(z) = _cfix(z, L, gB, gT)
            (z -> F(z) - c(z), z -> D1(z) - _cfixz(z, L, gB, gT), z -> D2(z) - _cfixzz(z, L, gB, gT))
        end
        errs = Float64[]; errs2 = Float64[]
        for N in (9, 17, 33)
            cp = _CC.ChebyshevParameters(zmin = 0.0, zmax = L, zDim = N, bDim = N, BCB = b, BCT = t)
            col = _CC.Chebyshev1D(cp)
            col.uMish .= f.(col.mishPoints)
            _CC.CBtransform!(col); _CC.CAtransform!(col)
            push!(errs,  maximum(abs.(_CC.CIxtransform(col)  .- fz.(col.mishPoints))))
            push!(errs2, maximum(abs.(_CC.CIxxtransform(col) .- fzz.(col.mishPoints))))
        end
        # spectral: N = 33 at the 5-point finite-difference reference's accuracy
        # (N = 33 is limited by the finite-difference reference, ~1e-12 / ~1e-8)
        @test errs[2] < 1e-3 * errs[1] && errs[3] < 1e-9
        @test errs2[2] < 1e-2 * errs2[1] && errs2[3] < 1e-6
    end
end
