# regularGridTransform on the Fourier-azimuth cylinders RL, RLZ, RLR: the sine (odd-in-λ) terms.
#
# The rings are FFTW half-complex: the "imaginary" slot of wavenumber k holds Im X_k with
# X_k = Σ_j x_j e^{-ikλ_j}, so the synthesis is f = a_0 + 2 Σ_k (a^c_k cos kλ − a^s_k sin kλ).
# `evaluate_unstructured` and the ring inverse (FItransform) use that sign; the analytic
# reconstruction in regularGridTransform used `+ a^s_k sin kλ`, mirroring every odd-in-λ
# component (f(λ) came out as f(−λ)). A test at λ = 0, or with a cosine-only field, cannot
# see it, so these fields are a pure sine and a cos/sin mixture, checked against the analytic
# field and every derivative slot, and against evaluate_unstructured.
@testset "regularGridTransform: sine terms on RL, RLZ, RLR (and SL, SLZ, SLR)" begin
    R = 24.0e3
    # f, ∂f/∂r, ∂²f/∂r², ∂f/∂λ, ∂²f/∂λ² of the two horizontal fields
    pure(r, l)  = ((r / R) * sin(l), sin(l) / R, 0.0, (r / R) * cos(l), -(r / R) * sin(l))
    function mixed(r, l)
        s = r / R
        f   = s * cos(l) + s^2 * sin(2l) - 0.5 * s^2 * cos(2l) + 0.3 * s^3 * sin(3l)
        fr  = (cos(l) + 2s * sin(2l) - s * cos(2l) + 0.9 * s^2 * sin(3l)) / R
        frr = (2 * sin(2l) - cos(2l) + 1.8 * s * sin(3l)) / R^2
        fl  = -s * sin(l) + 2 * s^2 * cos(2l) + s^2 * sin(2l) + 0.9 * s^3 * cos(3l)
        fll = -s * cos(l) - 4 * s^2 * sin(2l) + 2 * s^2 * cos(2l) - 2.7 * s^3 * sin(3l)
        return (f, fr, frr, fl, fll)
    end
    zprof(z) = 1.0 + 0.5 * z          # linear in z: exact in both vertical bases
    rr = [0.31, 0.47, 0.66, 0.83] .* R
    ll = [2π * (j - 1) / 16 for j in 1:16]
    zz = [0.25, 0.6]
    # Spline accuracy of these fields on 16 cells (measured after the fix, worst case over the
    # six cases): values 3.4e-7, ∂r 1.0e-5/R, ∂rr 5.9e-4/R², ∂λ 1.0e-6, ∂λλ 3.1e-6. The
    # mirrored sine was off by O(1) (2.1 in the values, 10 in ∂λλ).
    tol = (1e-4, 1e-3 / R, 2e-2 / R^2, 1e-4, 1e-3)

    for geo in ("RL", "RLZ", "RLR"), (fname, fld) in (("sin λ", pure), ("cos/sin mixture", mixed))
        @testset "$geo, $fname" begin
            kz = geo == "RL"  ? (;) :
                 geo == "RLZ" ? (; kMin = 0.0, kMax = 1.0, kDim = 8,
                                   BCB = Dict("default" => Chebyshev.R0),
                                   BCT = Dict("default" => Chebyshev.R0)) :
                                (; kMin = 0.0, kMax = 1.0, num_cells_k = 4,
                                   BCB = Dict("default" => CubicBSpline.R0),
                                   BCT = Dict("default" => CubicBSpline.R0))
            g = createGrid(SpringsteelGridParameters(; geometry = geo, iMin = 0.0, iMax = R,
                    num_cells = 16, BCL = Dict("default" => CubicBSpline.R0),
                    BCR = Dict("default" => CubicBSpline.R0), vars = Dict("a" => 1), kz...))
            pts = getGridpoints(g)
            for i in 1:size(pts, 1)
                z = geo == "RL" ? 0.0 : pts[i, 3]
                g.physical[i, 1, 1] = fld(pts[i, 1], pts[i, 2])[1] * zprof(z)
            end
            spectralTransform!(g)

            if geo == "RL"
                Q = regularGridTransform(g, rr, ll)
                q = [(r, l) for r in rr for l in ll]                  # λ fastest
                ex = [fld(r, l) for (r, l) in q]
                slots = (1, 2, 3, 4, 5)
                U = Springsteel.evaluate_unstructured(g, [first.(q) last.(q)])
            else
                Q = regularGridTransform(g, rr, ll, zz)
                q = [(r, l, z) for r in rr for l in ll for z in zz]    # z fastest
                ex = [fld(r, l) .* zprof(z) for (r, l, z) in q]
                slots = (1, 2, 3, 4, 5)
                U = Springsteel.evaluate_unstructured(g, [getindex.(q, 1) getindex.(q, 2) getindex.(q, 3)])
            end
            for (d, s) in enumerate(slots)
                err = maximum(abs.(Q[:, 1, s] .- getindex.(ex, d)))
                @test err < tol[d]
            end
            # the same spectral data read two ways must agree to rounding
            @test maximum(abs.(Q[:, 1, 1] .- U[:, 1])) < 1e-12
        end
    end

    # The spherical reduced grids SL, SLZ, SLR share the ring convention and carried the same
    # mirrored reconstruction (the regular output of sin θ sin λ was off by 2.0).
    for geo in ("SL", "SLZ", "SLR")
        @testset "$geo, cos/sin mixture" begin
            fs(t, l)  = sin(t) * sin(l) + 0.3 * sin(t)^2 * cos(2l) + 0.2 * sin(t)^3 * sin(3l)
            fsl(t, l) = sin(t) * cos(l) - 0.6 * sin(t)^2 * sin(2l) + 0.6 * sin(t)^3 * cos(3l)
            fsll(t, l) = -sin(t) * sin(l) - 1.2 * sin(t)^2 * cos(2l) - 1.8 * sin(t)^3 * sin(3l)
            kz = geo == "SL"  ? (;) :
                 geo == "SLZ" ? (; kMin = 0.0, kMax = 1.0, kDim = 8,
                                   BCB = Dict("default" => Chebyshev.R0),
                                   BCT = Dict("default" => Chebyshev.R0)) :
                                (; kMin = 0.0, kMax = 1.0, num_cells_k = 4,
                                   BCB = Dict("default" => CubicBSpline.R0),
                                   BCT = Dict("default" => CubicBSpline.R0))
            g = createGrid(SpringsteelGridParameters(; geometry = geo, iMin = 0.2, iMax = 2.9,
                    num_cells = 16, BCL = Dict("default" => CubicBSpline.R0),
                    BCR = Dict("default" => CubicBSpline.R0), vars = Dict("a" => 1), kz...))
            pts = getGridpoints(g)
            for i in 1:size(pts, 1)
                z = geo == "SL" ? 0.0 : pts[i, 3]
                g.physical[i, 1, 1] = fs(pts[i, 1], pts[i, 2]) * zprof(z)
            end
            spectralTransform!(g)
            tt = [0.8, 1.5, 2.2]
            if geo == "SL"
                Q = regularGridTransform(g, tt, ll)
                q = [(t, l, 0.0) for t in tt for l in ll]
                U = Springsteel.evaluate_unstructured(g, [getindex.(q, 1) getindex.(q, 2)])
            else
                Q = regularGridTransform(g, tt, ll, zz)
                q = [(t, l, z) for t in tt for l in ll for z in zz]
                U = Springsteel.evaluate_unstructured(g, [getindex.(q, 1) getindex.(q, 2) getindex.(q, 3)])
            end
            ex  = [fs(t, l) * zprof(z) for (t, l, z) in q]
            exl = [fsl(t, l) * zprof(z) for (t, l, z) in q]
            exll = [fsll(t, l) * zprof(z) for (t, l, z) in q]
            @test maximum(abs.(Q[:, 1, 1] .- ex)) < 1e-3
            @test maximum(abs.(Q[:, 1, 4] .- exl)) < 1e-2
            @test maximum(abs.(Q[:, 1, 5] .- exll)) < 5e-2
            @test maximum(abs.(Q[:, 1, 1] .- U[:, 1])) < 1e-12
        end
    end
end
