# Whether a spline's BCs carry inhomogeneous data in `ahat` (R3X, R1T1X) is fixed when the
# spline is built: no API adds or removes a BC entry afterwards (set_ahat_r3x! /
# set_ahat_neumann! / wall data change `ahat` VALUES only), so it is recorded once instead of
# looked up in the BC Dicts on every SA call. This pins the SA results bitwise to the
# per-call-lookup form of v1.3.0, before and after `ahat` is changed.

# v1.3.0 SAtransform!, kept test-only; the branch reads the BC Dicts on every call.
function _ref_SAtransform_v130!(spline)
    CB = CubicBSpline
    mul! = CB.LinearAlgebra.mul!; ldiv! = CB.LinearAlgebra.ldiv!
    γ = spline.gammaBC
    if CB._has_ahat(spline.params)
        mul!(spline._scratch_btilde, spline.pq, spline.ahat)
        @. spline._scratch_btilde = spline.b - spline._scratch_btilde
        mul!(spline._scratch_Min, γ, spline._scratch_btilde)
        ldiv!(spline._scratch_Mout, spline.pqFactor, spline._scratch_Min)
        mul!(spline.a, γ', spline._scratch_Mout)
        @. spline.a += spline.ahat
    else
        mul!(spline._scratch_Min, γ, spline.b)
        ldiv!(spline._scratch_Mout, spline.pqFactor, spline._scratch_Min)
        mul!(spline.a, γ', spline._scratch_Mout)
    end
    return spline.a
end

@testset "SA: inhomogeneous-BC flag recorded at construction" begin
    CB = CubicBSpline
    bits(x) = reinterpret(UInt64, x)
    nmis(x, y) = count(i -> bits(x[i]) != bits(y[i]), eachindex(x, y))
    bcs = [CB.R0, CB.R1T0, CB.R1T1, CB.R1T2, CB.R2T10, CB.R2T20, CB.R3, CB.R3X, CB.R1T1X]
    pairs = vcat([(l, r) for l in bcs for r in bcs], [(CB.PERIODIC, CB.PERIODIC)])

    ncase = 0; nflag = 0; nbad = 0; nahat = 0
    for (BCL, BCR) in pairs, nc in (4, 9, 30)
        s = CB.Spline1D(CB.SplineParameters(xmin = -2.0, xmax = 7.5, num_cells = nc,
                                            BCL = BCL, BCR = BCR))
        nflag += CB._has_ahat(s) != CB._has_ahat(s.params)
        CB._has_ahat(s) && (nahat += 1)
        for trial in 1:3
            # change ahat through the API between solves (and b each time)
            if trial > 1
                haskey(BCL, "R3X") && CB.set_ahat_r3x!(s, 0.3trial, -0.1, 0.02trial, :left)
                haskey(BCR, "R3X") && CB.set_ahat_r3x!(s, -0.2, 0.05trial, 0.01, :right)
                haskey(BCL, "X1")  && CB.set_ahat_neumann!(s, 0.7trial, :left)
                haskey(BCR, "X1")  && CB.set_ahat_neumann!(s, -0.4trial, :right)
            end
            s.b .= [sin(0.9i + trial) * 10.0^(mod(i, 4) - 1) for i in 1:length(s.b)]
            b0 = copy(s.b)
            CB.SAtransform!(s); anew = copy(s.a)
            s.b .= b0
            aref = copy(_ref_SAtransform_v130!(s))
            nbad += nmis(anew, aref)
            # allocating form (used by splineTransform!)
            nbad += nmis(CB.SAtransform(s, b0), aref)
            ncase += 1
        end
    end
    @test ncase > 250
    @test nahat > 0
    @test nflag == 0
    @test nbad == 0

    # Bounded solve (R0 / R1T1 only): flag-driven paths unchanged.
    nbad = 0
    for (BCL, BCR) in ((CB.R0, CB.R0), (CB.R1T1, CB.R0), (CB.R1T1, CB.R1T1)), nc in (5, 12)
        sp = CB.SplineParameters(xmin = 0.0, xmax = 1.0, num_cells = nc, BCL = BCL, BCR = BCR)
        s = CB.Spline1D(sp; lower = zeros(sp.bDim))
        s.b .= [sin(2.1i) for i in 1:sp.bDim]
        b0 = copy(s.b)
        CB.SAtransform_bounded!(s); a1 = copy(s.a)
        a2 = CB.SAtransform_bounded(s, b0)
        nbad += nmis(a1, a2)
        nbad += any(<(-1e-14), a1)
    end
    @test nbad == 0

    s = CB.Spline1D(CB.SplineParameters(xmin = 0.0, xmax = 1.0, num_cells = 20,
                                        BCL = CB.R1T1X, BCR = CB.R3X))
    CB.SAtransform!(s)
    @test (@allocated CB.SAtransform!(s)) == 0
end
