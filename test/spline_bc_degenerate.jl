# Degenerate cubic B-spline boundary-condition sets must be rejected at construction.
#
# The algebra (Γ of size Minterior × (num_cells + 3), Minterior = num_cells + 3 - rankL - rankR):
#   rank:  R0 0 | R1T0, R1T1, R1T2, R1T1X 1 | R2T10, R2T20 2 | R3, R3X 3 | PERIODIC 1 left, 2 right
#   Γ rows each side's slaved coefficients are expressed in (so they must exist):
#     α1 (R1T*): two rows (1, 2 / Minterior-1, Minterior)          -> Minterior ≥ 2
#     α2 (R2T*): one row  (1 / Minterior)                          -> Minterior ≥ 1
#     PERIODIC:  left one row (Minterior), right two rows (1, 2)   -> Minterior ≥ 1 / ≥ 2
#     R0, R3, R3X: none (pure selector; R3/R3X with Minterior = 0 is a spline fixed by ahat)
# A set is degenerate when Minterior is below what either side references. Before v1.3.1 such
# splines either failed with an unrelated error or constructed and then wrote out of bounds in
# the @inbounds Γ apply on the first SA/SIInt call.

@testset "Degenerate spline BC sets are rejected" begin
    CB = CubicBSpline
    names = ["R0", "R1T0", "R1T1", "R1T2", "R2T10", "R2T20", "R3", "R3X", "R1T1X"]
    bc(n) = getfield(CB, Symbol(n))
    rank(n, side) = n == "R0" ? 0 :
                    n in ("R1T0", "R1T1", "R1T2", "R1T1X") ? 1 :
                    n in ("R2T10", "R2T20") ? 2 :
                    n in ("R3", "R3X") ? 3 : (side == :L ? 1 : 2)          # PERIODIC
    rows(n, side) = n in ("R1T0", "R1T1", "R1T2", "R1T1X") ? 2 :
                    n in ("R2T10", "R2T20") ? 1 :
                    n == "PERIODIC" ? (side == :L ? 1 : 2) : 0
    combos = vcat([(l, r) for l in names for r in names], [("PERIODIC", "PERIODIC")])

    ndeg = 0; nval = 0; nbad = 0; bad = String[]
    for (l, r) in combos, nc in 1:9, (mb, q) in ((2, :gauss), (3, :gauss), (5, :gauss), (3, :regular))
        Min  = nc + 3 - rank(l, :L) - rank(r, :R)
        need = max(rows(l, :L), rows(r, :R))
        ncmin = max(1, need + rank(l, :L) + rank(r, :R) - 3)
        @assert (Min < need) == (nc < ncmin)
        sp = CB.SplineParameters(xmin = 0.0, xmax = 1.0, num_cells = nc, mubar = mb,
                                 quadrature = q, BCL = bc(l), BCR = bc(r))
        if Min < need
            ndeg += 1
            ok = try
                CB.Spline1D(sp); false
            catch e
                e isa ArgumentError && occursin("num_cells = $nc", e.msg) &&
                    occursin("at least $ncmin", e.msg)
            end
            ok || (nbad += 1; push!(bad, "$l/$r nc=$nc: not rejected as expected"))
        else
            nval += 1
            try
                s = CB.Spline1D(sp)
                s.uMish .= cos.(1:sp.mishDim)
                CB.SBtransform!(s); CB.SAtransform!(s); CB.SItransform!(s)
                CB.SIxtransform(s, zeros(sp.mishDim)); CB.SIxxtransform(s, zeros(sp.mishDim))
                CB.SIInttransform!(s, s.uMish, zeros(sp.mishDim))
                all(isfinite, s.a) || error("non-finite coefficients")
            catch e
                nbad += 1; push!(bad, "$l/$r nc=$nc mubar=$mb $q: $(typeof(e))")
            end
        end
    end
    isempty(bad) || foreach(println, bad[1:min(end, 20)])
    @test ndeg > 100
    @test nval > 2000
    @test nbad == 0

    # mubar = 1 at one cell is numerically singular for some valid sets (PosDefException from
    # the factorisation, unchanged); the new check must not turn any of those into its own
    # ArgumentError, and must still reject the degenerate ones.
    nbad1 = 0
    for (l, r) in combos, nc in 1:9
        Min = nc + 3 - rank(l, :L) - rank(r, :R)
        degen = Min < max(rows(l, :L), rows(r, :R))
        sp = CB.SplineParameters(xmin = 0.0, xmax = 1.0, num_cells = nc, mubar = 1,
                                 BCL = bc(l), BCR = bc(r))
        e = try CB.Spline1D(sp); nothing catch err; err end
        nbad1 += degen ? !(e isa ArgumentError) : (e isa ArgumentError)
    end
    @test nbad1 == 0

    # The boundary, spelled out.
    mk(l, r, nc) = CB.Spline1D(CB.SplineParameters(xmin = 0.0, xmax = 1.0, num_cells = nc,
                                                   BCL = bc(l), BCR = bc(r)))
    @test_throws ArgumentError mk("R3", "R1T0", 2)            # Minterior 1 < 2
    @test mk("R3", "R1T0", 3) isa CB.Spline1D                 # Minterior 2
    @test_throws ArgumentError mk("R2T10", "R2T20", 0 + 1)    # Minterior 0 < 1
    @test mk("R2T10", "R2T20", 2) isa CB.Spline1D             # Minterior 1
    @test mk("R3", "R3X", 3) isa CB.Spline1D                  # Minterior 0: fixed by ahat
    @test_throws ArgumentError mk("PERIODIC", "PERIODIC", 1)  # Minterior 1 < 2
    @test mk("PERIODIC", "PERIODIC", 2) isa CB.Spline1D
    @test mk("R0", "R0", 1) isa CB.Spline1D
end
