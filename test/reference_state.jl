@testset "Reference state" begin

    using Springsteel.Thermodynamics
    import Springsteel: ref_entropy, ref_rho_d, ref_rho_v, ref_rho_c, ref_sat,
        sound_speed_sq, reference_temperature, reference_column

    # A vertical Chebyshev column with natural (R0) boundaries, 0–10 km
    cp = Chebyshev.ChebyshevParameters(zmin=0.0, zmax=10000.0, zDim=64, bDim=64,
        BCB=Chebyshev.R0, BCT=Chebyshev.R0)
    column = Chebyshev.Chebyshev1D(cp)
    z = column.mishPoints

    # Write a sounding file (surface line `p theta q_v`, then `z theta q_v`; q_v g/kg)
    function write_sounding(path, thetafun, qvfun)
        open(path, "w") do io
            println(io, "1000.0 $(thetafun(0.0)) $(qvfun(0.0))")
            for zi in 500.0:500.0:10000.0
                println(io, "$(zi) $(thetafun(zi)) $(qvfun(zi))")
            end
        end
    end

    dry_file = tempname()
    write_sounding(dry_file, z -> 300.0, z -> 0.0)               # dry neutral
    moist_file = tempname()
    write_sounding(moist_file, z -> 300.0, z -> 10.0)            # 10 g/kg uniform vapor

    # Hydrostatic residual felt by the dynamics, from stored physical profiles:
    #   res = P_s*s_z + P_xi*xi_z + P_qv*q_v_z + g*rho_d*(1+q_v+q_l)
    # with xi_z = rho_d_z/rho_d. Normalised by g*rho_t.
    function max_rel_residual(rs)
        s  = ref_entropy(rs)[:, 1];  s_z = ref_entropy(rs)[:, 2]
        rd = ref_rho_d(rs)[:, 1];   rd_z = ref_rho_d(rs)[:, 2]
        rv = ref_rho_v(rs)
        if rv === 0.0
            q_v = zero(rd); q_v_z = zero(rd)
        else
            q_v = rv[:, 1] ./ rd
            q_v_z = (rv[:, 2] .- q_v .* rd_z) ./ rd     # (rho_v_z - q_v*rho_d_z)/rho_d
        end
        rc = ref_rho_c(rs)
        q_l = rc === 0.0 ? zero(rd) : rc[:, 1] ./ rd
        Tk = temperature.(s, rd, q_v)
        xi_z = rd_z ./ rd
        res = P_s.(Tk, rd, q_v) .* s_z .+ P_xi.(Tk, rd, q_v) .* xi_z .+
              P_qv.(Tk, rd, q_v) .* q_v_z .+ gravity .* rd .* (1.0 .+ q_v .+ q_l)
        rho_t = rd .* (1.0 .+ q_v .+ q_l)
        # Interior points only (spectral derivatives are least accurate at the walls)
        n = length(rd); interior = 4:(n-3)
        return maximum(abs.(res[interior])) / maximum(gravity .* rho_t)
    end

    @testset "Dry reference (moisture=false)" begin
        rs = Springsteel.calculate_reference_state(dry_file, z, column; moisture=false)
        @test rs isa DryReferenceState
        @test all(ref_rho_d(rs)[:, 1] .> 0.0)
        @test ref_rho_v(rs) === 0.0
        @test ref_rho_c(rs) === 0.0
        @test sound_speed_sq(rs) > 0.0
        @test sqrt(sound_speed_sq(rs)) > 250.0 && sqrt(sound_speed_sq(rs)) < 400.0
        # Surface dry-air density ~ p/(Rd T): 1000 hPa, theta=300 => T0=300
        @test ref_rho_d(rs)[1, 1] ≈ 100_000.0 / (Rd * 300.0) rtol = 1e-3
        @test max_rel_residual(rs) < 1e-3
        # Temperature decreases with height for a neutral (constant-theta) atmosphere
        T = reference_temperature(rs)
        @test T[1] > T[end]
    end

    @testset "Moist reference (moisture=true)" begin
        rs = Springsteel.calculate_reference_state(moist_file, z, column; moisture=true)
        @test rs isa MoistReferenceState
        @test ref_rho_v(rs) isa Matrix{Float64}
        @test ref_rho_c(rs) === 0.0
        @test all(ref_rho_v(rs)[:, 1] .> 0.0)
        # rho_v = rho_d * q_v with q_v ~ 0.01
        q_v = ref_rho_v(rs)[:, 1] ./ ref_rho_d(rs)[:, 1]
        @test all(q_v .> 0.0)
        @test q_v[1] ≈ 0.010 rtol = 0.05
        @test all(ref_sat(rs)[:, 1] .> 0.0)        # subsaturated => 0 < q_v/q_sat < 1
        @test max_rel_residual(rs) < 1e-3
    end

    @testset "interpolate_reference_state" begin
        rs = Springsteel.interpolate_reference_state(moist_file, z, column; moisture=true)
        @test rs isa MoistReferenceState
        @test all(ref_rho_d(rs)[:, 1] .> 0.0)
        @test sound_speed_sq(rs) > 0.0
    end

    @testset "exact_reference_state (physical format)" begin
        # Write a pre-balanced physical file (z s rho_d rho_v rho_c) with nonzero
        # condensate, read it back, and confirm the profiles and condensate carry through.
        exact_file = tempname()
        s_in = [entropy(300.0 - 5e-3 * zi, 1.1, 0.01) for zi in z]
        rho_d_in = [1.15 - 5e-5 * zi for zi in z]
        rho_v_in = 0.01 .* rho_d_in
        rho_c_in = 0.001 .* rho_d_in        # uniform saturated cloud loading
        open(exact_file, "w") do io
            for i in eachindex(z)
                println(io, "$(z[i]) $(s_in[i]) $(rho_d_in[i]) $(rho_v_in[i]) $(rho_c_in[i])")
            end
        end
        rs = Springsteel.exact_reference_state(exact_file, z, column)
        @test rs isa CondensateReferenceState
        @test ref_rho_c(rs) isa Matrix{Float64}
        @test isapprox(ref_rho_d(rs)[:, 1], rho_d_in; rtol=1e-10)
        @test isapprox(ref_rho_v(rs)[:, 1], rho_v_in; rtol=1e-10)
        @test isapprox(ref_rho_c(rs)[:, 1], rho_c_in; rtol=1e-10)
        @test all(ref_rho_c(rs)[:, 1] .> 0.0)
        rm(exact_file; force=true)
    end

    @testset "reference_column dispatch" begin
        # natural_column on a Chebyshev column returns an R0 Chebyshev1D
        nc = Springsteel.natural_column(column, (kMin=0.0, kMax=10000.0, kDim=64, b_kDim=64))
        @test nc isa Chebyshev.Chebyshev1D
    end

    @testset "PressureReferenceState" begin
        import Springsteel: ref_pressure, ref_rho_t, ref_total_energy, ref_qss

        # -- exact builder: dry neutral column (analytic Exner hydrostatic) --
        theta0 = 300.0
        exner = @. 1.0 - gravity * z / (Cpd * theta0)
        Tk_dry = theta0 .* exner
        p_dry = @. 100000.0 * exner^(Cpd / Rd)          # Pa
        rho_d_dry = p_dry ./ (Rd .* Tk_dry)
        pfile = tempname()
        open(pfile, "w") do io
            for i in eachindex(z)
                println(io, "$(z[i]) $(p_dry[i]) $(rho_d_dry[i]) 0.0 0.0")
            end
        end
        rs = Springsteel.exact_pressure_reference_state(pfile, z, column)
        @test rs isa PressureReferenceState
        @test ref_pressure(rs) isa Matrix{Float64}
        @test isapprox(ref_pressure(rs)[:, 1], p_dry; rtol=1e-8)
        @test isapprox(ref_rho_t(rs)[:, 1], rho_d_dry; rtol=1e-8)
        @test isapprox(reference_temperature(rs), Tk_dry; rtol=1e-8)   # EOS temperature
        # Hydrostatic: dp/dz = -g*rho_t (interior; construction is analytic)
        n = length(z); interior = 4:(n - 3)
        res = ref_pressure(rs)[:, 2] .+ gravity .* ref_rho_t(rs)[:, 1]
        @test maximum(abs.(res[interior])) / (gravity * maximum(rho_d_dry)) < 1e-6
        # Dry air: Q_ssbar = -rho_v_sat < 0; E_t = rho_d*Cvd*T + rho_t*g*z
        @test all(ref_qss(rs)[:, 1] .< 0.0)
        E_expected = rho_d_dry .* (Cvd .* Tk_dry .+ gravity .* z)
        @test isapprox(ref_total_energy(rs)[:, 1], E_expected; rtol=1e-8)
        @test 250.0 < sqrt(sound_speed_sq(rs)) < 400.0
        rm(pfile; force=true)

        # -- exact builder: saturated cloudy column (Q_ssbar = 0 identically) --
        Tk_m = @. 290.0 - 0.005 * z
        p_m = @. 90000.0 * exp(-z / 8000.0)             # Pa (need not be hydrostatic here)
        rho_v_m = rho_v_sat.(Tk_m, p_m ./ 100.0)
        rho_d_m = (p_m .- (Rv .* Tk_m .* rho_v_m)) ./ (Rd .* Tk_m)
        rho_c_m = 1.0e-3 .* rho_d_m
        pfile2 = tempname()
        open(pfile2, "w") do io
            for i in eachindex(z)
                println(io, "$(z[i]) $(p_m[i]) $(rho_d_m[i]) $(rho_v_m[i]) $(rho_c_m[i])")
            end
        end
        rs2 = Springsteel.exact_pressure_reference_state(pfile2, z, column)
        @test isapprox(reference_temperature(rs2), Tk_m; rtol=1e-8)
        @test maximum(abs.(ref_qss(rs2)[:, 1])) < 1e-10    # saturated: Q_ss = 0 pointwise
        @test isapprox(ref_rho_c(rs2)[:, 1], rho_c_m; rtol=1e-6)
        q_v_m = rho_v_m ./ rho_d_m; q_l_m = rho_c_m ./ rho_d_m
        E2 = rho_d_m .* internal_energy_bf02.(Tk_m, q_v_m, q_l_m) .+
             (rho_d_m .+ rho_v_m .+ rho_c_m) .* gravity .* z
        @test isapprox(ref_total_energy(rs2)[:, 1], E2; rtol=1e-8)
        rm(pfile2; force=true)

        # -- sounding builder: hydrostatic + monotone p --
        rs3 = Springsteel.calculate_pressure_reference_state(moist_file, z, column)
        @test rs3 isa PressureReferenceState
        p3 = ref_pressure(rs3)[:, 1]
        @test all(diff(p3) .< 0.0)                       # monotone decreasing
        res3 = ref_pressure(rs3)[:, 2] .+ gravity .* ref_rho_t(rs3)[:, 1]
        @test maximum(abs.(res3[interior])) / (gravity * maximum(ref_rho_t(rs3)[:, 1])) < 1e-3
        # 10 g/kg is subsaturated at low levels but supersaturated in the cold upper
        # column (constant-q_v fixture sounding), so only check the lowest levels
        @test all(ref_qss(rs3)[1:8, 1] .< 0.0)
        T3 = reference_temperature(rs3)
        @test T3[1] > T3[end]
    end

    # `hydrostatic = true` stores the pressure values (an antiderivative of -g*rho_tbar) and its
    # slope (-g*rho_tbar itself) separately. A flux-form equation differentiates the values,
    # an advective one reads the slope, so the two must be the same function.
    @testset "Hydrostatic pressure: values and slope agree" begin
        import Springsteel: ref_pressure, ref_rho_t
        H = 25.0e3
        spline_column(n; mubar = 3, l_q = 2.0, quadrature = :gauss) = Spline1D(SplineParameters(
            xmin = 0.0, xmax = H, num_cells = n, mubar = mubar, l_q = l_q,
            quadrature = quadrature, BCL = CubicBSpline.R0, BCR = CubicBSpline.R0))

        # Dry isothermal layer: p is analytic. Levels every 10 m, so that the linear
        # interpolation of the sounding adds nothing at the accuracy tested here.
        T0 = 280.0
        p_isothermal(z) = 1.0e5 * exp(-gravity * z / (Rd * T0))
        isothermal = tempname()
        open(isothermal, "w") do io
            println(io, "1000.0 $T0 0.0")
            foreach(zi -> println(io, "$zi $(T0 * (1.0e5 / p_isothermal(zi))^(Rd / Cpd)) 0.0"),
                    10.0:10.0:H)
        end
        # A moist tropical sounding with the slope breaks of a real one (z, theta, q_v)
        tropical = tempname()
        open(tropical, "w") do io
            println(io, "1014.8 298.8 18.65")
            for (zi, th, qv) in ((124.0, 299.6, 18.5), (810.0, 301.7, 15.3), (1541.0, 304.6, 12.0),
                                 (3178.0, 312.3, 6.9), (5887.0, 324.9, 2.5), (7596.0, 332.5, 1.1),
                                 (9690.0, 338.9, 0.3), (10949.0, 342.2, 0.1), (12418.0, 345.9, 0.03),
                                 (14203.0, 352.0, 0.01), (16590.0, 381.0, 0.0), (18550.0, 433.0, 0.0),
                                 (20700.0, 502.0, 0.0), (23900.0, 615.0, 0.0), (26500.0, 720.0, 0.0))
                println(io, "$zi $th $qv")
            end
        end

        # d/dz of the stored values, on a column of the same mish without a filter of its own,
        # against the stored slope: largest difference relative to the local slope, lid included
        function slope_mismatch(rs, column)
            sp = column.params
            bare = Spline1D(SplineParameters(xmin = sp.xmin, xmax = sp.xmax,
                num_cells = sp.num_cells, mubar = sp.mubar, quadrature = sp.quadrature,
                l_q = 0.0, BCL = CubicBSpline.R0, BCR = CubicBSpline.R0))
            p = ref_pressure(rs)
            bare.uMish .= p[:, 1]
            Btransform!(bare); Atransform!(bare)
            return maximum(abs.(Ixtransform(bare) ./ p[:, 2] .- 1.0))
        end
        # the exact builder reads back a file of the same column
        function through_file(z, column)
            p = p_isothermal.(z)
            path = tempname()
            open(path, "w") do io
                foreach(i -> println(io, "$(z[i]) $(p[i]) $(p[i] / (Rd * T0)) 0.0 0.0"), eachindex(z))
            end
            rs = Springsteel.exact_pressure_reference_state(path, z, column; hydrostatic = true)
            rm(path; force = true)
            return rs
        end

        smooth_error = Float64[]
        @testset "num_cells = $n" for (n, tol_smooth, tol_breaks, tol_file) in
                ((25, 3e-4, 2e-3, 5e-5), (50, 1e-4, 1e-3, 1e-5),
                 (100, 5e-5, 5e-4, 2e-6), (200, 2e-5, 2.5e-4, 2e-6))
            column = spline_column(n)
            z = collect(column.mishPoints)
            smooth = Springsteel.calculate_pressure_reference_state(isothermal, z, column;
                                                                    hydrostatic = true)
            breaks = Springsteel.calculate_pressure_reference_state(tropical, z, column;
                                                                    hydrostatic = true)
            file = through_file(z, column)
            @test slope_mismatch(smooth, column) < tol_smooth
            @test slope_mismatch(file, column) < tol_file
            @test slope_mismatch(breaks, column) < tol_breaks
            for rs in (smooth, breaks, file)            # the slope stays the exact balance
                @test ref_pressure(rs)[:, 2] == -gravity .* ref_rho_t(rs)[:, 1]
                @test ref_pressure(rs)[:, 3] == -gravity .* ref_rho_t(rs)[:, 2]
            end
            @test maximum(abs.(ref_pressure(file)[:, 1] .- p_isothermal.(z))) < 0.2      # [Pa]
            push!(smooth_error, maximum(abs.(ref_pressure(smooth)[:, 1] .- p_isothermal.(z))))
        end
        # The values converge to the analytic pressure, at second order: the sounding reader
        # gives the first level, which lies above the ground, the surface values.
        @test all(smooth_error[1:end-1] ./ smooth_error[2:end] .> 3.5)
        @test smooth_error[2] < 5.0          # 50 cells [Pa]
        @test smooth_error[end] < 0.3        # 200 cells [Pa]

        # The fixed point of the builder amplifies the error of its start by the depth of the
        # column in scale heights. Coarse columns used to overshoot to a negative pressure.
        @testset "coarse column, $n cells, mubar = $mubar" for (n, mubar, tol_slope) in
                ((6, 3, 1e-2), (8, 3, 1e-2), (10, 3, 5e-3), (14, 3, 5e-3), (18, 3, 2e-3),
                 (20, 3, 2e-3), (22, 3, 2e-3), (24, 3, 2e-3), (26, 3, 2e-3),
                 (10, 2, 5e-3), (20, 2, 2e-3), (30, 2, 2e-3), (10, 1, Inf), (50, 1, Inf))
            column = spline_column(n; mubar = mubar)
            z = collect(column.mishPoints)
            smooth = Springsteel.calculate_pressure_reference_state(isothermal, z, column;
                                                                    hydrostatic = true)
            breaks = Springsteel.calculate_pressure_reference_state(tropical, z, column;
                                                                    hydrostatic = true)
            for rs in (smooth, breaks)
                p = ref_pressure(rs)
                @test all(p[:, 1] .> 0.0)
                @test all(diff(p[:, 1]) .< 0.0)
                @test p[:, 2] == -gravity .* ref_rho_t(rs)[:, 1]
                # (one point per cell: the unfiltered fit of slope_mismatch is singular)
                mubar > 1 && @test slope_mismatch(rs, column) < tol_slope
            end
            # what is left is the error of the first level (the reader gives it the surface
            # values), first order in its height
            @test maximum(abs.(ref_pressure(smooth)[:, 1] ./ p_isothermal.(z) .- 1.0)) <
                  4.0 * gravity * z[1] / (Rd * T0)
        end

        # Same fixed point as v1.5.1's start gave with the integral of 1.5.2, where that
        # converged (values of the sweep from the log-pressure march) [Pa]
        @testset "the start does not change the solution" begin
            column = spline_column(50)
            rs = Springsteel.calculate_pressure_reference_state(tropical,
                     collect(column.mishPoints), column; hydrostatic = true)
            @test ref_pressure(rs)[[1, 75, 150], 1] ≈ [100837.00859352376, 19878.456610296387, 2614.7329604981933] rtol = 1e-10
        end

        # The start is the solution itself where theta_rho is uniform
        @testset "start from the Exner function" begin
            column = spline_column(10)
            z = collect(column.mishPoints)
            for q in (0.0, 0.01)
                theta_rho = 300.0 * (1.0 + q / Springsteel.Thermodynamics.Eps) / (1.0 + q)
                exact = @. 1.0e5 * (1.0 - gravity * z / (Cpd * theta_rho))^(Cpd / Rd)
                start = Springsteel._exner_hydrostatic_pressure(column,
                    Springsteel._hydrostatic_column(column), fill(300.0, 30), fill(q, 30),
                    1.0e5, "10 cells")
                @test start ≈ exact rtol = 1e-8
            end
        end

        # Where there is no solution the error names the column and the remedy
        @testset "errors of the hydrostatic fixed point" begin
            neutral = tempname()                # theta = 300 K: p = 0 at 30.7 km
            write(neutral, "1000.0 300.0 0.0\n100000.0 300.0 0.0\n")
            cold = tempname()                   # isothermal, 250 K: 11 scale heights to 80 km
            open(cold, "w") do io
                println(io, "1000.0 250.0 0.0")
                foreach(zi -> println(io, "$zi $(250.0 * exp(gravity * zi / (Cpd * 250.0))) 0.0"),
                        100.0:100.0:80.0e3)
            end
            function message(file, top, n; hydrostatic = true)
                column = Spline1D(SplineParameters(xmin = 0.0, xmax = top, num_cells = n,
                    mubar = 3, l_q = 2.0, BCL = CubicBSpline.R0, BCR = CubicBSpline.R0))
                try
                    Springsteel.calculate_pressure_reference_state(file,
                        collect(column.mishPoints), column; hydrostatic)
                    return ""
                catch err
                    err isa DomainError || rethrow()
                    return sprint(showerror, err)
                end
            end
            no_solution = message(neutral, 35.0e3, 20)
            @test occursin("reaches zero below the top of the column", no_solution)
            @test occursin("20 cells of 1750.0 m, 60 levels", no_solution)
            @test occursin("Lower the top", no_solution)

            too_deep = message(cold, 80.0e3, 10)
            @test occursin("gives a pressure of -", too_deep)
            @test occursin("10 cells of 8000.0 m, 30 levels", too_deep)
            @test occursin("Use more cells or levels, or lower the top", too_deep)

            unconverged = message(neutral, 30.0e3, 10)
            @test occursin("did not converge in 200 sweeps", unconverged)
            @test occursin("10 cells of 3000.0 m", unconverged)

            inaccurate = message(tropical, H, 3)
            @test occursin("does not support a discrete hydrostatic state", inaccurate)
            @test occursin("3 cells of", inaccurate)

            # the five sweeps of the default start from the march, as before
            default = message(tropical, H, 10; hydrostatic = false)
            @test occursin("gives a pressure of -", default)
            @test occursin("`hydrostatic = true`", default)
            rm(neutral; force = true)
            rm(cold; force = true)
        end

        # The antiderivative is that of the column's mish, whatever the points per cell or
        # the quadrature
        @testset "mubar = $mubar, $quadrature" for mubar in 1:4, quadrature in (:gauss, :regular)
            column = spline_column(50; mubar = mubar, quadrature = quadrature)
            z = collect(column.mishPoints)
            rho_tbar = zeros(length(z), 3)
            p = p_isothermal.(z)
            rho_tbar[:, 1] .= p ./ (Rd * T0)
            prof = Springsteel._hydrostatic_pressure_profile(column, rho_tbar, p)
            @test maximum(abs.(prof[:, 1] .- p)) < (mubar == 1 ? 1.0 : 0.01)   # [Pa]
        end

        # The column of the integral: the same mish in units of the cell, free ends, no filter
        # except with one point per cell, where the fit needs it
        for mubar in 1:4, quadrature in (:gauss, :regular)
            kcolumn = spline_column(20; mubar = mubar, l_q = 1.5, quadrature = quadrature)
            icolumn = Springsteel._hydrostatic_column(kcolumn)
            @test icolumn.params.DX == 1.0
            @test icolumn.mishPoints .* kcolumn.params.DX ≈ kcolumn.mishPoints
            @test icolumn.params.l_q == (mubar == 1 ? 1.5 : 0.0)
            @test icolumn.params.BCL == icolumn.params.BCR == CubicBSpline.R0
        end

        # Chebyshev columns have no filter: the slope was and is consistent
        cheb = Chebyshev.Chebyshev1D(Chebyshev.ChebyshevParameters(zmin = 0.0, zmax = 10000.0,
            zDim = 64, bDim = 64, BCB = Chebyshev.R0, BCT = Chebyshev.R0))
        @test Springsteel._hydrostatic_column(cheb) === cheb
        zc = collect(cheb.mishPoints)
        rs = Springsteel.calculate_pressure_reference_state(moist_file, zc, cheb; hydrostatic = true)
        cheb.uMish .= ref_pressure(rs)[:, 1]
        Btransform!(cheb); Atransform!(cheb)
        @test maximum(abs.(Ixtransform(cheb) ./ ref_pressure(rs)[:, 2] .- 1.0)) < 1e-6
        @test Springsteel._column_resolution(cheb, [0.0, 10.0]) == "2 levels up to z = 10.0 m"

        # The entropy-based references store the derivative of the fitted values themselves
        column = spline_column(50)
        rs = Springsteel.calculate_reference_state(tropical, collect(column.mishPoints), column)
        bare = spline_column(50; l_q = 0.0)
        for prof in (ref_entropy(rs), ref_rho_d(rs), ref_rho_v(rs), Springsteel.ref_sigma(rs))
            bare.uMish .= prof[:, 1]
            Btransform!(bare); Atransform!(bare)
            @test maximum(abs.(Ixtransform(bare) .- prof[:, 2])) < 1e-9 * maximum(abs.(prof[:, 2]))
        end
        rm(isothermal; force = true)
        rm(tropical; force = true)
    end

    rm(dry_file; force=true)
    rm(moist_file; force=true)
end
