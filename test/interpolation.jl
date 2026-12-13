using Test
using Springsteel
using Springsteel.CubicBSpline
using Springsteel.Fourier
using Springsteel.Chebyshev
using Random

@testset "Interpolation" begin

    # ════════════════════════════════════════════════════════════════════════
    # Basis evaluation matrices at arbitrary points
    # ════════════════════════════════════════════════════════════════════════

    @testset "SItransform_matrix arbitrary points" begin
        sp = SplineParameters(xmin=0.0, xmax=5.0, num_cells=5,
            mubar=3, quadrature=:gauss, l_q=2.0,
            BCL=CubicBSpline.R0, BCR=CubicBSpline.R0)
        spline = Spline1D(sp)

        # Set some test coefficients
        for i in 1:sp.bDim
            spline.a[i] = sin(i * 0.5)
        end

        # Test with mishDim points (existing usage — backward compatible)
        pts_mish = spline.mishPoints
        M_mish = CubicBSpline.SItransform_matrix(spline, pts_mish, 0)
        @test size(M_mish) == (sp.mishDim, sp.bDim)

        # Test with non-mishDim-length points (this was broken before the fix)
        pts_arb = collect(LinRange(0.5, 4.5, 20))
        M_arb = CubicBSpline.SItransform_matrix(spline, pts_arb, 0)
        @test size(M_arb) == (20, sp.bDim)

        # Verify matrix evaluation matches function evaluation
        u_func = SItransform(sp, spline.a, pts_arb, 0)
        u_mat = M_arb * spline.a
        @test u_func ≈ u_mat atol=1e-12
    end

    @testset "FItransform_matrix" begin
        fp = FourierParameters(ymin=0.0, kmax=5, yDim=20, bDim=11)
        ring = Fourier1D(fp)

        # Set some test coefficients
        for i in 1:fp.bDim
            ring.b[i] = cos(i * 0.3)
        end

        # Evaluate at ring's own mish points → should match dft_matrix
        M_mish = Fourier.FItransform_matrix(ring, ring.mishPoints, 0)
        M_dft = Fourier.dft_matrix(ring)
        @test size(M_mish) == (fp.yDim, fp.bDim)
        @test M_mish ≈ M_dft atol=1e-12

        # Evaluate at arbitrary points
        pts = collect(LinRange(0.0, 2π - 0.01, 30))
        M = Fourier.FItransform_matrix(ring, pts, 0)
        @test size(M) == (30, fp.bDim)

        # Check derivative consistency: M1 * b should be the derivative of M0 * b
        M0 = Fourier.FItransform_matrix(ring, pts, 0)
        M1 = Fourier.FItransform_matrix(ring, pts, 1)
        M1_dft = Fourier.dft_1st_derivative(ring)
        M1_mish = Fourier.FItransform_matrix(ring, ring.mishPoints, 1)
        @test M1_mish ≈ M1_dft atol=1e-12

        # Second derivative
        M2 = Fourier.FItransform_matrix(ring, pts, 2)
        M2_dft = Fourier.dft_2nd_derivative(ring)
        M2_mish = Fourier.FItransform_matrix(ring, ring.mishPoints, 2)
        @test M2_mish ≈ M2_dft atol=1e-12
    end

    @testset "CItransform_matrix" begin
        cp = ChebyshevParameters(zmin=0.0, zmax=10.0, zDim=15, bDim=15,
            BCB=Chebyshev.R0, BCT=Chebyshev.R0)
        col = Chebyshev1D(cp)

        # Set some test coefficients
        for i in 1:cp.zDim
            col.a[i] = exp(-0.1 * i)
        end

        # Evaluate at CGL points → should match dct_matrix
        cgl_pts = col.mishPoints
        M_cgl = Chebyshev.CItransform_matrix(col, cgl_pts, 0)
        M_dct = Chebyshev.dct_matrix(cp.zDim)
        @test size(M_cgl) == (cp.zDim, cp.zDim)
        @test M_cgl ≈ M_dct atol=1e-10

        # Evaluate at arbitrary points within domain
        pts = collect(LinRange(0.5, 9.5, 25))
        M = Chebyshev.CItransform_matrix(col, pts, 0)
        @test size(M) == (25, cp.zDim)

        # Verify 0th derivative matches _cheb_eval_pts!
        col.b .= col.a[1:cp.bDim]  # For R0 BCs, CAtransform is identity-like
        Chebyshev.CAtransform!(col)
        ref = zeros(Float64, length(pts))
        Springsteel._cheb_eval_pts!(col, pts, ref)
        result = M * col.a
        @test result ≈ ref atol=1e-10
    end

    # ════════════════════════════════════════════════════════════════════════
    # Layer 1: grid_from_regular_data
    # ════════════════════════════════════════════════════════════════════════

    @testset "grid_from_regular_data 1D" begin
        # Create regular data: f(x) = sin(2πx/L)
        N = 15
        L = 5.0
        h = L / N
        x = [(i - 0.5) * h for i in 1:N]  # midpoint-rule positions for mubar=1, 15 cells
        f = sin.(2π .* x ./ L)
        data = reshape(f, :, 1)

        grid = grid_from_regular_data(x, data; mubar=1, samples=:midpoint, vars=["u"])
        @test grid isa R_Grid
        @test grid.params.num_cells == 15
        @test grid.params.mubar == 1
        @test grid.params.quadrature == :regular
        @test grid.params.iMin ≈ 0.0 atol=1e-12
        @test grid.params.iMax ≈ L atol=1e-12
        @test grid.physical[:, 1, 1] ≈ f atol=1e-12

        # Derivative slots should be NaN
        @test all(isnan, grid.physical[:, 1, 2])
        @test all(isnan, grid.physical[:, 1, 3])

        # Test with mubar=3
        N3 = 12
        h3 = L / N3
        x3 = [(i - 0.5) * h3 for i in 1:N3]
        f3 = sin.(2π .* x3 ./ L)
        data3 = reshape(f3, :, 1)

        grid3 = grid_from_regular_data(x3, data3; mubar=3, samples=:midpoint, vars=["u"])
        @test grid3.params.num_cells == 4
        @test grid3.params.mubar == 3
        @test grid3.params.iDim == 12

        # Divisibility is scoped to the :midpoint convention, where the input IS the
        # mish. :nodal projects instead, so it has no such requirement.
        @test_throws ArgumentError grid_from_regular_data(x, data; mubar=4,
            samples=:midpoint, vars=["u"])
        @test grid_from_regular_data(x, data; mubar=4, vars=["u"]) isa R_Grid

        # Test error for non-uniform spacing
        x_bad = [1.0, 2.0, 3.5]
        @test_throws ArgumentError grid_from_regular_data(x_bad, ones(3, 1); mubar=1, samples=:midpoint)
    end

    @testset "grid_from_regular_data 2D" begin
        Nx, Ny = 6, 9
        Lx, Ly = 4.0, 6.0
        hx, hy = Lx / Nx, Ly / Ny
        x = [(i - 0.5) * hx for i in 1:Nx]
        y = [(j - 0.5) * hy for j in 1:Ny]

        # f(x,y) = sin(x) * cos(y) — data in i-outer, j-inner order
        data = zeros(Nx * Ny, 1)
        for i in 1:Nx
            for j in 1:Ny
                flat = (i - 1) * Ny + j
                data[flat, 1] = sin(x[i]) * cos(y[j])
            end
        end

        grid = grid_from_regular_data(x, y, data; mubar=3, samples=:midpoint, vars=["u"])
        @test grid isa RR_Grid
        @test grid.params.iDim == 6
        @test grid.params.jDim == 9
        @test grid.params.num_cells == 2  # 6/3
        @test grid.params.iMin ≈ 0.0 atol=1e-12
        @test grid.params.iMax ≈ Lx atol=1e-12
        @test grid.params.jMin ≈ 0.0 atol=1e-12
        @test grid.params.jMax ≈ Ly atol=1e-12
        @test grid.physical[:, 1, 1] ≈ data[:, 1] atol=1e-12
        @test all(isnan, grid.physical[:, 1, 2])
    end

    @testset "grid_from_regular_data 3D" begin
        Nx, Ny, Nz = 3, 3, 3
        Lx, Ly, Lz = 3.0, 3.0, 3.0
        hx, hy, hz = Lx / Nx, Ly / Ny, Lz / Nz
        x = [(i - 0.5) * hx for i in 1:Nx]
        y = [(j - 0.5) * hy for j in 1:Ny]
        z = [(k - 0.5) * hz for k in 1:Nz]

        data = zeros(Nx * Ny * Nz, 1)
        idx = 1
        for i in 1:Nx
            for j in 1:Ny
                for k in 1:Nz
                    data[idx, 1] = x[i] + y[j] + z[k]
                    idx += 1
                end
            end
        end

        grid = grid_from_regular_data(x, y, z, data; mubar=1, samples=:midpoint, vars=["u"])
        @test grid isa RRR_Grid
        @test grid.params.iDim == 3
        @test grid.params.jDim == 3
        @test grid.params.kDim == 3
    end

    @testset "grid_from_regular_data auto var names" begin
        x = collect(LinRange(0.5, 4.5, 5))
        data = hcat(sin.(x), cos.(x))
        grid = grid_from_regular_data(x, data; mubar=1, samples=:midpoint)
        @test haskey(grid.params.vars, "v1")
        @test haskey(grid.params.vars, "v2")
    end

    @testset "grid_from_regular_data accepts BoundaryConditions structs" begin
        # The struct-BC API never reached grid_from_regular_data: its BC kwargs were
        # annotated ::Dict, so a bare DirichletBC() -- which is not a Dict -- raised a
        # MethodError. The call documented in docs/src/tutorial.md did not run.
        x = collect(0.5:1.0:29.5)
        data = reshape(sin.(x), :, 1)

        grid = grid_from_regular_data(x, data; mubar=1, samples=:midpoint,
                                      BCL=DirichletBC(), BCR=DirichletBC(), vars=["u"])
        @test grid isa R_Grid
        # A bare BC is broadcast to every variable
        @test grid.params.BCL["u"] == DirichletBC()
        @test grid.params.BCR["u"] == DirichletBC()

        # A per-variable Dict of struct BCs passes through untouched
        grid2 = grid_from_regular_data(x, data; mubar=1, samples=:midpoint,
                                       BCL=Dict("u" => NeumannBC()),
                                       BCR=Dict("u" => DirichletBC()), vars=["u"])
        @test grid2.params.BCL["u"] == NeumannBC()
        @test grid2.params.BCR["u"] == DirichletBC()

        # Legacy Dict BCs still work, and still broadcast
        grid3 = grid_from_regular_data(x, data; mubar=1, samples=:midpoint, BCL=CubicBSpline.R1T1, vars=["u"])
        @test grid3.params.BCL["u"] == CubicBSpline.R1T1
        @test grid3.params.BCR["u"] == CubicBSpline.R0        # untouched default

        # The 2D and 3D overloads take struct BCs on every axis too
        y = collect(0.5:1.0:11.5)
        grid4 = grid_from_regular_data(x, y, reshape(ones(30 * 12), :, 1); mubar=1, samples=:midpoint,
                                       BCL=DirichletBC(), BCU=NaturalBC(), vars=["u"])
        @test grid4 isa RR_Grid
        @test grid4.params.BCU["u"] == NaturalBC()

        # ... and the struct BCs are actually *enforced*, not merely stored: on a constant
        # field, the struct spelling must reproduce its documented legacy equivalent
        # exactly -- NaturalBC() == R0 (unconstrained), DirichletBC(0) == R1T0 (u -> 0).
        flat = reshape(ones(length(x)), :, 1)
        edge(bc) = begin
            g = grid_from_regular_data(x, flat; mubar=1, samples=:midpoint, BCL=bc, BCR=bc, vars=["u"])
            spectralTransform!(g); gridTransform!(g)
            g.physical[1, 1, 1]
        end
        @test edge(NaturalBC())   ≈ edge(CubicBSpline.R0)
        @test edge(DirichletBC()) ≈ edge(CubicBSpline.R1T0)
        @test edge(NaturalBC())   ≈ 1.0                       # no constraint
        @test edge(DirichletBC())  <  edge(NaturalBC())        # pulled toward zero
    end

    @testset "grid_from_regular_data accepts vector data" begin
        # Single-variable data as a plain vector, rather than an (npoints, 1) matrix.
        # The documented examples pass a vector, but only the matrix overload existed.
        x = collect(0.0:0.05:1.0)
        vec_data = @. exp(-(x - 0.5)^2 / 0.01)
        mat_data = reshape(vec_data, :, 1)

        gv = grid_from_regular_data(x, vec_data; mubar=1, samples=:midpoint, vars=["u"])
        gm = grid_from_regular_data(x, mat_data; mubar=1, samples=:midpoint, vars=["u"])
        @test gv isa R_Grid
        # isequal, not ==: the derivative slots are filled with NaN, and NaN != NaN
        @test isequal(gv.physical, gm.physical)
        @test gv.params.iDim == gm.params.iDim

        # 2D and 3D take vector data too
        y = collect(0.0:0.25:0.75)
        g2 = grid_from_regular_data(x, y, ones(length(x) * length(y)); mubar=1,
                                    samples=:midpoint, vars=["u"])
        @test g2 isa RR_Grid
        @test g2.physical[:, 1, 1] == ones(length(x) * length(y))

        z = collect(0.0:0.5:0.5)
        n3 = length(x) * length(y) * length(z)
        g3 = grid_from_regular_data(x, y, z, ones(n3); mubar=1, samples=:midpoint,
                                    vars=["u"])
        @test g3 isa RRR_Grid

        # ... and vector data composes with the struct BCs
        g4 = grid_from_regular_data(x, vec_data; mubar=1, samples=:midpoint,
                                    BCL=DirichletBC(), BCR=DirichletBC(), vars=["u"])
        @test g4.params.BCL["u"] == DirichletBC()
    end

    # ════════════════════════════════════════════════════════════════════════
    # Layer 1: grid_from_netcdf
    # ════════════════════════════════════════════════════════════════════════

    @testset "grid_from_netcdf 1D roundtrip" begin
        # Hand-built file on MIDPOINT coordinates, so it pins the :midpoint path.
        # The write_netcdf -> grid_from_netcdf round trip (nodal) is covered
        # separately in "nodal round trip" below.
        N = 12
        L = 6.0
        h = L / N
        x = [(i - 0.5) * h for i in 1:N]
        f = sin.(2π .* x ./ L)
        data = reshape(f, :, 1)

        source = grid_from_regular_data(x, data; mubar=3, samples=:midpoint, vars=["temperature"])

        # Write a simple netcdf file manually for testing
        tmpfile = tempname() * ".nc"
        try
            NCDatasets.NCDataset(tmpfile, "c") do ds
                NCDatasets.defDim(ds, "x", N)
                ncx = NCDatasets.defVar(ds, "x", Float64, ("x",))
                ncf = NCDatasets.defVar(ds, "temperature", Float64, ("x",))
                ncx[:] = x
                ncf[:] = f
            end

            loaded = grid_from_netcdf(tmpfile; mubar=3, samples=:midpoint)
            @test loaded isa R_Grid
            @test loaded.params.num_cells == 4  # 12/3
            @test loaded.params.iDim == 12
            @test loaded.physical[:, 1, 1] ≈ f atol=1e-12
        finally
            isfile(tmpfile) && rm(tmpfile)
        end
    end


    @testset "nodal round trip (issue #24)" begin
        # write_netcdf emits `num_cells + 1` endpoint-inclusive nodes. Under the
        # :nodal convention those nodes become the cell boundaries, so num_cells and
        # the domain come back exactly -- for EVERY cell count, with no mubar
        # divisibility requirement. On main, 10/12/13/15/16 threw an ArgumentError
        # and 11/14 silently returned num_cells=4/5 on a domain widened by h/2.
        f(x) = sin(2π * x / 10) + 0.3cos(5π * x / 10)
        R0 = CubicBSpline.R0

        @testset "structure is exact for every cell count" begin
            for nc in (10, 11, 12, 13, 14, 15, 16, 25)
                gp = SpringsteelGridParameters(geometry="R", iMin=0.0, iMax=10.0,
                    num_cells=nc, vars=Dict("u" => 1),
                    BCL=Dict("u" => R0), BCR=Dict("u" => R0))
                src = createGrid(gp)
                src.physical[:, 1, 1] .= f.(getGridpoints(src))
                spectralTransform!(src); gridTransform!(src)
                fn = tempname() * ".nc"
                try
                    write_netcdf(fn, src)
                    loaded = grid_from_netcdf(fn)
                    @test loaded.params.num_cells == nc
                    @test loaded.params.iMin ≈ 0.0 atol=1e-12
                    @test loaded.params.iMax ≈ 10.0 atol=1e-12
                    @test loaded.params.mubar == 3

                    # Values are interpolated, not assigned: compare against the
                    # source spline evaluated on the reconstructed mish. Tolerance
                    # is measured, and tightens with resolution (1.6e-2 at nc=10,
                    # 2.7e-4 at nc=25) -- see the convergence test below.
                    ref = regularGridTransform(src, collect(getGridpoints(loaded)))[:, 1, 1]
                    # elementwise, not the 2-norm `≈` would use
                    @test maximum(abs.(loaded.physical[:, 1, 1] .- ref)) < 2e-2
                finally
                    isfile(fn) && rm(fn)
                end
            end
        end

        @testset "accuracy improves with resolution" begin
            errs = Float64[]
            for nc in (10, 16, 25)
                gp = SpringsteelGridParameters(geometry="R", iMin=0.0, iMax=10.0,
                    num_cells=nc, vars=Dict("u" => 1),
                    BCL=Dict("u" => R0), BCR=Dict("u" => R0))
                src = createGrid(gp)
                src.physical[:, 1, 1] .= f.(getGridpoints(src))
                spectralTransform!(src); gridTransform!(src)
                fn = tempname() * ".nc"
                try
                    write_netcdf(fn, src)
                    loaded = grid_from_netcdf(fn)
                    ref = regularGridTransform(src, collect(getGridpoints(loaded)))[:, 1, 1]
                    push!(errs, maximum(abs.(loaded.physical[:, 1, 1] .- ref)))
                finally
                    isfile(fn) && rm(fn)
                end
            end
            @test issorted(errs, rev=true)   # strictly improving
            @test errs[end] < errs[1] / 10
        end

        @testset "input length need not relate to mubar" begin
            # Every one of these is a different residue mod 3; none may throw.
            for N in 13:19
                x = collect(range(0.0, 10.0, length=N))
                g = grid_from_regular_data(x, reshape(f.(x), :, 1); mubar=3, vars=["u"])
                @test g isa R_Grid
                @test g.params.num_cells == N - 1
                @test g.params.iMin ≈ 0.0 atol=1e-12
                @test g.params.iMax ≈ 10.0 atol=1e-12
            end
        end

        @testset "linear data reconstructs to roundoff" begin
            # A straight line lies in the spline space and is unaffected by the
            # natural-BC closure, so it pins the projection itself rather than the
            # interpolation error. This is also the guard for the extended-grid BC
            # choice: with R1T0 instead of R0 the error jumps to ~8e-2.
            N = 21
            x = collect(range(0.0, 4.0, length=N))
            g = grid_from_regular_data(x, reshape(2.5 .* x .+ 1.0, :, 1);
                                       mubar=3, vars=["u"])
            @test maximum(abs.(g.physical[:, 1, 1] .- (2.5 .* getGridpoints(g) .+ 1.0))) < 1e-5
        end

        @testset "mubar is free" begin
            N = 17
            x = collect(range(0.0, 6.0, length=N))
            d = reshape(sin.(x), :, 1)
            for mb in (1, 2, 3, 5)
                g = grid_from_regular_data(x, d; mubar=mb, vars=["u"])
                @test g.params.num_cells == N - 1
                @test g.params.iDim == (N - 1) * mb
                @test maximum(abs.(g.physical[:, 1, 1] .- sin.(getGridpoints(g)))) < 5e-3
            end
        end

        @testset "explicit num_cells decouples grid from input resolution" begin
            N = 41
            x = collect(range(0.0, 8.0, length=N))
            d = reshape(sin.(x), :, 1)
            g = grid_from_regular_data(x, d; mubar=3, num_cells=7, vars=["u"])
            @test g.params.num_cells == 7
            @test g.params.iDim == 21
            @test maximum(abs.(g.physical[:, 1, 1] .- sin.(getGridpoints(g)))) < 5e-3
            @test_throws ArgumentError grid_from_regular_data(x, d; num_cells=0, vars=["u"])
        end

        @testset "very short input falls back to linear" begin
            # Two nodes carry exactly a straight line, and the mubar=1 fit is not
            # usable below three nodes (its PQ factorisation is erratic at N=2).
            x = [0.0, 2.0]
            g = grid_from_regular_data(x, reshape([1.0, 5.0], :, 1); mubar=2, vars=["u"])
            @test g isa R_Grid
            @test g.params.num_cells == 1
            @test maximum(abs.(g.physical[:, 1, 1] .- (1.0 .+ 2.0 .* getGridpoints(g)))) < 1e-12
        end

        @testset "ambiguous-call warning on the v1.2.0 default change" begin
            # The default flipped from :midpoint to :nodal. Warn on exactly the
            # calls whose result changed SILENTLY: no `samples`, no `num_cells`,
            # and every length divisible by mubar. Where a length was not
            # divisible the old code threw, so nothing silent happened.
            # Uses @test_logs only: it builds its TestLogger with
            # respect_maxlog=false, so `maxlog=1` on the warning does not hide
            # repeated assertions, and it avoids the TestLogger keyword whose
            # availability varies across the supported Julia range.
            xdiv = collect(range(0.0, 5.0, length=12))    # 12 % 3 == 0
            ddiv = reshape(sin.(xdiv), :, 1)
            xnon = collect(range(0.0, 5.0, length=13))    # 13 % 3 != 0
            dnon = reshape(sin.(xnon), :, 1)

            @test_logs (:warn,) match_mode=:any grid_from_regular_data(
                xdiv, ddiv; mubar=3, vars=["u"])
            # stating the convention silences it, either way
            @test_logs min_level=Logging.Warn grid_from_regular_data(
                xdiv, ddiv; mubar=3, samples=:nodal, vars=["u"])
            @test_logs min_level=Logging.Warn grid_from_regular_data(
                xdiv, ddiv; mubar=3, samples=:midpoint, vars=["u"])
            # an explicit num_cells is new-API usage; nothing to warn about
            @test_logs min_level=Logging.Warn grid_from_regular_data(
                xdiv, ddiv; mubar=3, num_cells=4, vars=["u"])
            # not divisible: the old code raised ArgumentError here, so the change
            # is error -> success, which is not silent
            @test_logs min_level=Logging.Warn grid_from_regular_data(
                xnon, dnon; mubar=3, vars=["u"])

            # warning or not, the result follows the new default
            @test grid_from_regular_data(xdiv, ddiv; mubar=3, vars=["u"]).params.num_cells ==
                  length(xdiv) - 1

            # 2-D warns only when BOTH axes would have been accepted before
            xs = collect(range(0.0, 3.0, length=6))
            ys = collect(range(0.0, 4.0, length=9))
            ys_non = collect(range(0.0, 4.0, length=10))
            @test_logs (:warn,) match_mode=:any grid_from_regular_data(
                xs, ys, reshape(ones(6 * 9), :, 1); mubar=3, vars=["u"])
            @test_logs min_level=Logging.Warn grid_from_regular_data(
                xs, ys_non, reshape(ones(6 * 10), :, 1); mubar=3, vars=["u"])

            # invalid values are still rejected outright
            @test_throws ArgumentError grid_from_regular_data(xdiv, ddiv; samples=:cell_edge)
        end

        @testset "samples is validated" begin
            x = collect(range(0.0, 1.0, length=9))
            d = reshape(sin.(x), :, 1)
            @test_throws ArgumentError grid_from_regular_data(x, d; samples=:cell_edge)
        end

        @testset "2-D and 3-D with non-divisible sizes" begin
            Nx, Ny = 14, 11
            xs = collect(range(0.0, 3.0, length=Nx))
            ys = collect(range(0.0, 5.0, length=Ny))
            # linear in x only: exact under a correct tensor product, and wildly
            # wrong if the two axes were crossed (the domains differ)
            d2 = zeros(Nx * Ny, 1)
            for i in 1:Nx, j in 1:Ny
                d2[(i - 1) * Ny + j, 1] = xs[i]
            end
            g2 = grid_from_regular_data(xs, ys, d2; mubar=3, vars=["u"])
            @test g2 isa RR_Grid
            @test g2.params.num_cells_i == Nx - 1
            @test g2.params.num_cells_j == Ny - 1
            @test g2.params.iMax ≈ 3.0 atol=1e-12
            @test g2.params.jMax ≈ 5.0 atol=1e-12
            p2 = getGridpoints(g2)
            @test maximum(abs.(g2.physical[:, 1, 1] .- p2[:, 1])) < 1e-4

            Nx3, Ny3, Nz3 = 8, 7, 10
            x3 = collect(range(0.0, 2.0, length=Nx3))
            y3 = collect(range(0.0, 3.0, length=Ny3))
            z3 = collect(range(0.0, 4.0, length=Nz3))
            d3 = zeros(Nx3 * Ny3 * Nz3, 1)
            for i in 1:Nx3, j in 1:Ny3, k in 1:Nz3
                d3[((i - 1) * Ny3 + (j - 1)) * Nz3 + k, 1] = z3[k]   # linear in z only
            end
            g3 = grid_from_regular_data(x3, y3, z3, d3; mubar=3, vars=["u"])
            @test g3 isa RRR_Grid
            @test (g3.params.num_cells_i, g3.params.num_cells_j, g3.params.num_cells_k) ==
                  (Nx3 - 1, Ny3 - 1, Nz3 - 1)
            p3 = getGridpoints(g3)
            @test maximum(abs.(g3.physical[:, 1, 1] .- p3[:, 3])) < 1e-4
        end
    end

    @testset "grid_from_netcdf time axis" begin
        # Shared 1-D fixture: N must be a multiple of mubar for the midpoint
        # convention grid_from_regular_data expects.
        N  = 12
        L  = 6.0
        h  = L / N
        xs = [(i - 0.5) * h for i in 1:N]
        fv = sin.(2π .* xs ./ L)
        NT = 4

        # Write a file with a CF-compliant time axis. `tfirst` controls whether the
        # variable is stored (time, x) — as write_netcdf does — or (x, time), as
        # many hand-built and model-output files do.
        function cf_time_file(nt::Int; tfirst::Bool=true, offset::Bool=true)
            f = tempname() * ".nc"
            NCDatasets.NCDataset(f, "c") do ds
                NCDatasets.defDim(ds, "time", nt)
                NCDatasets.defDim(ds, "x", N)
                tv = NCDatasets.defVar(ds, "time", Float64, ("time",))
                tv.attrib["units"]    = "seconds since 1970-01-01T00:00:00Z"
                tv.attrib["calendar"] = "gregorian"
                tv[:] = collect(0.0:3600.0:3600.0 * (nt - 1))
                NCDatasets.defVar(ds, "x", Float64, ("x",))[:] = xs
                dims = tfirst ? ("time", "x") : ("x", "time")
                u = NCDatasets.defVar(ds, "u", Float64, dims)
                for t in 1:nt
                    slice = offset ? fv .+ t : fv
                    tfirst ? (u[t, :] = slice) : (u[:, t] = slice)
                end
            end
            return f
        end

        @testset "CF time, single step, loads with no keywords" begin
            f = cf_time_file(1; offset=false)
            try
                loaded = grid_from_netcdf(f; mubar=3, samples=:midpoint)
                @test loaded isa R_Grid
                @test loaded.params.iDim == N
                @test loaded.physical[:, 1, 1] ≈ fv
                @test haskey(loaded.params.vars, "u")
                # the time coordinate must not become a field
                @test !haskey(loaded.params.vars, "time")
            finally
                isfile(f) && rm(f)
            end
        end

        @testset "dim_names without var_names (issue #22 defect 2)" begin
            # Previously this still raised MethodError(Float64, ::DateTime): the
            # data-variable inference excluded only the caller's chosen dims, so
            # `time` was adopted as a data variable. The docs told users both
            # keywords were required; they are not.
            f = cf_time_file(1; offset=false)
            try
                loaded = grid_from_netcdf(f; dim_names=["x"], mubar=3, samples=:midpoint)
                @test collect(keys(loaded.params.vars)) == ["u"]
                @test loaded.physical[:, 1, 1] ≈ fv
            finally
                isfile(f) && rm(f)
            end
        end

        @testset "numeric time with no CF metadata (issue #22 defect 3)" begin
            # The silent-corruption case: a time axis carrying no CF `units`
            # decodes to Float64 and used to be adopted as a *spatial* dimension,
            # producing a 2-D grid with a cubic spline fitted through time — no
            # error, no warning. It must now be excluded, with a warning.
            f = tempname() * ".nc"
            NCDatasets.NCDataset(f, "c") do ds
                NCDatasets.defDim(ds, "time", 1)
                NCDatasets.defDim(ds, "x", N)
                NCDatasets.defVar(ds, "time", Float64, ("time",))[:] = [0.0]
                NCDatasets.defVar(ds, "x", Float64, ("x",))[:] = xs
                NCDatasets.defVar(ds, "u", Float64, ("time", "x"))[:, :] = reshape(fv, 1, N)
            end
            try
                loaded = @test_logs (:warn,) match_mode=:any grid_from_netcdf(f; mubar=3, samples=:midpoint)
                @test loaded isa R_Grid          # NOT RR_Grid
                @test !(loaded isa RR_Grid)
                @test loaded.params.iDim == N    # grid is over x alone
                @test loaded.physical[:, 1, 1] ≈ fv
            finally
                isfile(f) && rm(f)
            end
        end

        @testset "time_index selection" begin
            f = cf_time_file(NT)
            try
                # slices are distinguishable: u[t, :] == fv .+ t
                @test grid_from_netcdf(f; time_index=1, mubar=3, samples=:midpoint).physical[:, 1, 1] ≈ fv .+ 1.0
                @test grid_from_netcdf(f; time_index=3, mubar=3, samples=:midpoint).physical[:, 1, 1] ≈ fv .+ 3.0

                # a slice is never chosen silently
                err = try
                    grid_from_netcdf(f; mubar=3, samples=:midpoint); nothing
                catch e; e end
                @test err isa ArgumentError
                msg = sprint(showerror, err)
                @test occursin("time", msg)
                @test occursin("time_index", msg)
                @test occursin("4", msg)

                @test_throws ArgumentError grid_from_netcdf(f; time_index=0, mubar=3, samples=:midpoint)
                @test_throws ArgumentError grid_from_netcdf(f; time_index=NT + 1, mubar=3, samples=:midpoint)
            finally
                isfile(f) && rm(f)
            end
        end

        @testset "time dimension stored last" begin
            # write_netcdf puts time first; hand-built and model files often put it
            # last. The slice is located by position in the variable's own dims.
            f = cf_time_file(NT; tfirst=false)
            try
                @test grid_from_netcdf(f; time_index=3, mubar=3, samples=:midpoint).physical[:, 1, 1] ≈ fv .+ 3.0
            finally
                isfile(f) && rm(f)
            end
        end

        @testset "time axis named in dim_names is dropped, with an explanation" begin
            # A caller who asks for the time axis as a spatial dimension gets it
            # dropped and told why, rather than a spline fitted through time.
            f = cf_time_file(1; offset=false)
            try
                loaded = @test_logs (:info,) match_mode=:any grid_from_netcdf(
                    f; dim_names=["time", "x"], mubar=3, samples=:midpoint)
                @test loaded isa R_Grid
                @test loaded.params.iDim == N
                @test loaded.physical[:, 1, 1] ≈ fv
            finally
                isfile(f) && rm(f)
            end
        end

        @testset "time_index given but file has no time axis" begin
            f = tempname() * ".nc"
            NCDatasets.NCDataset(f, "c") do ds
                NCDatasets.defDim(ds, "x", N)
                NCDatasets.defVar(ds, "x", Float64, ("x",))[:] = xs
                NCDatasets.defVar(ds, "u", Float64, ("x",))[:] = fv
            end
            try
                @test_throws ArgumentError grid_from_netcdf(f; time_index=1, mubar=3, samples=:midpoint)
            finally
                isfile(f) && rm(f)
            end
        end

        @testset "2-D plus time yields a 2-D grid" begin
            # Guards that time is dropped BEFORE the "at most 3 dimensions" check:
            # this file has 3 named dimensions but is a 2-D grid.
            Nx, Ny = 6, 6
            hx, hy = 3.0 / Nx, 3.0 / Ny
            xv = [(i - 0.5) * hx for i in 1:Nx]
            yv = [(j - 0.5) * hy for j in 1:Ny]
            u2 = [sin(x) * cos(y) for x in xv, y in yv]
            f = tempname() * ".nc"
            NCDatasets.NCDataset(f, "c") do ds
                NCDatasets.defDim(ds, "time", 1)
                NCDatasets.defDim(ds, "x", Nx)
                NCDatasets.defDim(ds, "y", Ny)
                tv = NCDatasets.defVar(ds, "time", Float64, ("time",))
                tv.attrib["units"] = "seconds since 1970-01-01T00:00:00Z"
                tv[:] = [0.0]
                NCDatasets.defVar(ds, "x", Float64, ("x",))[:] = xv
                NCDatasets.defVar(ds, "y", Float64, ("y",))[:] = yv
                NCDatasets.defVar(ds, "u", Float64, ("time", "x", "y"))[1, :, :] = u2
            end
            try
                loaded = grid_from_netcdf(f; mubar=3, samples=:midpoint)
                @test loaded isa RR_Grid
                @test loaded.params.iDim == Nx
                @test loaded.params.jDim == Ny
                # i-outer, j-inner
                @test loaded.physical[(2 - 1) * Ny + 3, 1, 1] ≈ u2[2, 3]
            finally
                isfile(f) && rm(f)
            end
        end

        @testset "3-D plus time yields a 3-D grid" begin
            Nx = Ny = Nz = 6
            xv = [(i - 0.5) * (3.0 / Nx) for i in 1:Nx]
            yv = [(j - 0.5) * (3.0 / Ny) for j in 1:Ny]
            zv = [(k - 0.5) * (3.0 / Nz) for k in 1:Nz]
            u3 = [sin(x) * cos(y) + z for x in xv, y in yv, z in zv]
            f = tempname() * ".nc"
            NCDatasets.NCDataset(f, "c") do ds
                NCDatasets.defDim(ds, "time", 1)
                NCDatasets.defDim(ds, "x", Nx)
                NCDatasets.defDim(ds, "y", Ny)
                NCDatasets.defDim(ds, "z", Nz)
                tv = NCDatasets.defVar(ds, "time", Float64, ("time",))
                tv.attrib["units"] = "seconds since 1970-01-01T00:00:00Z"
                tv[:] = [0.0]
                NCDatasets.defVar(ds, "x", Float64, ("x",))[:] = xv
                NCDatasets.defVar(ds, "y", Float64, ("y",))[:] = yv
                NCDatasets.defVar(ds, "z", Float64, ("z",))[:] = zv
                NCDatasets.defVar(ds, "u", Float64, ("time", "x", "y", "z"))[1, :, :, :] = u3
            end
            try
                loaded = grid_from_netcdf(f; mubar=3, samples=:midpoint)
                @test loaded isa RRR_Grid
                @test loaded.params.iDim == Nx
                @test loaded.params.jDim == Ny
                @test loaded.params.kDim == Nz
            finally
                isfile(f) && rm(f)
            end
        end

        @testset "variable stored in a different dimension order" begin
            # docs/src/interpolation.md promises the factory "handles dimension
            # permutation ... regardless of how the file was written". Before this
            # change the variable's own dimension order was never consulted, so a
            # variable stored (y, x) was silently transposed.
            Nx, Ny = 6, 9
            xv = [(i - 0.5) * (3.0 / Nx) for i in 1:Nx]
            yv = [(j - 0.5) * (4.0 / Ny) for j in 1:Ny]
            u2 = [10.0 * i + j for i in 1:Nx, j in 1:Ny]   # deliberately asymmetric
            f = tempname() * ".nc"
            NCDatasets.NCDataset(f, "c") do ds
                NCDatasets.defDim(ds, "x", Nx)
                NCDatasets.defDim(ds, "y", Ny)
                NCDatasets.defVar(ds, "x", Float64, ("x",))[:] = xv
                NCDatasets.defVar(ds, "y", Float64, ("y",))[:] = yv
                # stored (y, x) — the transpose of the requested dim order
                NCDatasets.defVar(ds, "u", Float64, ("y", "x"))[:, :] = permutedims(u2, (2, 1))
            end
            try
                loaded = grid_from_netcdf(f; dim_names=["x", "y"], mubar=3, samples=:midpoint)
                @test loaded.params.iDim == Nx
                @test loaded.params.jDim == Ny
                @test loaded.physical[(2 - 1) * Ny + 3, 1, 1] ≈ u2[2, 3]
                @test loaded.physical[(5 - 1) * Ny + 7, 1, 1] ≈ u2[5, 7]
            finally
                isfile(f) && rm(f)
            end
        end

        @testset "_FillValue decodes to NaN" begin
            # write_netcdf writes fillvalue=NaN on every data variable, so its own
            # output comes back as Union{Missing,Float64}; a bare Float64.() throws.
            f = tempname() * ".nc"
            NCDatasets.NCDataset(f, "c") do ds
                NCDatasets.defDim(ds, "time", 1)
                NCDatasets.defDim(ds, "x", N)
                tv = NCDatasets.defVar(ds, "time", Float64, ("time",))
                tv.attrib["units"] = "seconds since 1970-01-01T00:00:00Z"
                tv[:] = [0.0]
                NCDatasets.defVar(ds, "x", Float64, ("x",))[:] = xs
                gappy = copy(fv); gappy[4] = NaN
                NCDatasets.defVar(ds, "u", Float64, ("time", "x"),
                    fillvalue=NaN)[:, :] = reshape(gappy, 1, N)
            end
            try
                loaded = grid_from_netcdf(f; mubar=3, samples=:midpoint)
                @test isnan(loaded.physical[4, 1, 1])
                @test loaded.physical[5, 1, 1] ≈ fv[5]
            finally
                isfile(f) && rm(f)
            end
        end

        @testset "grid_mapping scalar is not a data variable" begin
            f = tempname() * ".nc"
            NCDatasets.NCDataset(f, "c") do ds
                NCDatasets.defDim(ds, "x", N)
                NCDatasets.defVar(ds, "x", Float64, ("x",))[:] = xs
                NCDatasets.defVar(ds, "u", Float64, ("x",))[:] = fv
                NCDatasets.defVar(ds, "crs", Int32, ())[:] = Int32(0)
            end
            try
                loaded = grid_from_netcdf(f; mubar=3, samples=:midpoint)
                @test collect(keys(loaded.params.vars)) == ["u"]
            finally
                isfile(f) && rm(f)
            end
        end

        @testset "rank mismatch names the variable" begin
            Nx, Ny = 6, 6
            f = tempname() * ".nc"
            NCDatasets.NCDataset(f, "c") do ds
                NCDatasets.defDim(ds, "x", Nx)
                NCDatasets.defDim(ds, "y", Ny)
                NCDatasets.defVar(ds, "x", Float64, ("x",))[:] = collect(1.0:Nx)
                NCDatasets.defVar(ds, "y", Float64, ("y",))[:] = collect(1.0:Ny)
                NCDatasets.defVar(ds, "u", Float64, ("x", "y"))[:, :] = zeros(Nx, Ny)
            end
            try
                err = try
                    grid_from_netcdf(f; dim_names=["x"], mubar=3, samples=:midpoint); nothing
                catch e; e end
                @test err isa ArgumentError
                @test occursin("u", sprint(showerror, err))
            finally
                isfile(f) && rm(f)
            end
        end
    end

    # ════════════════════════════════════════════════════════════════════════
    # Layer 2: interpolate_to_grid — 1D
    # ════════════════════════════════════════════════════════════════════════

    @testset "interpolate_to_grid 1D R→R" begin
        # Create source: regular grid with a smooth function
        N_src = 30
        L = 5.0
        h = L / N_src
        x = [(i - 0.5) * h for i in 1:N_src]
        f = sin.(2π .* x ./ L)
        data = reshape(f, :, 1)

        source = grid_from_regular_data(x, data; mubar=3, samples=:midpoint, vars=["u"])
        spectralTransform!(source)

        # Create target: Gauss-Legendre grid with different resolution
        tgp = SpringsteelGridParameters(
            geometry  = "R",
            iMin      = 0.0,
            iMax      = L,
            num_cells = 8,
            mubar     = 3,
            quadrature = :gauss,
            BCL       = Dict("u" => CubicBSpline.R0),
            BCR       = Dict("u" => CubicBSpline.R0),
            vars      = Dict("u" => 1),
        )
        target = createGrid(tgp)

        result = interpolate_to_grid(source, target)
        @test size(result) == (target.params.iDim, 1)

        # Check accuracy: the interpolated values should match the analytic function
        t_pts = getGridpoints(target)
        f_exact = sin.(2π .* t_pts ./ L)
        @test result[:, 1] ≈ f_exact atol=0.05  # limited by source resolution

        # Test mutating version
        interpolate_to_grid!(source, target)
        @test target.physical[:, 1, 1] ≈ result[:, 1] atol=1e-12
        @test all(isnan, target.physical[:, 1, 2])
    end

    @testset "interpolate_to_grid 1D variable matching" begin
        N = 12
        L = 4.0
        h = L / N
        x = [(i - 0.5) * h for i in 1:N]
        data_src = hcat(sin.(x), cos.(x))

        source = grid_from_regular_data(x, data_src; mubar=3, samples=:midpoint, vars=["u", "v"])
        spectralTransform!(source)

        # Target has only "u" + extra "w"
        tgp = SpringsteelGridParameters(
            geometry  = "R",
            iMin      = 0.0,
            iMax      = L,
            num_cells = 3,
            mubar     = 3,
            BCL       = Dict("u" => CubicBSpline.R0, "w" => CubicBSpline.R0),
            BCR       = Dict("u" => CubicBSpline.R0, "w" => CubicBSpline.R0),
            vars      = Dict("u" => 1, "w" => 2),
        )
        target = createGrid(tgp)

        result = interpolate_to_grid(source, target)
        @test size(result) == (target.params.iDim, 2)
        # "u" should be interpolated
        @test !any(isnan, result[:, 1])
        # "w" not in source → NaN
        @test all(isnan, result[:, 2])
    end

    @testset "interpolate_to_grid 1D out_of_bounds" begin
        N = 9
        h = 1.0
        x = [(i - 0.5) * h for i in 1:N]
        data = reshape(ones(N), :, 1)

        source = grid_from_regular_data(x, data; mubar=3, samples=:midpoint, vars=["u"])
        spectralTransform!(source)

        # Target extends beyond source domain
        tgp = SpringsteelGridParameters(
            geometry  = "R",
            iMin      = -2.0,
            iMax      = 12.0,
            num_cells = 7,
            mubar     = 3,
            BCL       = Dict("u" => CubicBSpline.R0),
            BCR       = Dict("u" => CubicBSpline.R0),
            vars      = Dict("u" => 1),
        )
        target = createGrid(tgp)

        # Default: NaN for out-of-bounds
        result_nan = interpolate_to_grid(source, target)
        @test any(isnan, result_nan[:, 1])

        # Fill value
        result_fill = interpolate_to_grid(source, target; out_of_bounds=0.0)
        @test !any(isnan, result_fill[:, 1])

        # Error mode
        @test_throws DomainError interpolate_to_grid(source, target; out_of_bounds=:error)
    end

    # ════════════════════════════════════════════════════════════════════════
    # Layer 2: interpolate_to_grid — 2D
    # ════════════════════════════════════════════════════════════════════════

    @testset "interpolate_to_grid 2D RR→RR" begin
        # Source: regular grid with f(x,y) = x + y (linear, exactly representable)
        Nx, Ny = 9, 9
        Lx, Ly = 3.0, 3.0
        hx, hy = Lx / Nx, Ly / Ny
        x = [(i - 0.5) * hx for i in 1:Nx]
        y = [(j - 0.5) * hy for j in 1:Ny]

        data = zeros(Nx * Ny, 1)
        for i in 1:Nx
            for j in 1:Ny
                data[(i-1)*Ny + j, 1] = x[i] + y[j]
            end
        end

        source = grid_from_regular_data(x, y, data; mubar=3, samples=:midpoint, vars=["u"])
        spectralTransform!(source)

        # Target: Gauss-Legendre grid
        tgp = SpringsteelGridParameters(
            geometry  = "RR",
            iMin      = 0.0,
            iMax      = Lx,
            num_cells = 4,
            mubar     = 3,
            jMin      = 0.0,
            jMax      = Ly,
            jDim      = 12,
            BCL       = Dict("u" => CubicBSpline.R0),
            BCR       = Dict("u" => CubicBSpline.R0),
            BCU       = Dict("u" => CubicBSpline.R0),
            BCD       = Dict("u" => CubicBSpline.R0),
            vars      = Dict("u" => 1),
        )
        target = createGrid(tgp)

        result = interpolate_to_grid(source, target)
        @test size(result, 1) == target.params.iDim * target.params.jDim

        # Check accuracy for linear function (should be very accurate)
        t_pts = getGridpoints(target)
        f_exact = t_pts[:, 1] .+ t_pts[:, 2]
        @test result[:, 1] ≈ f_exact atol=0.1

        # Test mutating version
        interpolate_to_grid!(source, target)
        @test target.physical[:, 1, 1] ≈ result[:, 1] atol=1e-12
    end

    @testset "interpolate_to_grid 3D RRR→RRR" begin
        # Source: regular grid with f(x,y,z) = x + y + z (linear, exact)
        Nx, Ny, Nz = 9, 9, 9
        Lx, Ly, Lz = 3.0, 3.0, 3.0
        hx, hy, hz = Lx / Nx, Ly / Ny, Lz / Nz
        x = [(i - 0.5) * hx for i in 1:Nx]
        y = [(j - 0.5) * hy for j in 1:Ny]
        z = [(k - 0.5) * hz for k in 1:Nz]

        data = zeros(Nx * Ny * Nz, 1)
        idx = 1
        for i in 1:Nx
            for j in 1:Ny
                for k in 1:Nz
                    data[idx, 1] = x[i] + y[j] + z[k]
                    idx += 1
                end
            end
        end

        source = grid_from_regular_data(x, y, z, data; mubar=3, samples=:midpoint, vars=["u"])
        spectralTransform!(source)

        # Target: Gauss-Legendre RRR grid (exercises the same-geometry 3D path,
        # _interpolate_3d!)
        tgp = SpringsteelGridParameters(
            geometry  = "RRR",
            iMin = 0.0, iMax = Lx, num_cells = 3, mubar = 3,
            jMin = 0.0, jMax = Ly, jDim = 9,
            kMin = 0.0, kMax = Lz, kDim = 9,
            BCL = Dict("u" => CubicBSpline.R0), BCR = Dict("u" => CubicBSpline.R0),
            BCU = Dict("u" => CubicBSpline.R0), BCD = Dict("u" => CubicBSpline.R0),
            BCB = Dict("u" => CubicBSpline.R0), BCT = Dict("u" => CubicBSpline.R0),
            vars = Dict("u" => 1))
        target = createGrid(tgp)

        result = interpolate_to_grid(source, target)
        @test size(result, 1) == target.params.iDim * target.params.jDim * target.params.kDim

        # Linear function should interpolate accurately
        t_pts = getGridpoints(target)
        f_exact = t_pts[:, 1] .+ t_pts[:, 2] .+ t_pts[:, 3]
        @test result[:, 1] ≈ f_exact atol=0.1

        # Mutating version agrees
        interpolate_to_grid!(source, target)
        @test target.physical[:, 1, 1] ≈ result[:, 1] atol=1e-12
    end

    # ════════════════════════════════════════════════════════════════════════
    # Layer 2: interpolate_to_grid — roundtrip accuracy
    # ════════════════════════════════════════════════════════════════════════

    @testset "interpolate_to_grid roundtrip 1D" begin
        # Create source grid (Gauss), set a known function, transform to spectral
        gp_src = SpringsteelGridParameters(
            geometry  = "R",
            iMin      = 0.0,
            iMax      = 4.0,
            num_cells = 10,
            mubar     = 3,
            quadrature = :gauss,
            BCL       = Dict("u" => CubicBSpline.R0),
            BCR       = Dict("u" => CubicBSpline.R0),
            vars      = Dict("u" => 1),
        )
        source = createGrid(gp_src)
        pts = getGridpoints(source)
        source.physical[:, 1, 1] .= sin.(2π .* pts ./ 4.0)
        spectralTransform!(source)

        # Target: different Gauss grid
        gp_tgt = SpringsteelGridParameters(
            geometry  = "R",
            iMin      = 0.0,
            iMax      = 4.0,
            num_cells = 12,
            mubar     = 3,
            quadrature = :gauss,
            BCL       = Dict("u" => CubicBSpline.R0),
            BCR       = Dict("u" => CubicBSpline.R0),
            vars      = Dict("u" => 1),
        )
        target = createGrid(gp_tgt)

        result = interpolate_to_grid(source, target)
        t_pts = getGridpoints(target)
        f_exact = sin.(2π .* t_pts ./ 4.0)

        # Accuracy limited by source resolution (10 cells with R0 BCs)
        @test result[:, 1] ≈ f_exact atol=0.01
    end

    # ════════════════════════════════════════════════════════════════════════
    # Layer 3: Coordinate mapping functions
    # ════════════════════════════════════════════════════════════════════════

    @testset "Coordinate mappings" begin

        @testset "Cart <-> Cyl 2D" begin
            # Basic roundtrip: first quadrant
            x, y = 3.0, 4.0
            r, λ = Springsteel.cartesian_to_cylindrical(x, y)
            @test r ≈ 5.0 atol=1e-14
            @test λ ≈ atan(y, x) atol=1e-14
            x2, y2 = Springsteel.cylindrical_to_cartesian(r, λ)
            @test x2 ≈ x atol=1e-14
            @test y2 ≈ y atol=1e-14

            # Negative quadrant: lambda should wrap to [0, 2pi)
            x_neg, y_neg = -1.0, -1.0
            r_neg, λ_neg = Springsteel.cartesian_to_cylindrical(x_neg, y_neg)
            @test r_neg ≈ sqrt(2.0) atol=1e-14
            @test λ_neg >= 0.0
            @test λ_neg < 2π
            @test λ_neg ≈ atan(y_neg, x_neg) + 2π atol=1e-14
            x3, y3 = Springsteel.cylindrical_to_cartesian(r_neg, λ_neg)
            @test x3 ≈ x_neg atol=1e-13
            @test y3 ≈ y_neg atol=1e-13

            # Along negative x-axis
            r_nx, λ_nx = Springsteel.cartesian_to_cylindrical(-5.0, 0.0)
            @test r_nx ≈ 5.0 atol=1e-14
            @test λ_nx ≈ π atol=1e-14

            # Origin (r=0): lambda undefined but should not error
            r0, λ0 = Springsteel.cartesian_to_cylindrical(0.0, 0.0)
            @test r0 ≈ 0.0 atol=1e-14

            # Multiple roundtrips at various angles
            for angle in [0.0, π/6, π/3, π/2, π, 3π/2, 2π - 0.01]
                R = 10.0
                xr = R * cos(angle)
                yr = R * sin(angle)
                rr, λr = Springsteel.cartesian_to_cylindrical(xr, yr)
                xb, yb = Springsteel.cylindrical_to_cartesian(rr, λr)
                @test xb ≈ xr atol=1e-12
                @test yb ≈ yr atol=1e-12
            end
        end

        @testset "Cart <-> Cyl 3D" begin
            x, y, z = 3.0, 4.0, 7.0
            r, λ, z_out = Springsteel.cartesian_to_cylindrical_3d(x, y, z)
            @test r ≈ 5.0 atol=1e-14
            @test z_out ≈ z atol=1e-14
            x2, y2, z2 = Springsteel.cylindrical_to_cartesian_3d(r, λ, z_out)
            @test x2 ≈ x atol=1e-14
            @test y2 ≈ y atol=1e-14
            @test z2 ≈ z atol=1e-14

            # z should pass through unchanged
            for zv in [-100.0, 0.0, 42.0]
                _, _, zr = Springsteel.cartesian_to_cylindrical_3d(1.0, 0.0, zv)
                @test zr ≈ zv atol=1e-14
            end
        end

        @testset "Cart <-> Sph 3D" begin
            # Basic roundtrip
            x, y, z = 1.0, 2.0, 3.0
            rho, θ, φ = Springsteel.cartesian_to_spherical(x, y, z)
            @test rho ≈ sqrt(x^2 + y^2 + z^2) atol=1e-14
            @test θ >= 0.0
            @test θ <= π
            @test φ >= 0.0
            @test φ < 2π
            x2, y2, z2 = Springsteel.spherical_to_cartesian(rho, θ, φ)
            @test x2 ≈ x atol=1e-13
            @test y2 ≈ y atol=1e-13
            @test z2 ≈ z atol=1e-13

            # Pole cases: z-axis → theta=0
            rho_z, θ_z, _ = Springsteel.cartesian_to_spherical(0.0, 0.0, 5.0)
            @test rho_z ≈ 5.0 atol=1e-14
            @test θ_z ≈ 0.0 atol=1e-14

            # Negative z-axis → theta=pi
            rho_nz, θ_nz, _ = Springsteel.cartesian_to_spherical(0.0, 0.0, -5.0)
            @test rho_nz ≈ 5.0 atol=1e-14
            @test θ_nz ≈ π atol=1e-14

            # Origin
            rho0, _, _ = Springsteel.cartesian_to_spherical(0.0, 0.0, 0.0)
            @test rho0 ≈ 0.0 atol=1e-14

            # Equatorial plane roundtrip (theta = pi/2)
            for φ_test in [0.0, π/4, π, 3π/2]
                R = 8.0
                xt = R * sin(π/2) * cos(φ_test)
                yt = R * sin(π/2) * sin(φ_test)
                zt = R * cos(π/2)
                rr, tr, pr = Springsteel.cartesian_to_spherical(xt, yt, zt)
                xb, yb, zb = Springsteel.spherical_to_cartesian(rr, tr, pr)
                @test xb ≈ xt atol=1e-12
                @test yb ≈ yt atol=1e-12
                @test zb ≈ zt atol=1e-12
            end
        end

        @testset "Cyl <-> Sph 3D" begin
            # Cylindrical (r_cyl, lambda, z) -> Spherical (rho, theta, phi)
            r_cyl, λ_cyl, z_cyl = 3.0, π/4, 4.0
            rho, θ, φ = Springsteel.cylindrical_to_spherical(r_cyl, λ_cyl, z_cyl)
            @test rho ≈ sqrt(r_cyl^2 + z_cyl^2) atol=1e-14
            @test φ ≈ λ_cyl atol=1e-14  # azimuth should be preserved
            r2, λ2, z2 = Springsteel.spherical_to_cylindrical(rho, θ, φ)
            @test r2 ≈ r_cyl atol=1e-13
            @test λ2 ≈ λ_cyl atol=1e-13
            @test z2 ≈ z_cyl atol=1e-13

            # On the z-axis: r_cyl=0
            rho_z, θ_z, _ = Springsteel.cylindrical_to_spherical(0.0, 0.0, 10.0)
            @test rho_z ≈ 10.0 atol=1e-14
            @test θ_z ≈ 0.0 atol=1e-14

            # In the equatorial plane: z=0
            rho_eq, θ_eq, φ_eq = Springsteel.cylindrical_to_spherical(5.0, π/3, 0.0)
            @test rho_eq ≈ 5.0 atol=1e-14
            @test θ_eq ≈ π/2 atol=1e-14
            @test φ_eq ≈ π/3 atol=1e-14
        end

        @testset "Lat/lon helpers" begin
            # Equator: lat=0, lon=0 → theta=pi/2, phi=0
            θ_eq, φ_eq = Springsteel.latlon_to_spherical(0.0, 0.0)
            @test θ_eq ≈ π/2 atol=1e-14
            @test φ_eq ≈ 0.0 atol=1e-14

            # North pole: lat=90 → theta=0
            θ_np, _ = Springsteel.latlon_to_spherical(0.0, 90.0)
            @test θ_np ≈ 0.0 atol=1e-14

            # South pole: lat=-90 → theta=pi
            θ_sp, _ = Springsteel.latlon_to_spherical(0.0, -90.0)
            @test θ_sp ≈ π atol=1e-14

            # Date line: lon=180 → phi=pi
            _, φ_dl = Springsteel.latlon_to_spherical(180.0, 0.0)
            @test φ_dl ≈ π atol=1e-14

            # Negative longitude: lon=-90 → phi=3pi/2 (wraps to [0,2pi))
            _, φ_neg = Springsteel.latlon_to_spherical(-90.0, 0.0)
            @test φ_neg ≈ 3π/2 atol=1e-14
            @test φ_neg >= 0.0
            @test φ_neg < 2π

            # Roundtrip lat/lon → spherical → lat/lon
            for (lon, lat) in [(90.0, 45.0), (300.0, -30.0), (179.9, 0.0), (0.0, 89.0)]
                θ_rt, φ_rt = Springsteel.latlon_to_spherical(lon, lat)
                lon2, lat2 = Springsteel.spherical_to_latlon(θ_rt, φ_rt)
                @test lat2 ≈ lat atol=1e-10
                @test lon2 ≈ lon atol=1e-10
            end
        end

    end  # "Coordinate mappings"

    # ════════════════════════════════════════════════════════════════════════
    # Layer 3: Unstructured point evaluation
    # ════════════════════════════════════════════════════════════════════════

    @testset "evaluate_unstructured" begin

        @testset "R grid" begin
            # Create R grid with f(x) = sin(2pi*x/L)
            L = 5.0
            gp = SpringsteelGridParameters(
                geometry  = "R",
                iMin      = 0.0,
                iMax      = L,
                num_cells = 10,
                mubar     = 3,
                quadrature = :gauss,
                BCL       = Dict("u" => CubicBSpline.R0),
                BCR       = Dict("u" => CubicBSpline.R0),
                vars      = Dict("u" => 1),
            )
            grid = createGrid(gp)
            pts = getGridpoints(grid)
            grid.physical[:, 1, 1] .= sin.(2π .* pts ./ L)
            spectralTransform!(grid)

            # Evaluate at regular grid points using both methods
            reg_pts = getRegularGridpoints(grid)
            reg_phys = regularGridTransform(grid, reg_pts)

            # evaluate_unstructured takes an (N, ndim) matrix of points
            pts_mat = reshape(reg_pts, :, 1)
            result = Springsteel.evaluate_unstructured(grid, pts_mat)

            # Compare function values (slot 1)
            @test size(result, 1) == length(reg_pts)
            @test result[:, 1] ≈ reg_phys[:, 1, 1] atol=1e-10
        end

        @testset "RL grid" begin
            # f(r, λ) = r * cos(λ) — this is x in Cartesian coordinates
            gp = SpringsteelGridParameters(
                geometry = "RL",
                iMin = 5.0, iMax = 50.0,
                num_cells = 8,
                patchOffsetL = 0,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0))
            grid = createGrid(gp)

            # Set physical values: f(r,λ) = r*cos(λ)
            mish_pts = getGridpoints(grid)
            for i in 1:size(mish_pts, 1)
                r_val = mish_pts[i, 1]
                λ_val = mish_pts[i, 2]
                grid.physical[i, 1, 1] = r_val * cos(λ_val)
            end
            spectralTransform!(grid)

            # Get regular grid points and evaluate via regularGridTransform
            reg_pts = getRegularGridpoints(grid)
            reg_phys = regularGridTransform(grid, reg_pts)

            # Now evaluate at the same points via evaluate_unstructured
            result = Springsteel.evaluate_unstructured(grid, reg_pts)

            # Compare function values
            @test size(result, 1) == size(reg_pts, 1)
            @test result[:, 1] ≈ reg_phys[:, 1, 1] atol=1e-8
        end

        @testset "RR grid" begin
            # f(x, y) = sin(pi*x/Lx) * sin(pi*y/Ly)
            Lx, Ly = 4.0, 4.0
            gp = SpringsteelGridParameters(
                geometry  = "RR",
                iMin      = 0.0, iMax = Lx,
                num_cells = 6,
                mubar     = 3,
                jMin      = 0.0, jMax = Ly, jDim = 18,
                vars      = Dict("u" => 1),
                BCL       = Dict("u" => CubicBSpline.R0),
                BCR       = Dict("u" => CubicBSpline.R0),
                BCU       = Dict("u" => CubicBSpline.R0),
                BCD       = Dict("u" => CubicBSpline.R0))
            grid = createGrid(gp)

            mish_pts = getGridpoints(grid)
            for i in 1:size(mish_pts, 1)
                x_val = mish_pts[i, 1]
                y_val = mish_pts[i, 2]
                grid.physical[i, 1, 1] = sin(π * x_val / Lx) * sin(π * y_val / Ly)
            end
            spectralTransform!(grid)

            # Get regular grid points
            reg_pts = getRegularGridpoints(grid)
            reg_phys = regularGridTransform(grid, reg_pts)

            # evaluate_unstructured
            result = Springsteel.evaluate_unstructured(grid, reg_pts)

            @test size(result, 1) == size(reg_pts, 1)
            @test result[:, 1] ≈ reg_phys[:, 1, 1] atol=1e-8
        end

        @testset "RZ grid" begin
            # f(r, z) = r * z (bilinear, well-representable)
            gp = SpringsteelGridParameters(
                geometry  = "RZ",
                iMin      = 1.0, iMax = 5.0,
                num_cells = 6,
                mubar     = 3,
                kMin      = 0.0, kMax = 10.0, kDim = 12,
                vars      = Dict("u" => 1),
                BCL       = Dict("u" => CubicBSpline.R0),
                BCR       = Dict("u" => CubicBSpline.R0),
                BCB       = Dict("u" => Chebyshev.R0),
                BCT       = Dict("u" => Chebyshev.R0))
            grid = createGrid(gp)

            mish_pts = getGridpoints(grid)
            for i in 1:size(mish_pts, 1)
                r_val = mish_pts[i, 1]
                z_val = mish_pts[i, 2]
                grid.physical[i, 1, 1] = r_val * z_val
            end
            spectralTransform!(grid)

            # Compare
            reg_pts = getRegularGridpoints(grid)
            reg_phys = regularGridTransform(grid, reg_pts)

            result = Springsteel.evaluate_unstructured(grid, reg_pts)

            @test size(result, 1) == size(reg_pts, 1)
            @test result[:, 1] ≈ reg_phys[:, 1, 1] atol=1e-8
        end

        @testset "OOB handling" begin
            L = 4.0
            gp = SpringsteelGridParameters(
                geometry  = "R",
                iMin      = 0.0,
                iMax      = L,
                num_cells = 8,
                mubar     = 3,
                BCL       = Dict("u" => CubicBSpline.R0),
                BCR       = Dict("u" => CubicBSpline.R0),
                vars      = Dict("u" => 1),
            )
            grid = createGrid(gp)
            pts = getGridpoints(grid)
            grid.physical[:, 1, 1] .= ones(length(pts))
            spectralTransform!(grid)

            # Point outside domain → NaN by default
            oob_pts = reshape([-1.0, 2.0, 5.0], :, 1)
            result = Springsteel.evaluate_unstructured(grid, oob_pts)
            @test isnan(result[1, 1])   # -1.0 is out of bounds
            @test !isnan(result[2, 1])  # 2.0 is in bounds
            @test isnan(result[3, 1])   # 5.0 is out of bounds

            # :error mode → DomainError
            @test_throws DomainError Springsteel.evaluate_unstructured(
                grid, oob_pts; out_of_bounds=:error)

            # Numeric fill value
            result_fill = Springsteel.evaluate_unstructured(
                grid, oob_pts; out_of_bounds=-999.0)
            @test result_fill[1, 1] ≈ -999.0 atol=1e-14
            @test result_fill[3, 1] ≈ -999.0 atol=1e-14
            @test !isnan(result_fill[2, 1])
        end

        @testset "RL axisymmetric" begin
            # Axisymmetric function f(r) = sin(pi*r/rMax) — independent of λ
            rMin, rMax = 0.0, 40.0
            gp = SpringsteelGridParameters(
                geometry = "RL",
                iMin = rMin, iMax = rMax,
                num_cells = 10,
                patchOffsetL = 0,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0))
            grid = createGrid(gp)

            mish_pts = getGridpoints(grid)
            for i in 1:size(mish_pts, 1)
                r_val = mish_pts[i, 1]
                grid.physical[i, 1, 1] = sin(π * r_val / rMax)
            end
            spectralTransform!(grid)

            # Evaluate at a few known (r, λ) points
            test_pts = Float64[
                10.0  0.0;
                15.0  π/4;
                20.0  π/2;
                25.0  π;
                30.0  3π/2;
                 5.0  0.3;
            ]
            result = Springsteel.evaluate_unstructured(grid, test_pts)
            @test size(result) == (6, 1)
            for i in 1:size(test_pts, 1)
                r_val = test_pts[i, 1]
                expected = sin(π * r_val / rMax)
                @test result[i, 1] ≈ expected atol=0.05
            end
        end

        @testset "RLZ axisymmetric" begin
            # f(r, λ, z) = sin(pi*r/rMax) — independent of λ and z
            rMin, rMax = 0.0, 30.0
            zMin, zMax = 0.0, 10.0
            gp = SpringsteelGridParameters(
                geometry = "RLZ",
                iMin = rMin, iMax = rMax,
                num_cells = 8,
                patchOffsetL = 0,
                kMin = zMin, kMax = zMax, kDim = 10,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0),
                BCB = Dict("u" => Chebyshev.R0),
                BCT = Dict("u" => Chebyshev.R0))
            grid = createGrid(gp)

            mish_pts = getGridpoints(grid)
            for i in 1:size(mish_pts, 1)
                r_val = mish_pts[i, 1]
                grid.physical[i, 1, 1] = sin(π * r_val / rMax)
            end
            spectralTransform!(grid)

            # Evaluate at a few known (r, λ, z) points
            test_pts = Float64[
                 5.0  0.0   5.0;
                10.0  π/4   2.0;
                15.0  π/2   7.0;
                20.0  π     4.0;
                25.0  3π/2  8.0;
            ]
            result = Springsteel.evaluate_unstructured(grid, test_pts)
            @test size(result) == (5, 1)
            for i in 1:size(test_pts, 1)
                r_val = test_pts[i, 1]
                expected = sin(π * r_val / rMax)
                @test result[i, 1] ≈ expected atol=0.05
            end
        end

        @testset "RLR axisymmetric" begin
            rMin, rMax = 0.0, 30.0
            zMin, zMax = 0.0, 10.0
            gp = SpringsteelGridParameters(
                geometry = "RLR",
                iMin = rMin, iMax = rMax, num_cells = 6,
                patchOffsetL = 0,
                kMin = zMin, kMax = zMax, kDim = 12,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0),
                BCB = Dict("u" => CubicBSpline.R0),
                BCT = Dict("u" => CubicBSpline.R0))
            grid = createGrid(gp)

            mish_pts = getGridpoints(grid)
            for i in 1:size(mish_pts, 1)
                r_val = mish_pts[i, 1]; z_val = mish_pts[i, 3]
                grid.physical[i, 1, 1] = sin(π * r_val / rMax) * (z_val / zMax)
            end
            spectralTransform!(grid)

            test_pts = Float64[
                 5.0  0.0   2.0;
                10.0  π/4   5.0;
                15.0  π/2   7.0;
                25.0  π     8.0;
            ]
            result = Springsteel.evaluate_unstructured(grid, test_pts)
            @test size(result) == (4, 1)
            for i in 1:size(test_pts, 1)
                r_val = test_pts[i, 1]; z_val = test_pts[i, 3]
                expected = sin(π * r_val / rMax) * (z_val / zMax)
                @test result[i, 1] ≈ expected atol=0.1
            end

            # OOB :nan and numeric fill paths (with at least one in-bounds
            # point, since the eval helper short-circuits when all points
            # are OOB)
            mixed_pts = Float64[10.0 0.0 5.0; 100.0 0.0 5.0]
            r_nan = Springsteel.evaluate_unstructured(grid, mixed_pts)
            @test !isnan(r_nan[1, 1])
            @test isnan(r_nan[2, 1])
            r_fill = Springsteel.evaluate_unstructured(grid, mixed_pts; out_of_bounds=99.0)
            @test r_fill[2, 1] == 99.0
        end

        @testset "RLR asymmetric (halfcomplex sine sign)" begin
            # The FFTW halfcomplex "imag" slots carry the NEGATIVE sine sum; a
            # `+ sin` synthesis silently mirror-images every odd-in-λ component
            # (the latent bug fixed in _eval_unstructured_rl/_rlz). An
            # axisymmetric field cannot see it — this one can.
            rMin, rMax = 0.0, 30.0
            zMin, zMax = 0.0, 10.0
            gp = SpringsteelGridParameters(
                geometry = "RLR",
                iMin = rMin, iMax = rMax, num_cells = 6,
                patchOffsetL = 0,
                kMin = zMin, kMax = zMax, kDim = 12,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0),
                BCB = Dict("u" => CubicBSpline.R0),
                BCT = Dict("u" => CubicBSpline.R0))
            grid = createGrid(gp)
            f(r, λ, z) = (0.2 * r + 0.1 * r * cos(λ) + 0.5 * r * sin(λ)) * (1.0 + z / zMax)
            mish_pts = getGridpoints(grid)
            for i in 1:size(mish_pts, 1)
                grid.physical[i, 1, 1] = f(mish_pts[i, 1], mish_pts[i, 2], mish_pts[i, 3])
            end
            spectralTransform!(grid)

            test_pts = Float64[
                10.0  π/3   2.0;
                15.0  1.0   5.0;
                20.0  4.0   7.5;
                25.0  5.5   9.0;
            ]
            result = Springsteel.evaluate_unstructured(grid, test_pts)
            for i in 1:size(test_pts, 1)
                expected = f(test_pts[i, 1], test_pts[i, 2], test_pts[i, 3])
                @test result[i, 1] ≈ expected atol=0.1
            end
        end

        @testset "SLR axisymmetric" begin
            zMin, zMax = 0.0, 10.0
            gp = SpringsteelGridParameters(
                geometry = "SLR",
                iMin = 0.0, iMax = π, num_cells = 6,
                patchOffsetL = 0,
                kMin = zMin, kMax = zMax, kDim = 12,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0),
                BCB = Dict("u" => CubicBSpline.R0),
                BCT = Dict("u" => CubicBSpline.R0))
            grid = createGrid(gp)

            mish_pts = getGridpoints(grid)
            for i in 1:size(mish_pts, 1)
                θ_val = mish_pts[i, 1]; z_val = mish_pts[i, 3]
                grid.physical[i, 1, 1] = sin(θ_val) * (z_val / zMax)
            end
            spectralTransform!(grid)

            test_pts = Float64[
                 π/3   0.0   3.0;
                 π/2   π/4   5.0;
                 2π/3  π/2   7.0;
            ]
            result = Springsteel.evaluate_unstructured(grid, test_pts)
            @test size(result) == (3, 1)
            for i in 1:size(test_pts, 1)
                θ_val = test_pts[i, 1]; z_val = test_pts[i, 3]
                expected = sin(θ_val) * (z_val / zMax)
                @test result[i, 1] ≈ expected atol=0.1
            end
        end

        @testset "allocation does not scale with npts" begin
            # Regression guard: the Cartesian spline/Chebyshev unstructured paths
            # used to allocate per output point (j_coeffs/k_coeffs/ibuf inside the
            # point loop), so allocation COUNT grew ~linearly with npts. After
            # hoisting the i-direction SAtransform + batched eval out of the loop,
            # the count is a small constant independent of npts. We assert the
            # 10×-larger point set does not add per-point allocations.

            # Function barrier so @allocations measures the call, not global boxing.
            eval_allocs(g, pts) = (Springsteel.evaluate_unstructured(g, pts);  # warmup
                                   @allocations Springsteel.evaluate_unstructured(g, pts))

            # RR grid (2D i,j spline)
            gp_rr = SpringsteelGridParameters(
                geometry = "RR", iMin = 0.0, iMax = 4.0, num_cells = 6, mubar = 3,
                jMin = 0.0, jMax = 4.0, jDim = 18, vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0), BCR = Dict("u" => CubicBSpline.R0),
                BCU = Dict("u" => CubicBSpline.R0), BCD = Dict("u" => CubicBSpline.R0))
            grr = createGrid(gp_rr)
            mp = getGridpoints(grr)
            grr.physical[:, 1, 1] .= sin.(π .* mp[:, 1] ./ 4) .* sin.(π .* mp[:, 2] ./ 4)
            spectralTransform!(grr)

            # RZ grid (2D i,k spline×Chebyshev)
            gp_rz = SpringsteelGridParameters(
                geometry = "RZ", iMin = 1.0, iMax = 5.0, num_cells = 6, mubar = 3,
                kMin = 0.0, kMax = 10.0, kDim = 12, vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0), BCR = Dict("u" => CubicBSpline.R0),
                BCB = Dict("u" => Chebyshev.R0), BCT = Dict("u" => Chebyshev.R0))
            grz = createGrid(gp_rz)
            mp = getGridpoints(grz)
            grz.physical[:, 1, 1] .= mp[:, 1] .* mp[:, 2]
            spectralTransform!(grz)

            # RiRk grid (2D i,k spline×spline — shares _eval_unstructured_2d_ik
            # with RZ but exercises the spline-k branch of _eval_single_kdim)
            gp_rirk = SpringsteelGridParameters(
                geometry = "RiRk", iMin = 1.0, iMax = 5.0, num_cells = 6, mubar = 3,
                kMin = 0.0, kMax = 8.0, kDim = 12, vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0), BCR = Dict("u" => CubicBSpline.R0),
                BCB = Dict("u" => CubicBSpline.R0), BCT = Dict("u" => CubicBSpline.R0))
            grirk = createGrid(gp_rirk)
            mp = getGridpoints(grirk)
            grirk.physical[:, 1, 1] .= mp[:, 1] .* mp[:, 2]
            spectralTransform!(grirk)

            # RRR grid (3D spline³)
            gp_rrr = SpringsteelGridParameters(
                geometry = "RRR", iMin = 0.0, iMax = 4.0, num_cells = 6, mubar = 3,
                jMin = 0.0, jMax = 4.0, jDim = 12,
                kMin = 0.0, kMax = 4.0, kDim = 12, vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0), BCR = Dict("u" => CubicBSpline.R0),
                BCU = Dict("u" => CubicBSpline.R0), BCD = Dict("u" => CubicBSpline.R0),
                BCB = Dict("u" => CubicBSpline.R0), BCT = Dict("u" => CubicBSpline.R0))
            grrr = createGrid(gp_rrr)
            mp = getGridpoints(grrr)
            grrr.physical[:, 1, 1] .= sin.(π .* mp[:, 1] ./ 4)
            spectralTransform!(grrr)

            for (g, dom) in ((grr,   ((0.3, 3.7), (0.3, 3.7))),
                             (grz,   ((1.3, 4.7), (0.5, 9.5))),
                             (grirk, ((1.3, 4.7), (0.5, 7.5))),
                             (grrr,  ((0.3, 3.7), (0.3, 3.7), (0.3, 3.7))))
                ndim = length(dom)
                mkpts(n) = hcat((dom[d][1] .+ (dom[d][2] - dom[d][1]) .* rand(n)
                                 for d in 1:ndim)...)
                a_small = eval_allocs(g, mkpts(50))
                a_big   = eval_allocs(g, mkpts(500))
                # Count must not grow per-point with the 10× larger point set.
                # The dispatch wrapper adds a few sub-linear allocations (findall,
                # the pts_ib copy), so allow a small margin; pre-fix the gap was
                # ~450 (one j_coeffs/k_coeffs per output point).
                @test a_big - a_small <= 20
                @test a_big < 100
            end
        end

    end  # "evaluate_unstructured"

    # ════════════════════════════════════════════════════════════════════════
    # RLR / SLR same-geometry interpolation and regular grid output
    # ════════════════════════════════════════════════════════════════════════

    @testset "RLR / SLR interpolation" begin

        @testset "interpolate_to_grid RLR→RLR axisymmetric" begin
            rMin, rMax = 0.0, 30.0
            zMin, zMax = 0.0, 10.0
            gp_src = SpringsteelGridParameters(
                geometry = "RLR",
                iMin = rMin, iMax = rMax, num_cells = 6,
                patchOffsetL = 0,
                kMin = zMin, kMax = zMax, kDim = 12,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0),
                BCB = Dict("u" => CubicBSpline.R0),
                BCT = Dict("u" => CubicBSpline.R0))
            gp_tgt = SpringsteelGridParameters(
                geometry = "RLR",
                iMin = rMin, iMax = rMax, num_cells = 8,
                patchOffsetL = 0,
                kMin = zMin, kMax = zMax, kDim = 15,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0),
                BCB = Dict("u" => CubicBSpline.R0),
                BCT = Dict("u" => CubicBSpline.R0))
            source = createGrid(gp_src)
            target = createGrid(gp_tgt)

            mish_pts = getGridpoints(source)
            for i in 1:size(mish_pts, 1)
                r_val = mish_pts[i, 1]; z_val = mish_pts[i, 3]
                source.physical[i, 1, 1] = sin(π * r_val / rMax) * (z_val / zMax)
            end
            spectralTransform!(source)

            result = interpolate_to_grid(source, target)
            @test size(result, 1) == size(target.physical, 1)

            tgt_pts = getGridpoints(target)
            for i in 1:size(tgt_pts, 1)
                r_val = tgt_pts[i, 1]; z_val = tgt_pts[i, 3]
                expected = sin(π * r_val / rMax) * (z_val / zMax)
                @test result[i, 1] ≈ expected atol=0.1
            end
        end

        @testset "RLR regularGridTransform — axisymmetric f(r,z) = sin(πr/rMax)·z" begin
            rMax = 30.0; zMax = 10.0
            gp = SpringsteelGridParameters(
                geometry = "RLR",
                iMin = 0.0, iMax = rMax, num_cells = 6,
                kMin = 0.0, kMax = zMax, kDim = 12,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0),
                BCB = Dict("u" => CubicBSpline.R0),
                BCT = Dict("u" => CubicBSpline.R0))
            grid = createGrid(gp)

            mish_pts = getGridpoints(grid)
            for i in 1:size(mish_pts, 1)
                r_val = mish_pts[i, 1]; z_val = mish_pts[i, 3]
                grid.physical[i, 1, 1] = sin(π * r_val / rMax) * (z_val / zMax)
            end
            spectralTransform!(grid)

            reg_pts = getRegularGridpoints(grid)
            reg_phys = regularGridTransform(grid, reg_pts)
            @test size(reg_phys, 3) == 7   # 7 derivative slots

            # Sample the 0th-derivative slot
            for i in 1:size(reg_pts, 1)
                r_val = reg_pts[i, 1]; z_val = reg_pts[i, 3]
                expected = sin(π * r_val / rMax) * (z_val / zMax)
                @test reg_phys[i, 1, 1] ≈ expected atol=0.2
            end

            # Matrix-input wrapper variant
            reg_phys2 = regularGridTransform(grid, reg_pts)
            @test size(reg_phys2) == size(reg_phys)
        end

        @testset "SLR regularGridTransform" begin
            zMax = 10.0
            gp = SpringsteelGridParameters(
                geometry = "SLR",
                iMin = 0.0, iMax = π, num_cells = 6,
                kMin = 0.0, kMax = zMax, kDim = 12,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0),
                BCB = Dict("u" => CubicBSpline.R0),
                BCT = Dict("u" => CubicBSpline.R0))
            grid = createGrid(gp)

            mish_pts = getGridpoints(grid)
            for i in 1:size(mish_pts, 1)
                θ_val = mish_pts[i, 1]; z_val = mish_pts[i, 3]
                grid.physical[i, 1, 1] = sin(θ_val) * (z_val / zMax)
            end
            spectralTransform!(grid)

            reg_pts = getRegularGridpoints(grid)
            reg_phys = regularGridTransform(grid, reg_pts)
            @test size(reg_phys, 3) == 7

            for i in 1:size(reg_pts, 1)
                θ_val = reg_pts[i, 1]; z_val = reg_pts[i, 3]
                expected = sin(θ_val) * (z_val / zMax)
                @test reg_phys[i, 1, 1] ≈ expected atol=0.2
            end
        end

    end  # "RLR / SLR interpolation"

    # ════════════════════════════════════════════════════════════════════════
    # Layer 3: Cross-geometry interpolation
    # ════════════════════════════════════════════════════════════════════════

    @testset "Cross-geometry interpolation" begin

        @testset "RL -> RR" begin
            # f(r, λ) = r * cos(λ) = x in Cartesian
            # On the RL grid, set f = r*cos(λ), then interpolate to RR grid
            # and check that target values ≈ x (the Cartesian x-coordinate)

            gp_src = SpringsteelGridParameters(
                geometry = "RL",
                iMin = 5.0, iMax = 40.0,
                num_cells = 8,
                patchOffsetL = 0,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0))
            source = createGrid(gp_src)

            mish_pts = getGridpoints(source)
            for i in 1:size(mish_pts, 1)
                r_val = mish_pts[i, 1]
                λ_val = mish_pts[i, 2]
                source.physical[i, 1, 1] = r_val * cos(λ_val)
            end
            spectralTransform!(source)

            # Target: Cartesian RR grid that fits inside the RL annular domain
            # The RL domain is an annulus r in [5, 40], so the RR domain must
            # be inside the circle of radius 40 and outside radius 5
            gp_tgt = SpringsteelGridParameters(
                geometry  = "RR",
                iMin      = -30.0, iMax = 30.0,
                num_cells = 8,
                mubar     = 3,
                jMin      = -30.0, jMax = 30.0, jDim = 24,
                vars      = Dict("u" => 1),
                BCL       = Dict("u" => CubicBSpline.R0),
                BCR       = Dict("u" => CubicBSpline.R0),
                BCU       = Dict("u" => CubicBSpline.R0),
                BCD       = Dict("u" => CubicBSpline.R0))
            target = createGrid(gp_tgt)

            result = interpolate_to_grid(source, target;
                coordinate_map=Springsteel.cartesian_to_cylindrical)

            # Check in-bounds points: result should equal x-coordinate of target
            t_pts = getGridpoints(target)
            for i in 1:size(t_pts, 1)
                x_val = t_pts[i, 1]
                y_val = t_pts[i, 2]
                r_check = sqrt(x_val^2 + y_val^2)
                if r_check >= 5.0 && r_check <= 40.0
                    # f(r, λ) = r*cos(λ) = x → expect result ≈ x
                    @test result[i, 1] ≈ x_val atol=0.5
                end
            end
        end

        @testset "RR -> RL" begin
            # f(x, y) = x^2 + y^2 = r^2 in cylindrical coordinates
            # On the RR grid, set f = x^2 + y^2, then interpolate to RL grid
            # and check that target values ≈ r^2

            Lx, Ly = 30.0, 30.0
            gp_src = SpringsteelGridParameters(
                geometry  = "RR",
                iMin      = -Lx, iMax = Lx,
                num_cells = 10,
                mubar     = 3,
                jMin      = -Ly, jMax = Ly, jDim = 30,
                vars      = Dict("u" => 1),
                BCL       = Dict("u" => CubicBSpline.R0),
                BCR       = Dict("u" => CubicBSpline.R0),
                BCU       = Dict("u" => CubicBSpline.R0),
                BCD       = Dict("u" => CubicBSpline.R0))
            source = createGrid(gp_src)

            mish_pts = getGridpoints(source)
            for i in 1:size(mish_pts, 1)
                x_val = mish_pts[i, 1]
                y_val = mish_pts[i, 2]
                source.physical[i, 1, 1] = x_val^2 + y_val^2
            end
            spectralTransform!(source)

            # Target: RL grid fully inside the RR domain
            gp_tgt = SpringsteelGridParameters(
                geometry = "RL",
                iMin = 2.0, iMax = 25.0,
                num_cells = 6,
                patchOffsetL = 0,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0))
            target = createGrid(gp_tgt)

            result = interpolate_to_grid(source, target;
                coordinate_map=Springsteel.cylindrical_to_cartesian)

            # Check: result should ≈ r^2 at each target grid point
            t_pts = getGridpoints(target)
            for i in 1:size(t_pts, 1)
                r_val = t_pts[i, 1]
                expected = r_val^2
                @test result[i, 1] ≈ expected atol=2.0  # modest tolerance for spectral approx
            end
        end

        @testset "coordinate_map keyword" begin
            # Verify that providing an explicit coordinate_map gives the same
            # result as the default for same-geometry grids that have a known
            # default mapping. Here we test with a simple identity-like wrapper
            # for RR -> RR (which is same-geometry and doesn't need a map).

            Lx = 4.0
            gp = SpringsteelGridParameters(
                geometry  = "RR",
                iMin      = 0.0, iMax = Lx,
                num_cells = 4,
                mubar     = 3,
                jMin      = 0.0, jMax = Lx, jDim = 12,
                vars      = Dict("u" => 1),
                BCL       = Dict("u" => CubicBSpline.R0),
                BCR       = Dict("u" => CubicBSpline.R0),
                BCU       = Dict("u" => CubicBSpline.R0),
                BCD       = Dict("u" => CubicBSpline.R0))
            source = createGrid(gp)

            mish_pts = getGridpoints(source)
            for i in 1:size(mish_pts, 1)
                source.physical[i, 1, 1] = mish_pts[i, 1] + mish_pts[i, 2]
            end
            spectralTransform!(source)

            gp_tgt = SpringsteelGridParameters(
                geometry  = "RR",
                iMin      = 0.5, iMax = Lx - 0.5,
                num_cells = 3,
                mubar     = 3,
                jMin      = 0.5, jMax = Lx - 0.5, jDim = 9,
                vars      = Dict("u" => 1),
                BCL       = Dict("u" => CubicBSpline.R0),
                BCR       = Dict("u" => CubicBSpline.R0),
                BCU       = Dict("u" => CubicBSpline.R0),
                BCD       = Dict("u" => CubicBSpline.R0))
            target = createGrid(gp_tgt)

            # Same-geometry interpolation (no coordinate_map)
            result_default = interpolate_to_grid(source, target)

            # With explicit identity map (x,y) -> (x,y)
            identity_map(x, y) = (x, y)
            result_mapped = interpolate_to_grid(source, target;
                coordinate_map=identity_map)

            @test result_default[:, 1] ≈ result_mapped[:, 1] atol=1e-10
        end

        @testset "missing coordinate_map error" begin
            # Cross-geometry interpolation without coordinate_map should raise
            # an error when the default is not known (e.g. RR -> SL)

            gp_src = SpringsteelGridParameters(
                geometry  = "RR",
                iMin      = -10.0, iMax = 10.0,
                num_cells = 4,
                mubar     = 3,
                jMin      = -10.0, jMax = 10.0, jDim = 12,
                vars      = Dict("u" => 1),
                BCL       = Dict("u" => CubicBSpline.R0),
                BCR       = Dict("u" => CubicBSpline.R0),
                BCU       = Dict("u" => CubicBSpline.R0),
                BCD       = Dict("u" => CubicBSpline.R0))
            source = createGrid(gp_src)

            mish_pts = getGridpoints(source)
            source.physical[:, 1, 1] .= ones(size(mish_pts, 1))
            spectralTransform!(source)

            # SL grid (spherical) — different geometry from RR
            gp_tgt = SpringsteelGridParameters(
                geometry = "SL",
                iMin     = 5.0, iMax = 15.0,
                num_cells = 3,
                patchOffsetL = 0,
                vars     = Dict("u" => 1),
                BCL      = Dict("u" => CubicBSpline.R0),
                BCR      = Dict("u" => CubicBSpline.R0))
            target = createGrid(gp_tgt)

            # Without coordinate_map, cross-geometry should fail
            @test_throws ArgumentError interpolate_to_grid(source, target)
        end

        @testset "RL -> RL identity map" begin
            # Same-geometry RL→RL with explicit identity coordinate_map
            # exercises the unstructured path with cross-geometry routing.
            rMin, rMax = 5.0, 35.0
            gp_src = SpringsteelGridParameters(
                geometry = "RL",
                iMin = rMin, iMax = rMax,
                num_cells = 8,
                patchOffsetL = 0,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0))
            source = createGrid(gp_src)

            mish_pts = getGridpoints(source)
            for i in 1:size(mish_pts, 1)
                r_val = mish_pts[i, 1]
                source.physical[i, 1, 1] = sin(π * (r_val - rMin) / (rMax - rMin))
            end
            spectralTransform!(source)

            gp_tgt = SpringsteelGridParameters(
                geometry = "RL",
                iMin = 10.0, iMax = 30.0,
                num_cells = 6,
                patchOffsetL = 0,
                vars = Dict("u" => 1),
                BCL = Dict("u" => CubicBSpline.R0),
                BCR = Dict("u" => CubicBSpline.R0))
            target = createGrid(gp_tgt)

            identity_rl(r, λ) = (r, λ)
            result = interpolate_to_grid(source, target; coordinate_map=identity_rl)

            # Check accuracy against the analytic axisymmetric function
            t_pts = getGridpoints(target)
            for i in 1:size(t_pts, 1)
                r_val = t_pts[i, 1]
                expected = sin(π * (r_val - rMin) / (rMax - rMin))
                @test result[i, 1] ≈ expected atol=0.05
            end
        end

    end  # "Cross-geometry interpolation"

end

# ── Per-point evaluation of the Fourier-azimuth grids (RL, RLZ, RLR and SL, SLZ, SLR) ──────
#
# evaluate_unstructured on these grids sums, at every point, the radial splines of every
# wavenumber slot and vertical stripe (k-major), the azimuthal Fourier series, and the
# vertical column. The values are pinned BITWISE to a direct evaluation written out here
# from the definitions (scalar CubicBSpline.SItransform per slot, cos/sin of k λ, the
# vertical transform of the column), on structured, shuffled, random and repeated-column
# point sets with cell edges and domain boundaries, coupled and capped grids included.
# The per-call allocation is bounded by a few arrays of the point count (the routines used
# to allocate points × stripes × slots of scratch).
@testset "Per-point evaluation of Fourier-azimuth grids" begin
    R0 = CubicBSpline.R0
    function fa_grid(geom; cap = 0, nc = 6, extra...)
        kw = Dict{Symbol,Any}(:geometry => geom, :num_cells => nc, :vars => Dict("u" => 1, "v" => 2),
            :BCL => Dict("default" => R0), :BCR => Dict("default" => R0))
        geom[1] == 'S' ? (kw[:iMin] = 0.1; kw[:iMax] = 3.0) : (kw[:iMin] = 0.0; kw[:iMax] = 10.0)
        cap > 0 && (kw[:max_ring_points] = cap)
        if geom in ("RLR", "SLR")
            kw[:kMin] = 0.0; kw[:kMax] = 2.0; kw[:num_cells_k] = 4
            kw[:BCB] = Dict("default" => R0); kw[:BCT] = Dict("default" => R0)
        elseif geom in ("RLZ", "SLZ")
            kw[:kMin] = 0.0; kw[:kMax] = 2.0; kw[:kDim] = 8
            kw[:BCB] = Dict("default" => Chebyshev.R0); kw[:BCT] = Dict("default" => Chebyshev.R0)
        end
        for (k, v) in extra; kw[k] = v; end
        g = createGrid(SpringsteelGridParameters(; kw...))
        pts = getGridpoints(g)
        for i in axes(pts, 1), v in 1:2
            r, λ = pts[i, 1], pts[i, 2]; z = size(pts, 2) == 3 ? pts[i, 3] : 0.0
            x, y = r * cos(λ), r * sin(λ)
            g.physical[i, v, 1] = exp(-((x - v)^2 + (y + 0.5)^2) / 8) * (1 + 0.3z + 0.1z^2) + 0.1y * v
        end
        spectralTransform!(g); gridTransform!(g)
        return g
    end
    # the definition, one point at a time
    function direct(g, P, sv)
        gp = g.params
        K = gp.iDim + gp.patchOffsetL
        nk = 1 + 2K
        is3d = size(P, 2) == 3
        A = is3d ? Springsteel._get_ahat_cache_rlz(g, sv) : Springsteel._get_ahat_cache_rl(g, sv)
        spp = g.ibasis.data[1, sv].params
        col = is3d ? deepcopy(g.kbasis.data[sv]) : nothing
        nstripe = is3d ? gp.b_kDim : 1
        out = zeros(size(P, 1))
        for n in axes(P, 1)
            r, λ = P[n, 1], P[n, 2]
            for zb in 1:nstripe
                s(c) = CubicBSpline.SItransform(spp, view(A, :, (zb - 1) * nk + c), r, 0)
                val = s(1)
                for k in 1:K
                    val += 2.0 * (s(2k) * cos(k * λ) - s(2k + 1) * sin(k * λ))
                end
                is3d ? (col.b[zb] = val) : (out[n] = val)
            end
            if col isa Chebyshev.Chebyshev1D
                CAtransform!(col); out[n] = Springsteel._cheb_eval_single(col, P[n, 3])
            elseif col !== nothing
                SAtransform!(col); out[n] = CubicBSpline.SItransform(col.params, col.a, P[n, 3], 0)
            end
        end
        return out
    end
    function pointsets(g, rng)
        gp = g.params
        is3d = size(getGridpoints(g), 2) == 3
        a, b = gp.iMin, gp.iMax
        zlo, zhi = is3d ? (gp.kMin, gp.kMax) : (0.0, 0.0)
        gpts = getGridpoints(g)
        sets = Any[gpts[randperm(rng, size(gpts, 1))[1:min(end, 600)], :]]
        rnd = hcat(a .+ (b - a) .* rand(rng, 300), -π .+ 4π .* rand(rng, 300))
        push!(sets, is3d ? hcat(rnd, zlo .+ (zhi - zlo) .* rand(rng, 300)) : rnd)
        dr = (b - a) / gp.num_cells
        rs = vcat([a + k * dr for k in 0:gp.num_cells], prevfloat(b), nextfloat(a))
        zs = is3d ? [zlo, zhi, nextfloat(zlo), 0.5(zlo + zhi)] : [0.0]
        e = [is3d ? [r, l, z] : [r, l] for r in rs for l in (0.0, -0.0, π, -π, 0.3) for z in zs]
        push!(sets, permutedims(hcat(e...)))
        if is3d     # repeated (r, λ) columns, interleaved, with scattered z
            c = hcat(a .+ (b - a) .* rand(rng, 12), -π .+ 2π .* rand(rng, 12))
            m = vcat([hcat(repeat(c[i:i, :], 9), zlo .+ (zhi - zlo) .* rand(rng, 9)) for i in 1:12]...)
            push!(sets, m[randperm(rng, size(m, 1)), :])
        end
        return sets
    end

    rng = MersenneTwister(1213)
    cases = Any[(g, fa_grid(g)) for g in ("RL", "RLZ", "RLR", "SL", "SLZ", "SLR")]
    for geom in ("RL", "RLZ", "RLR")
        push!(cases, ("$geom capped", fa_grid(geom; cap = 12)))
        push!(cases, ("$geom ring_zeros", fa_grid(geom; wavenumber_cut = Dict("default" => :ring_zeros))))
        mg = createMultiGrid(Dict{Symbol,Any}(:geometry => geom, :topology => :chain,
            :boundaries => [0.0, 4.0, 6.0, 10.0], :cells => 4, :vars => Dict("u" => 1, "v" => 2),
            :BCL => Dict("u" => NaturalBC(), "v" => NaturalBC()),
            :BCR => Dict("u" => NaturalBC(), "v" => NaturalBC()),
            (geom == "RL" ? () : (:kMin => 0.0, :kMax => 2.0))...,
            (geom == "RLR" ? (:num_cells_k => 4,) : geom == "RLZ" ?
                (:kDim => 8, :BCB => Dict("default" => Chebyshev.R0),
                 :BCT => Dict("default" => Chebyshev.R0)) : ())...))
        for p in mg.mpg.patches
            pts = getGridpoints(p)
            for i in axes(pts, 1), v in 1:2
                p.physical[i, v, 1] = exp(-pts[i, 1] / 3) * (1 + 0.5cos(pts[i, 2]) + 0.3sin(2pts[i, 2])) * v
            end
        end
        spectralTransform!(mg); multiGridTransform!(mg)
        push!(cases, ("$geom coupled child", mg.mpg.patches[2]))
    end

    @testset "bitwise the direct evaluation: $name" for (name, g) in cases
        name == "RLR coupled child" && @test Springsteel._has_wavenumber_ahat(g)
        for P in pointsets(g, rng)
            vals = evaluate_unstructured(g, P)
            for (vname, sv) in g.params.vars
                @test isequal(vals[:, sv], direct(g, P, sv))
            end
        end
        # out of range: NaN, the in-range points unchanged
        P = getGridpoints(g)[1:5, :]
        Q = vcat(P, reshape([g.params.iMax + 1.0; 0.4; fill(g.params.kMin, size(P, 2) - 2)], 1, :))
        vq = evaluate_unstructured(g, Q)
        @test all(isnan, vq[end, :])
        @test isequal(vq[1:5, :], evaluate_unstructured(g, P))
    end

    # evaluate_grid_points on RL (the collar primitive of radially nested RL models): value,
    # ∂r, ∂²r, ∂λ, ∂²λ pinned bitwise to one scalar SItransform per slot and derivative order
    @testset "evaluate_grid_points (RL) bitwise the direct evaluation: $name" for
            (name, g) in filter(c -> startswith(c[1], "RL") && !startswith(c[1], "RLZ") &&
                                     !startswith(c[1], "RLR"), cases)
        gp = g.params
        K = gp.iDim + gp.patchOffsetL
        P = vcat(pointsets(g, rng)[2], pointsets(g, rng)[3])
        km = [rand(rng, 0:K) for _ in 1:size(P, 1)]
        for kmax in (nothing, km)
            out = evaluate_grid_points(g, P; kmax = kmax)
            ref = zeros(size(out))
            for v in 1:length(gp.vars)
                A = Springsteel._get_ahat_cache_rl(g, v)
                spp = g.ibasis.data[1, v].params
                for n in axes(P, 1)
                    r, λ = P[n, 1], P[n, 2]
                    s(c, d) = CubicBSpline.SItransform(spp, view(A, :, c), r, d)
                    f, fr, frr, fl, fll = s(1, 0), s(1, 1), s(1, 2), 0.0, 0.0
                    for k in 1:(kmax === nothing ? K : min(K, kmax[n]))
                        ck = cos(k * λ); sk = sin(k * λ)
                        aR0 = s(2k, 0); aI0 = s(2k + 1, 0)
                        f   += 2.0 * (aR0 * ck - aI0 * sk)
                        fr  += 2.0 * (s(2k, 1) * ck - s(2k + 1, 1) * sk)
                        frr += 2.0 * (s(2k, 2) * ck - s(2k + 1, 2) * sk)
                        fl  += 2.0 * k * (-aR0 * sk - aI0 * ck)
                        fll -= 2.0 * k * k * (aR0 * ck - aI0 * sk)
                    end
                    ref[n, v, :] .= (f, fr, frr, fl, fll)
                end
            end
            @test isequal(out, ref)
        end
    end

    @testset "per-call allocation is a few arrays of the point count: $geom" for
            geom in ("RL", "RLZ", "RLR")
        P = getGridpoints(fa_grid(geom))
        evaluate_unstructured(fa_grid(geom), P)                 # compile
        g = fa_grid(geom; nc = 10)
        Q = vcat(P, P)
        bytes = @allocated evaluate_unstructured(g, Q)
        @test bytes <= 40 * 8 * size(Q, 1) + 2^20
    end
end
