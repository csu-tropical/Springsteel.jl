# The RiRk and RRR tile transforms (spectral A-coefficients -> physical on a tile) must be
# BITWISE the v1.3.0 algorithm (kept as test-only reference functions in
# helpers/tile_reference_v130.jl), independent of how the variables are split across
# threads, and allocation-free on the serial path.

include(joinpath(@__DIR__, "helpers", "tile_reference_v130.jl"))

@testset "Tile transforms: bitwise v1.3.0 and chunk-independent" begin
    CB = CubicBSpline
    nmis(x, y) = count(i -> reinterpret(UInt64, x[i]) != reinterpret(UInt64, y[i]), eachindex(x, y))

    allbcs = [CB.R0, CB.R1T0, CB.R1T1, CB.R1T2, CB.R2T10, CB.R2T20, CB.R3, CB.R3X, CB.R1T1X]

    # A smooth multi-scale field per variable, so every coefficient is nonzero.
    function fill_patch!(patch, nv)
        pts = getGridpoints(patch)
        L = [maximum(pts[:, c]) - minimum(pts[:, c]) + 1.0 for c in 1:size(pts, 2)]
        for i in axes(pts, 1), v in 1:nv
            acc = 0.1 * v
            for c in 1:size(pts, 2)
                acc += sin((c + v) * pi * pts[i, c] / L[c] + 0.3 * v) * (1.0 + 0.1 * c)
            end
            patch.physical[i, v, 1] = acc + 1.0e-3 * sin(1.7 * i)
        end
        spectralTransform!(patch)
        return patch
    end

    # Run every tile of the patch through the pipeline; compare the new transform (default
    # chunking, and forced chunkings) bitwise against the v1.3.0 reference.
    function sweep_tiles!(counts, patch, nv, ntiles_list; wall = false)
        B = copy(patch.spectral)
        for ntiles in ntiles_list
            tiles = calcTileSizes(patch, ntiles)
            shared = SharedArray{Float64}(size(B))
            shared[:, :] .= B
            for tile in tiles
                splineTransform!(shared, patch, tile)
                if wall && !isempty(tile.kbasis.wall_du)
                    w = tile.kbasis.wall_du
                    for idx in eachindex(w)
                        w[idx] = 0.01 * sin(0.37 * idx)
                    end
                end
                ref = fill(NaN, size(tile.physical))
                ref_tileTransform_v130!(tile, ref, tile.spectral)
                new = fill(NaN, size(tile.physical))
                tileTransform!(shared, tile, new, tile.spectral)
                counts[:nel] += length(ref)
                counts[:bad] += nmis(new, ref)
                for nch in unique((1, 2, 3, nv, nv + 2))
                    alt = fill(NaN, size(tile.physical))
                    Springsteel._tileTransform_chunked!(tile, alt, tile.spectral, nch)
                    counts[:chunkbad] += nmis(alt, ref)
                end
                counts[:ntile] += 1
            end
        end
        return counts
    end

    @testset "RiRk" begin
        counts = Dict(:nel => 0, :bad => 0, :chunkbad => 0, :ntile => 0)
        ipairs = [(CB.PERIODIC, CB.PERIODIC), (CB.R0, CB.R0), (CB.R1T0, CB.R1T1),
                  (CB.R1T2, CB.R2T10), (CB.R2T20, CB.R3), (CB.R3X, CB.R1T1X)]
        for (ip, (BCL, BCR)) in enumerate(ipairs), (nci, nck) in ((9, 3), (12, 7)), nv in (1, 4, 9)
            names = ["q$v" for v in 1:nv]
            vars = Dict(names[v] => v for v in 1:nv)
            # rotate every k-BC through the variables, both ends
            BCB = Dict{String,Any}(names[v] => allbcs[mod1(v + ip, length(allbcs))] for v in 1:nv)
            BCT = Dict{String,Any}(names[v] => allbcs[mod1(2v + ip + 3, length(allbcs))] for v in 1:nv)
            # variable 1 carries a k positivity bound (the bounded value-pass solve), which
            # is defined for R0/R1T1 ends only
            BCB[names[1]] = CB.R0; BCT[names[1]] = CB.R1T1
            pos = Dict(names[1] => Dict(:k => 0.0))
            gp = SpringsteelGridParameters(geometry = "RiRk", num_cells = nci,
                iMin = 0.0, iMax = 90.0, kMin = 0.0, kMax = 12.0, num_cells_k = nck,
                vars = vars, BCL = Dict("default" => BCL), BCR = Dict("default" => BCR),
                BCB = BCB, BCT = BCT, positivity = pos)
            patch = fill_patch!(createGrid(gp), nv)
            sweep_tiles!(counts, patch, nv, (1, 2, 3); wall = true)
        end
        @test counts[:ntile] > 100
        @test counts[:bad] == 0
        @test counts[:chunkbad] == 0
    end

    @testset "RRR" begin
        counts = Dict(:nel => 0, :bad => 0, :chunkbad => 0, :ntile => 0)
        combos = [(CB.R0, CB.R0, CB.R0), (CB.R1T0, CB.R1T1, CB.R2T10),
                  (CB.R1T2, CB.R2T20, CB.R3), (CB.R3, CB.R3X, CB.R1T0)]
        for (ic, (b1, b2, b3)) in enumerate(combos), (nc, ncj, nck) in ((6, 3, 4), (8, 4, 3)), nv in (1, 3)
            names = ["q$v" for v in 1:nv]
            vars = Dict(names[v] => v for v in 1:nv)
            bc(o) = Dict{String,Any}(names[v] => allbcs[mod1(v + o + ic, length(allbcs) - 1)] for v in 1:nv)
            gp = SpringsteelGridParameters(geometry = "RRR", num_cells = nc,
                iMin = 0.0, iMax = 60.0, jMin = 0.0, jMax = 40.0, num_cells_j = ncj,
                kMin = 0.0, kMax = 10.0, num_cells_k = nck, vars = vars,
                BCL = Dict{String,Any}(names[v] => b1 for v in 1:nv), BCR = bc(1),
                BCU = Dict{String,Any}(names[v] => b2 for v in 1:nv), BCD = bc(3),
                BCB = Dict{String,Any}(names[v] => b3 for v in 1:nv), BCT = bc(5))
            patch = fill_patch!(createGrid(gp), nv)
            sweep_tiles!(counts, patch, nv, (1, 2))
        end
        @test counts[:ntile] > 20
        @test counts[:bad] == 0
        @test counts[:chunkbad] == 0
    end

    @testset "RLR" begin
        # The rings jbasis.data[r, z_b] are shared by all variables, so the threaded
        # transform works on per-chunk copies of their buffers; the FFT plans are the
        # rings' own. That reproduces v1.3.0 only if an HC2R execute leaves its input
        # unchanged (FFTW's default for hc2r is DESTROY_INPUT): pin it for the ring sizes.
        FO = Springsteel.Fourier
        nalter = 0
        for n in 8:4:400
            ring = FO.Fourier1D(FO.FourierParameters(ymin = 0.0, yDim = n, kmax = n ÷ 4 - 1,
                                                     bDim = 2 * (n ÷ 4 - 1) + 1))
            x = [sin(1.3i) + 0.1 for i in 1:n]; x0 = copy(x)
            CB.LinearAlgebra.mul!(zeros(n), ring.ifftPlan, x)
            nalter += x != x0
        end
        @test nalter == 0

        counts = Dict(:nel => 0, :bad => 0, :chunkbad => 0, :ntile => 0)
        rbcs = [(CB.R1T0, CB.R1T1), (CB.R1T1, CB.R0), (CB.R0, CB.R3X), (CB.R1T0, CB.R2T10)]
        for (ib, (BCL, BCR)) in enumerate(rbcs), (nc, off) in ((6, 0), (7, 6)),
                kmax in (-1, 2), nv in (1, 3)
            names = ["q$v" for v in 1:nv]
            vars = Dict(names[v] => v for v in 1:nv)
            kbc(o) = Dict{String,Any}(names[v] => allbcs[mod1(v + o + ib, length(allbcs))] for v in 1:nv)
            gp = SpringsteelGridParameters(geometry = "RLR", num_cells = nc,
                iMin = 0.0, iMax = 40.0, kMin = 0.0, kMax = 10.0, num_cells_k = 3,
                vars = vars, patchOffsetL = off,
                max_wavenumber = Dict("default" => kmax),
                BCL = Dict("default" => BCL), BCR = Dict("default" => BCR),
                BCB = kbc(0), BCT = kbc(4))
            patch = fill_patch!(createGrid(gp), nv)
            sweep_tiles!(counts, patch, nv, (1, 2))
        end
        @test counts[:ntile] > 40
        @test counts[:bad] == 0
        @test counts[:chunkbad] == 0
    end

    @testset "allocation-free serial path; nested threading" begin
        CB = CubicBSpline
        mk(geom) = geom == "RLR" ?
            SpringsteelGridParameters(geometry = "RLR", num_cells = 6, iMin = 0.0, iMax = 40.0,
                kMin = 0.0, kMax = 10.0, num_cells_k = 3, vars = Dict("a" => 1, "b" => 2, "c" => 3),
                BCL = Dict("default" => CB.R1T0), BCR = Dict("default" => CB.R0),
                BCB = Dict("default" => CB.R1T0), BCT = Dict("default" => CB.R0)) :
                   geom == "RiRk" ?
            SpringsteelGridParameters(geometry = "RiRk", num_cells = 10, iMin = 0.0, iMax = 90.0,
                kMin = 0.0, kMax = 12.0, num_cells_k = 6, vars = Dict("a" => 1, "b" => 2, "c" => 3),
                BCL = Dict("default" => CB.PERIODIC), BCR = Dict("default" => CB.PERIODIC),
                BCB = Dict("default" => CB.R1T1X), BCT = Dict("default" => CB.R1T0)) :
            SpringsteelGridParameters(geometry = "RRR", num_cells = 6, iMin = 0.0, iMax = 60.0,
                jMin = 0.0, jMax = 40.0, num_cells_j = 3, kMin = 0.0, kMax = 10.0, num_cells_k = 3,
                vars = Dict("a" => 1, "b" => 2, "c" => 3),
                BCL = Dict("default" => CB.R0), BCR = Dict("default" => CB.R1T0),
                BCU = Dict("default" => CB.R1T1), BCD = Dict("default" => CB.R0),
                BCB = Dict("default" => CB.R1T0), BCT = Dict("default" => CB.R0))
        # Measured behind a function barrier: `t1.spectral` evaluated at test (global) scope
        # is a dynamic getproperty that, on Julia 1.10, boxes a heap copy of the whole
        # immutable grid struct (400 B at v1.3.0, 448 B once v1.4.0 added the axis keys).
        # That is the test's own allocation, not the transform's.
        alloc_chunked(t, ph, sp) = @allocated Springsteel._tileTransform_chunked!(t, ph, sp, 1)
        alloc_public(sh, t, ph, sp) = @allocated tileTransform!(sh, t, ph, sp)
        nalloc = 0; nalloc_pub = 0; nbad = 0
        for geom in ("RiRk", "RRR", "RLR")
            patch = fill_patch!(createGrid(mk(geom)), 3)
            shared = SharedArray{Float64}(size(patch.spectral)); shared[:, :] .= patch.spectral
            tiles = calcTileSizes(patch, 2)
            for t in tiles
                splineTransform!(shared, patch, t)
            end
            t1 = tiles[1]
            ph = zeros(size(t1.physical))
            for _ in 1:2
                Springsteel._tileTransform_chunked!(t1, ph, t1.spectral, 1)
                tileTransform!(shared, t1, ph, t1.spectral)
            end
            sp1 = t1.spectral
            alloc_chunked(t1, ph, sp1); alloc_public(shared, t1, ph, sp1)
            nalloc += alloc_chunked(t1, ph, sp1)
            Threads.nthreads() == 1 && (nalloc_pub += alloc_public(shared, t1, ph, sp1))

            # tileTransform! called from inside a threaded loop over tiles must still be
            # correct (nested @threads), and match the serial reference bitwise
            refs = [ref_tileTransform_v130!(t, fill(NaN, size(t.physical)), t.spectral) for t in tiles]
            outs = [fill(NaN, size(t.physical)) for t in tiles]
            Threads.@threads for n in eachindex(tiles)
                tileTransform!(shared, tiles[n], outs[n], tiles[n].spectral)
            end
            nbad += sum(nmis(outs[n], refs[n]) for n in eachindex(tiles))
        end
        @test nalloc == 0
        @test nalloc_pub == 0
        @test nbad == 0
    end
end
