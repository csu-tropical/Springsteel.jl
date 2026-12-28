# The tiles of an SL, SLZ or SLR patch sit on the patch's own rings.
#
# A spherical ring has 4 round(sin(θ) N) points, N the patch's number of latitudes. A tile took N
# from its own outermost latitude and counted its rings from 1, so every tile but the last had
# fewer points per ring than the patch, fewer wavenumbers, and every tile but the first had
# another azimuthal offset: the tiles did not sum to the patch's spectral coefficients.

using Springsteel
using Test
using SharedArrays

@testset "tiles of a spherical patch" begin
    grid(geom, a, b, nc; kw...) = createGrid(SpringsteelGridParameters(; geometry = geom,
        iMin = a, iMax = b, num_cells = nc, vars = Dict("u" => 1, "w" => 2),
        BCL = Dict("default" => CubicBSpline.R0), BCR = Dict("default" => CubicBSpline.R0),
        (geom == "SLZ" ? (kMin = 0.0, kMax = 1.0, kDim = 6) :
         geom == "SLR" ? (kMin = 0.0, kMax = 1.0, num_cells_k = 3) : (;))..., kw...))
    # wavenumbers up to the largest the patch carries, strongest where its rings carry them
    function fill!(g)
        pts = getGridpoints(g)
        for i in 1:size(pts, 1)
            t, l = pts[i, 1], pts[i, 2]
            z = size(pts, 2) > 2 ? 1 + pts[i, 3] : 1.0
            g.physical[i, 1, 1] = (cos(t) + sin(t)^8 * cos(8l) + sin(t)^3 * sin(3l)) * z
            g.physical[i, 2, 1] = sin(t)^20 * sin(20l + 0.3) * z
        end
        return spectralTransform!(g)
    end

    # With 45 cells of one point there is a latitude at 5π/6, where sin(θ) N is a half up to the last
    # bit of θ: a tile that rounds for itself has another ring there than the patch
    @testset "$geom [$a, $b] $nc cells, $nt tiles" for geom in ("SL", "SLZ", "SLR"),
            (a, b, nc, kw) in ((0.0, Float64(π), 12, (;)), (0.0, Float64(π), 9, (;)),
                               (0.4, 1.3, 11, (;)), (0.0, Float64(π), 12, (max_wavenumber = Dict("default" => 9),)),
                               (0.0, 1.5, 9, (patchOffsetL = 12,)), (0.0, Float64(π), 45, (mubar = 1,))),
            nt in 1:3
        patch = grid(geom, a, b, nc; kw...)
        tiles = calcTileSizes(patch, nt)
        rings = reduce(vcat, [t.jbasis.data for t in tiles])
        @test size(rings) == size(patch.jbasis.data)
        @test all(r.params == p.params for (r, p) in zip(rings, patch.jbasis.data))
        # the tie does occur: the tile's own rounding gives another grid
        nc == 45 && nt == 3 && @test any(size(createGrid(t.params).physical) != size(t.physical) for t in tiles)
        @test sum(t.params.jDim for t in tiles) == patch.params.jDim
        @test sum(t.params.b_jDim for t in tiles) == patch.params.b_jDim
        pts = reduce(vcat, getGridpoints.(tiles))
        @test size(pts) == size(getGridpoints(patch))
        @test pts ≈ getGridpoints(patch) atol = 1e-13
        for t in tiles
            @test size(t.physical, 1) == size(getGridpoints(t), 1)
        end

        fill!(patch)
        summed = zero(patch.spectral)
        keep = copy(patch.spectral)
        patch.spectral .= 0.0
        for t in tiles
            fill!(t)
            sumSpectralTile!(patch, t)
        end
        summed .= patch.spectral
        @test summed ≈ keep atol = 1e-12
        patch.spectral .= keep

        # the distributed inverse gives each tile the patch's own values at its points
        gridTransform!(patch)
        shared = SharedArray{Float64}(size(patch.spectral))
        shared .= patch.spectral
        splineTransform!(shared, patch)
        parts = map(tiles) do t
            phys = zeros(size(t.physical))
            a_tile = zeros(size(t.spectral))
            splineTransform!(shared, patch, t)
            tileTransform!(shared, t, phys, t.spectral)
            phys
        end
        @test reduce(vcat, parts) ≈ patch.physical rtol = 1e-10
    end
end
