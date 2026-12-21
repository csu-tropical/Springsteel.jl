# The in-place derivative transforms write through an FFTW plan into the caller's buffer.
# FFTW binds a plan to the memory alignment of the arrays it was planned with, and the native
# transforms pass column views of `grid.physical`, whose start is 8 bytes off a 16-byte boundary
# whenever the column length is odd. Up to v1.5.0 `gridTransform!` on a `Z` grid with an odd
# `iDim` therefore threw "FFTW plan applied to output with wrong memory alignment".

using Springsteel
using Test

@testset "derivative transforms into unaligned column views" begin
    CH = Springsteel.Chebyshev
    @testset "Z grid, iDim = $n" for n in (13, 15, 16, 17)
        g = createGrid(SpringsteelGridParameters(geometry = "Z", iMin = 0.0, iMax = 2.0, iDim = n,
            b_iDim = n, BCL = Dict("u" => CH.R0, "v" => CH.R0), BCR = Dict("u" => CH.R0, "v" => CH.R0),
            vars = Dict("u" => 1, "v" => 2)))
        z = vec(getGridpoints(g))
        g.physical[:, 1, 1] .= sin.(1.3 .* z)
        g.physical[:, 2, 1] .= exp.(0.5 .* z)
        spectralTransform!(g)
        gridTransform!(g)
        tol = n >= 15 ? 1e-7 : 1e-5
        @test maximum(abs.(g.physical[:, 1, 2] .- 1.3 .* cos.(1.3 .* z))) < tol
        @test maximum(abs.(g.physical[:, 1, 3] .+ 1.69 .* sin.(1.3 .* z))) < 100tol
        @test maximum(abs.(g.physical[:, 2, 2] .- 0.5 .* exp.(0.5 .* z))) < tol
        # the same numbers as through an aligned buffer
        col = g.ibasis.data[1]
        col.b .= g.spectral[:, 1]; CH.CAtransform!(col)
        @test g.physical[:, 1, 2] == CH.CIxtransform(col)
        @test g.physical[:, 1, 3] == CH.CIxxtransform(col)
    end

    @testset "Fourier ring into an unaligned view" begin
        FO = Springsteel.Fourier
        ring = FO.Fourier1D(FO.FourierParameters(ymin = 0.0, yDim = 9, bDim = 9, kmax = 4))
        y = ring.mishPoints
        ring.uMish .= cos.(2 .* y) .+ 0.3 .* sin.(y)
        FO.FBtransform!(ring); FO.FAtransform!(ring)
        buf = zeros(9, 3)
        ref1 = FO.FIxtransform(ring); ref2 = FO.FIxxtransform(ring)
        FO.FIxtransform(ring, view(vec(buf), 10:18))     # starts 72 bytes in: unaligned
        FO.FIxxtransform(ring, view(vec(buf), 19:27))
        @test buf[:, 2] == ref1
        @test buf[:, 3] == ref2
        @test maximum(abs.(ref1 .- (-2 .* sin.(2 .* y) .+ 0.3 .* cos.(y)))) < 1e-12
    end
end
