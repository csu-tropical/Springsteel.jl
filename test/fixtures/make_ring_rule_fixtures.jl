# Generator for ring_rule_default.jld2, the reference for test/capped_rings.jl's
# "default options are bitwise the present ring rule" checks.
#
#     julia --project=test test/fixtures/make_ring_rule_fixtures.jl
#
# The fixture was written by this script on Springsteel @ 985ee43, the commit before the
# capped-ring option (`max_ring_points`, `capped_ring_layout`) existed, so it records the
# behaviour of the hard-coded ring rule N = 4 + 4 i, k_max = i, ymin = π (i - 1) / N.
# Regenerating it on a later commit only re-records that commit's behaviour; do so only if a
# deliberate change to the default cylindrical transforms has been reviewed.
#
# Every case fills the physical array with the same deterministic multi-wavenumber field,
# runs spectralTransform! then gridTransform! (and, where noted, the tile pipeline and the
# regular-grid output), and stores the bits.

using Springsteel
using Springsteel: CubicBSpline, Chebyshev
using SharedArrays
using JLD2

const OUT = joinpath(@__DIR__, "ring_rule_default.jld2")

# A smooth field with every azimuthal wavenumber present (an off-centre Gaussian in x, y)
# plus a vertical structure; deterministic, no RNG.
function ringrule_field(r, λ, z, v)
    x = r * cos(λ); y = r * sin(λ)
    return exp(-((x - 7.0 - v)^2 + (y + 3.0)^2) / 150.0) * (1.0 + 0.1 * z) +
           0.01 * v * x + 0.002 * y * z
end

function fill_physical!(grid)
    pts = getGridpoints(grid)
    nv = length(grid.params.vars)
    for i in axes(pts, 1), v in 1:nv
        z = size(pts, 2) == 3 ? pts[i, 3] : 0.0
        grid.physical[i, v, 1] = ringrule_field(pts[i, 1], pts[i, 2], z, v)
    end
    return grid
end

function ring_table(grid)
    rings = grid.jbasis.data
    n = size(rings, 1)
    return (yDim = [rings[r, 1].params.yDim for r in 1:n],
            kmax = [rings[r, 1].params.kmax for r in 1:n],
            bDim = [rings[r, 1].params.bDim for r in 1:n],
            ymin = [rings[r, 1].params.ymin for r in 1:n])
end

function tile_physicals(patch, ntiles)
    tiles = calcTileSizes(patch, ntiles)
    shared = SharedArray{Float64}(size(patch.spectral))
    shared[:, :] .= patch.spectral
    out = Vector{Array{Float64,3}}()
    for tile in tiles
        splineTransform!(shared, patch, tile)
        phys = zeros(Float64, size(tile.physical))
        tileTransform!(shared, tile, phys, tile.spectral)
        push!(out, phys)
    end
    return out
end

# FNV-1a over the 64-bit patterns of an array: a deterministic, Julia-version-independent
# fingerprint of its exact bits (the fixture stores fingerprints, not the arrays, to stay small).
function bits_fingerprint(a::AbstractArray{Float64})
    h = 0xcbf29ce484222325
    for x in a
        h = (h ⊻ reinterpret(UInt64, x)) * 0x00000100000001b3
    end
    return h
end

function run_case(gp; ntiles = 0, regular = false)
    grid = createGrid(gp)
    fill_physical!(grid)
    spectralTransform!(grid)
    spec = copy(grid.spectral)
    gridTransform!(grid)
    rt = ring_table(grid)
    d = Dict{String,Any}(
        "gridpoints" => bits_fingerprint(getGridpoints(grid)),
        "ring_yDim"  => rt.yDim, "ring_kmax" => rt.kmax, "ring_bDim" => rt.bDim,
        "ring_ymin"  => rt.ymin,
        "jDim"       => grid.params.jDim,
        "b_jDim"     => grid.params.b_jDim,
        "spectral_size" => collect(size(spec)),
        "spectral"   => bits_fingerprint(spec),
        "physical_size" => collect(size(grid.physical)),
        "physical"   => bits_fingerprint(grid.physical))
    if ntiles > 0
        d["tiles"] = [bits_fingerprint(t) for t in tile_physicals(grid, ntiles)]
    end
    if regular
        d["regular"] = bits_fingerprint(regularGridTransform(grid, getRegularGridpoints(grid)))
    end
    return d
end

ringrule_cases() = Dict(
    "RL" => (SpringsteelGridParameters(geometry = "RL", iMin = 0.0, iMax = 60.0,
                num_cells = 12, vars = Dict("u" => 1, "v" => 2),
                BCL = Dict("default" => CubicBSpline.R0), BCR = Dict("default" => CubicBSpline.R0)),
             (ntiles = 2, regular = true)),
    "RL_offset" => (SpringsteelGridParameters(geometry = "RL", iMin = 60.0, iMax = 120.0,
                num_cells = 10, patchOffsetL = 36, vars = Dict("u" => 1),
                BCL = Dict("default" => CubicBSpline.R0), BCR = Dict("default" => CubicBSpline.R0)),
             (ntiles = 0, regular = true)),
    "RL_axis" => (SpringsteelGridParameters(geometry = "RL", iMin = 0.0, iMax = 60.0,
                num_cells = 10, vars = Dict("u" => 1), max_wavenumber = Dict("default" => 4),
                wavenumber_cut = Dict("default" => :ring_zeros),
                axis_regularity = Dict("default" => :scalar),
                BCL = Dict("default" => CubicBSpline.R0), BCR = Dict("default" => CubicBSpline.R0)),
             (ntiles = 0, regular = true)),
    "RLZ" => (SpringsteelGridParameters(geometry = "RLZ", iMin = 0.0, iMax = 45.0,
                num_cells = 9, kMin = 0.0, kMax = 10.0, kDim = 6, vars = Dict("u" => 1, "w" => 2),
                BCL = Dict("default" => CubicBSpline.R0), BCR = Dict("default" => CubicBSpline.R0),
                BCB = Dict("default" => Chebyshev.R0), BCT = Dict("default" => Chebyshev.R0)),
             (ntiles = 3, regular = true)),
    "RLR" => (SpringsteelGridParameters(geometry = "RLR", iMin = 0.0, iMax = 45.0,
                num_cells = 9, kMin = 0.0, kMax = 10.0, num_cells_k = 3, vars = Dict("u" => 1, "w" => 2),
                BCL = Dict("default" => CubicBSpline.R0), BCR = Dict("default" => CubicBSpline.R0),
                BCB = Dict("default" => CubicBSpline.R0), BCT = Dict("default" => CubicBSpline.R0),
                spline_filter = Dict("w" => Dict(:k => Springsteel.GaussianFilter(sigma = 1.5)))),
             (ntiles = 3, regular = true)),
    "RLR_offset" => (SpringsteelGridParameters(geometry = "RLR", iMin = 45.0, iMax = 90.0,
                num_cells = 9, patchOffsetL = 27, kMin = 0.0, kMax = 10.0, num_cells_k = 3,
                vars = Dict("u" => 1),
                BCL = Dict("default" => CubicBSpline.R0), BCR = Dict("default" => CubicBSpline.R0),
                BCB = Dict("default" => CubicBSpline.R0), BCT = Dict("default" => CubicBSpline.R0)),
             (ntiles = 3, regular = false)),
)

if abspath(PROGRAM_FILE) == @__FILE__
    res = Dict{String,Any}()
    for (name, (gp, opts)) in ringrule_cases()
        res[name] = run_case(gp; opts...)
        println("case $name: jDim = $(res[name]["jDim"])")
    end
    jldsave(OUT; cases = res, base = "985ee43")
    println("wrote $OUT")
end
