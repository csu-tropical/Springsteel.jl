# Generator for r3x_child_v150.jld2, the "older file" of test/save_load_border.jl: an RLR
# child patch pinned by its parent, saved by a Springsteel whose `save_grid` did not write the
# border (format 1.1, up to 1.5.1).
#
#     julia --project=<env with Springsteel 1.5.0 (ff766bd)> test/fixtures/make_border_fixture.jl [out]
#
# Do not regenerate it with a later version: the missing border is the point.
using Springsteel
pkgversion(Springsteel) == v"1.5.0" || error("write this fixture with Springsteel 1.5.0")
field(r, l, z) = exp(-0.3r) * (1 + 0.5cos(l) + 0.3sin(2l)) * (1 + z + cos(3z))
mg = createMultiGrid(Dict{Symbol,Any}(:topology => :chain, :geometry => "RLR", :cells => 4,
    :boundaries => [0.0, 1.0, 3.0], :vars => Dict("u" => 1), :BCL => Dict("u" => NaturalBC()),
    :BCR => Dict("u" => NaturalBC()), :kMin => 0.0, :kMax => 2.0, :num_cells_k => 3))
for p in mg.mpg.patches
    pts = getGridpoints(p)
    p.physical[:, 1, 1] .= field.(pts[:, 1], pts[:, 2], pts[:, 3])
end
spectralTransform!(mg)
multiGridTransform!(mg)
save_grid(get(ARGS, 1, joinpath(@__DIR__, "r3x_child_v150.jld2")), mg.mpg.interfaces[1].secondary)
