using Springsteel
using Test
using Dates
using JLD2
using Logging
using NCDatasets
using SharedArrays
using SparseArrays
using DataFrames

const TEST_GROUP = get(ENV, "TEST_GROUP", "all")

@testset "Springsteel.jl" begin
    TEST_GROUP in ("all", "thermodynamics") && include("thermodynamics.jl")
    TEST_GROUP in ("all", "reference_state") && include("reference_state.jl")
    TEST_GROUP in ("all", "basis")      && include("basis.jl")
    TEST_GROUP in ("all", "basis")      && include("si_mish_cache.jl")
    TEST_GROUP in ("all", "basis")      && include("sa_ahat_flag.jl")
    TEST_GROUP in ("all", "basis")      && include("chebyshev_calculus.jl")
    TEST_GROUP in ("all", "basis")      && include("odd_length_views.jl")
    TEST_GROUP in ("all", "banded_cholesky") && include("banded_cholesky.jl")
    TEST_GROUP in ("all", "grids")      && include("grids.jl")
    TEST_GROUP in ("all", "cell_counts") && include("cell_counts.jl")
    TEST_GROUP in ("all", "transforms") && include("transforms.jl")
    TEST_GROUP in ("all", "tiling")     && include("tiling.jl")
    TEST_GROUP in ("all", "tiling")     && include("tile_transform_equivalence.jl")
    TEST_GROUP in ("all", "tiling")     && include("spherical_tiles.jl")
    TEST_GROUP in ("all", "io")         && include("io.jl")
    TEST_GROUP in ("all", "solver")     && include("solver.jl")
    TEST_GROUP in ("all", "mubar")      && include("mubar.jl")
    TEST_GROUP in ("all", "interpolation") && include("interpolation.jl")
    TEST_GROUP in ("all", "interpolation") && include("same_geometry_interpolation.jl")
    TEST_GROUP in ("all", "filtering")      && include("filtering.jl")
    TEST_GROUP in ("all", "r3x")            && include("r3x.jl")
    TEST_GROUP in ("all", "r3x")            && include("r1t1x.jl")
    TEST_GROUP in ("all", "r3x")            && include("set_boundary_values_space.jl")
    TEST_GROUP in ("all", "bc")             && include("boundary_conditions.jl")
    TEST_GROUP in ("all", "bc")             && include("spline_bc_degenerate.jl")
    TEST_GROUP in ("all", "multipatch")     && include("multipatch.jl")
    TEST_GROUP in ("all", "multipatch")     && include("multipatch_payload_state.jl")
    TEST_GROUP in ("all", "multipatch")     && include("free_border_payload.jl")
    TEST_GROUP in ("all", "multipatch")     && include("regular_grid_border.jl")
    TEST_GROUP in ("all", "multipatch")     && include("save_load_border.jl")
    TEST_GROUP in ("all", "multipatch")     && include("grid_registry_threads.jl")
    TEST_GROUP in ("all", "multipatch")     && include("evaluate_border_cache.jl")
    TEST_GROUP in ("all", "multipatch")     && include("regular_grid_rirk_native.jl")
    TEST_GROUP in ("all", "multipatch")     && include("coupled_spline_transform.jl")
    TEST_GROUP in ("all", "nesting_support") && include("nesting_support.jl")
    TEST_GROUP in ("all", "tile_multipatch") && include("tile_multipatch.jl")
    TEST_GROUP in ("all", "operator_algebra") && include("operator_algebra.jl")
    TEST_GROUP in ("all", "solver_problem")   && include("solver_problem.jl")
    TEST_GROUP in ("all", "solver_problem")   && include("solver_border.jl")
    TEST_GROUP in ("all", "solver_problem")   && include("solution_grid.jl")
    TEST_GROUP in ("all", "basis_cache")      && include("basis_cache.jl")
    TEST_GROUP in ("all", "relocation")       && include("relocation.jl")
    TEST_GROUP in ("all", "positivity")       && include("positivity.jl")
    TEST_GROUP in ("all", "radial_weight")    && include("radial_weight.jl")
    TEST_GROUP in ("all", "axis")             && include("regular_grid_sine.jl")
    TEST_GROUP in ("all", "axis")             && include("ring_zeros.jl")
    TEST_GROUP in ("all", "axis")             && include("axis_bc.jl")
    TEST_GROUP in ("all", "capped_rings")     && include("capped_rings.jl")
    TEST_GROUP in ("all", "capped_rings")     && include("capped_rings_multipatch.jl")
end
