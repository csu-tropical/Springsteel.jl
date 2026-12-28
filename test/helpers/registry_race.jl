# Run by grid_registry_threads.jl with 4 threads. Exits non-zero on any wrong result.
using Springsteel

const SS = Springsteel

function child()
    vars = Dict("u" => 1)
    mg = createMultiGrid(Dict{Symbol,Any}(:topology => :chain, :geometry => "RL", :cells => 4,
        :boundaries => [0.0, 1.0, 3.0], :vars => vars,
        :BCL => Dict("u" => NaturalBC()), :BCR => Dict("u" => NaturalBC())))
    for p in mg.mpg.patches
        pts = getGridpoints(p)
        p.physical[:, 1, 1] .= exp.(-pts[:, 1]) .* (1 .+ cos.(2 .* pts[:, 2]))
    end
    spectralTransform!(mg); multiGridTransform!(mg)
    return mg.mpg.interfaces[1].secondary
end

function race(dir)
    p = child()
    gridTransform!(p); ref = copy(p.physical)
    files = [joinpath(dir, "f$i.jld2") for i in 1:2]
    foreach(f -> save_grid(f, p), files)
    bare = [createGrid(p.params) for _ in 1:200]
    a = ones(p.params.b_iDim)
    stop = Threads.Atomic{Bool}(false)
    reader = Threads.@spawn begin
        n = bad = 0
        while !stop[]
            fill!(p.physical, NaN)
            gridTransform!(p)
            bad += p.physical != ref
            n += 1
            for _ in 1:2000
                bad += !SS._has_wavenumber_ahat(p) || SS._wavenumber_ahat_matrix(p, 1) === nothing
            end
            yield()
        end
        (n, bad)
    end
    # every writer's registration must survive the others'
    lost = 0
    loaders = [Threads.@spawn(sum(1:15) do _
                   g = load_grid(f); gridTransform!(g); Int(g.physical != ref)
               end) for f in files]
    for _ in 1:40
        Threads.@threads for g in bare
            SS._set_wavenumber_ahat!(g, 1, 0, a, 4)
            SS._update_grid_center!(g, (1.0, 2.0))
        end
        lost += count(g -> !SS._has_wavenumber_ahat(g), bare)
        Threads.@threads for g in bare
            SS._clear_wavenumber_ahat!(g)
        end
    end
    lost += count(g -> grid_center(g) != (40.0, 80.0), bare)
    wrong = sum(fetch, loaders)
    stop[] = true
    n, bad = fetch(reader)
    println("transforms $n, wrong $bad; loaded grids wrong $wrong; registrations lost $lost")
    return n > 0 && bad == 0 && wrong == 0 && lost == 0
end

ok = mktempdir(race)
println("registry race: ", ok ? "ok" : "FAILED")
exit(ok ? 0 : 1)
