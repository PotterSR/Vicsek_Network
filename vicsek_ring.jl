using Graphs, Random, LinearAlgebra, SparseArrays, Statistics, DelimitedFiles


function vicsek_network(A, n_steps, η, n_save)
    N = size(A, 1)
    M = A + I                         # include each node's own direction
    θ = 2π .* rand(N)
    z = Vector{ComplexF64}(undef, N)
    w = similar(z)
    r = []               # order parameter over time

    for t in 1:n_steps
        z .= cis.(θ)                  # e^{iθ_j}
        mul!(w, M, z)                 # w_i = Σ_j M_ij e^{iθ_j}
        θ .= angle.(w) .+ η .* π .* (2 .* rand(N) .- 1)   # η ξ, with ξ uniform in [-π, π]

        if t % n_save == 0
            push!(r, abs(sum(cis, θ)) / N)
        end

    end

    return θ, r
end

N        = 4000
k        = 2                          # ring: each node linked to its two nearest neighbors
n_real   = 25                         # independent runs on the same ring, one per thread
n_steps  = 10^6
n_save   = 1000
η = parse(Float64, ARGS[1])
directory = ARGS[2]


# the ring is deterministic, so it is built once; runs differ in initial angles and noise
A = adjacency_matrix(cycle_graph(N), Float64)

n_rows = length(n_save:n_save:n_steps)          # rows that vicsek_network returns
r_all  = zeros(n_rows, n_real)                  # column i = r(t) for run i
r_mean = zeros(n_real)

Threads.@threads for i in 1:n_real
    _, r = vicsek_network(A, n_steps, η, n_save)

    r_all[:, i] .= r

    n_eq      = ceil(Int, length(r) * 0.3)
    r_mean[i] = mean(@view r[n_eq:end])


    println("DONE! Run $i of $n_real")
end

# average over the independent runs
r_avg = mean(r_mean)
r_err = std(r_mean) / sqrt(n_real)              # standard error of the mean

println("η = $η, k = $k: r = $r_avg ± $r_err")


mkpath(directory)

writedlm(directory * "/r_vs_time_$(η).csv", vcat(permutedims(1:n_real), r_all), ',')
writedlm(directory * "/r_mean_$(η).csv", hcat(1:n_real, r_mean), ',')
writedlm(directory * "/r_avg_$(η).csv", [η k r_avg r_err n_real], ',')
