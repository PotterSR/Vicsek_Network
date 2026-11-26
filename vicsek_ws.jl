using Graphs, Random, LinearAlgebra, SparseArrays, CairoMakie, Statistics, DelimitedFiles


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
p_values = 10 .^ range(-4, 0, length=100)
n_steps  = 1e6
n_save   = 1000
η = parse(Float64, ARGS[1])
k = parse(Int64, ARGS[2])
directory = ARGS[3]


n_rows = length(n_save:n_save:n_steps)          # rows that vicsek_network returns
r_all  = zeros(n_rows, length(p_values))        # column i = r(t) for p_values[i]
r_mean = zeros(length(p_values))

println("K = $k")

Threads.@threads :greedy for i in reverse(eachindex(p_values))   # heaviest p first
    g    = watts_strogatz(N,k, p_values[i])
    A    = adjacency_matrix(g, Float64)
    _, r = vicsek_network(A, n_steps, η, n_save)

    r_all[:, i] .= r

    n_eq      = ceil(Int, length(r) * 0.3)
    r_mean[i] = mean(@view r[n_eq:end])


    println("DONE! Simulation p = $(p_values[i])")
end


mkpath(directory)

writedlm(directory * "/r_vs_time_$(η).csv", vcat(permutedims(p_values), r_all), ',')
writedlm(directory * "/r_mean_$(η).csv", hcat(p_values, r_mean), ',')
