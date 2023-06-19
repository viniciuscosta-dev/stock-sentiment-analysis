using JuMP, Ipopt, MathOptInterface

function markowitz(E::Vector{Float64}, covar::Matrix{Float64}, R::Float64)
    m = Model(with_optimizer(Ipopt.Optimizer, print_level = 0))

    @variable(m, x[1:length(E)] >= 0)

    @constraint(m, sum(x) == 1)
    @constraint(m, sum(x[i]*E[i] for i in 1:length(E)) >= R)

    @objective(m, Min, sum(x[i]*x[j]*covar[i,j] for i in 1:length(E), j in 1:length(E)))

    # @objective(m, Max, sum(x[i]*E[i] for i in 1:length(E)))

    optimize!(m)

    @assert termination_status(m) == MathOptInterface.LOCALLY_SOLVED

    return JuMP.value.(x)
end
