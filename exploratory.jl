using DataFrames, CSV, Statistics, Dates
using Graphs, GraphRecipes, Plots

gr()
plotly()

dfVar = CSV.read("dados/dfVariacoesBR.csv", DataFrame)
dates = DateTime.(dfVar.Date, "yyyy-mm-dd HH:MM:SS")
dfVar = dfVar[:,2:end]

since2021 = dfVar[5434:end,:]
since2021 = since2021[:, findall(col -> sum(ismissing.(col)) == 0, eachcol(since2021))]
since2021 = since2021[:, findall(col -> count(x -> x != 0, col) >= Int64(round(2/3*size(since2021,2))), eachcol(since2021))]
# 466 -> 398 -> 314 ações

plot(dates[5434:end], dfVar[:,"PDGR3.SA"][5434:end,:], title = "PDGR3", legend = false)
savefig("img/pdgr3")

select!(since2021, Not("PDGR3.SA"))

annot = repeat([""], size(since2021,2))
[annot[i] = names(since2021)[i] for i in findall(x->abs(x)>.004, transpose(mean(Matrix(since2021), dims=1))[:,1])]
[annot[i] = names(since2021)[i] for i in findall(x->abs(x)>.007, transpose(var(Matrix(since2021), dims=1))[:,1])]

scatter(permutedims(mean(Matrix(since2021), dims=1)), permutedims(var(Matrix(since2021), dims=1)),
        xlabel = "Média", ylabel = "Variância", legend = false, series_annotations = text.(annot, 8, :bottom))

savefig("img/med var inicial")

dfCor = cor(Matrix(since2021))

cutoff = 0.4

# for cutoff in 0.1:0.1:0.9
    @show cutoff

    g = Graph(size(dfCor,1))

    idxs = findall(x -> x >= cutoff, dfCor)

    for idx in idxs
        x,y = idx[1], idx[2]
        if x > y
            add_edge!(g, x, y)
        end
    end

    lens = length.(connected_components(g))

    println([(count(x -> x == el, lens), el) for el in sort(unique(lens))])

# end

graphplot(g, curves=false, fontsize = 5, linewidth=1, nodesize = 0.05, nodeshape=:circle, title = "Cutoff = $cutoff", method = :spring)
# , names = names(since2021)
savefig("img/cutoff 0.4.png")


idx_components = [vcat(filter(x -> length(x) == i, connected_components(g))...) for i in sort(unique(lens))]

plot(xlabel = "Média", ylabel = "Variância")
[scatter!(permutedims(mean(Matrix(since2021[:,idx_components[i]]), dims=1)), permutedims(var(Matrix(since2021[:,idx_components[i]]), dims=1)),
        color = i, label = i) for i in 1:length(unique(lens))]
# [scatter!([-0.2],[0], label = "Groups of $len_gp", color = i) for (i,len_gp) in enumerate(sort(unique(lens)))] # esconder no gráfico
plot!()

plot(xlabel = "Média", ylabel = "Variância")
scatter!(permutedims(mean(Matrix(since2021[:,idx_components[1]]), dims=1)), permutedims(var(Matrix(since2021[:,idx_components[1]]), dims=1)), color = 1)
[scatter!(permutedims(mean(Matrix(since2021[:,idxs]), dims=1)), permutedims(var(Matrix(since2021[:,idxs]), dims=1)), color = length(idxs))
            for idxs in filter(x->length(x)>1,connected_components(g))]
scatter!(legend = false)
savefig("img/interativo fake.png")




savefig("img/teste")

using PlotlyJS

open("img/interativo.html", "w") do io
    PlotlyBase.to_html(io, p)
end


# , series_annotations = text.(names(since2021)[idx_components[i]], 8, :bottom),