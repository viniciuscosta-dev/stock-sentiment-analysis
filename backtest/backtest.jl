using CSV, DataFrames
using YFinance
using Statistics, Dates, Plots
using PyCall

df_stocks = CSV.read("dados/bolsa_americana.csv", DataFrame)
filter!(row -> !ismissing(row["Market Cap"]) && row["Market Cap"] >= 1.85929e10, df_stocks)
all_stocks = df_stocks.Symbol
filter!(st -> all(isletter, st), all_stocks)
@time all_prices = get_prices.(all_stocks, range = "10y", interval = "1d")
all_timestamps = all_prices[1]["timestamp"][2:end]
all_prices_correct = filter(x -> length(x["open"]) == length(all_timestamps) + 1, all_prices)
all_prices_mtx = hcat([el["open"] for el in all_prices_correct]...)

stocks_tech = readlines("dados/technology_assets.txt")[2:3:29]
prices_tech = get_prices.(stocks_tech, range = "10y", interval = "1d")
timestamps_tech = prices_tech[1]["timestamp"][2:end]
prices_mtx_tech = hcat([prices_tech[i]["open"] for i in 1:10]...)
dif_prices_mtx_tech = hcat([diff(prices_tech[i]["open"]) ./ prices_tech[i]["open"][1:end-1] for i in 1:10]...)
# prices_mtx = (prices_mtx .- minimum(prices_mtx)) ./ (maximum(prices_mtx) - minimum(prices_mtx)) # normalização min-max

sp500 = get_prices("^GSPC", range = "10y", interval = "1d")

include("selection.jl")
include("prediction.jl")


# med = transpose(mean(prices_mtx, dims=1))[:,1]
# covar = cov(prices_mtx)

# mw = markowitz(med, covar, 0.51)

# mw = markowitz(med, covar, maximum(med))
# mw = markowitz(med, covar, minimum(med))
# mw = markowitz(med, covar, 0.002)




# for (i,stock) in enumerate(stocks)
#     pred = arima_prediction(prices_mtx[end-24:end-10,i], 10)
#     plot(prices_mtx[end-24:end-10,i], label = "Estimação", legend = :topleft)
#     plot!(16:25, prices_mtx[end-9:end,i], title = stock, label = "Realizado")
#     display(plot!(16:25, pred, label = "Previsto"))
# end


function build_covariance_matrix(cor_matrix::Matrix{Float64}, stds::Vector{Float64})
    cov_mtx = zeros(size(cor_matrix,1), size(cor_matrix,2))
    [cov_mtx[i,j] = cor_matrix[i,j]*stds[i]*stds[j] for i in 1:length(stds), j in 1:length(stds)]
    return cov_mtx
end

function backtest(prices_mtx::Matrix{Float64}, timestamps::Vector{DateTime}, start_date::Date, end_date::Date, prediction_method::String;
                    estimation_days=1::Int64, eval_interval=1::Int64, prediction_days=1::Int64)

    dif_prices_mtx = diff(prices_mtx,dims=1) ./ prices_mtx[1:end-1,:]

    weights, profits = Vector{Float64}[], [1.0]

    if prediction_method in ["DP_LSTM", "LSTM", "LSTM_news"]
        predictions = hcat([Float64.(read_npy_file("dados/predictions/$(stock)_$(prediction_method).npy"))[:,1] for stock in stocks_tech]...)
        # predictions = hcat([mean(Float64.(read_npy_file("dados/predictions/$(stock)_$(prediction_method).npy")), dims=2)[:,1] for stock in stocks_tech]...)
    end

    idx_start, idx_end = findfirst(dt -> Date(dt) == start_date, timestamps), findfirst(dt -> Date(dt) == end_date, timestamps)
    idx_eval = collect(idx_start:eval_interval:idx_end)

    for idx in idx_start:idx_end
        past_prices_mtx = prices_mtx[1:idx-1,:][end-estimation_days+1:end,:]
        dif_mtx = diff(past_prices_mtx, dims=1) ./ past_prices_mtx[1:end-1,:]

        if prediction_method == "Markowitz"
            exp_val = transpose(mean(dif_mtx, dims=1))[:,1]
            covar_mtx = cov(dif_mtx)
            if idx in idx_eval # reevaluation period
                w = markowitz(exp_val, covar_mtx, quantile(exp_val, 0.8))
            else # hold current position
                w = weights[end]
            end

        elseif prediction_method == "Arima"
            if idx in idx_eval
                pred = hcat([arima_prediction(past_prices_mtx[:,i], prediction_days) for i in 1:size(prices_mtx,2)]...)
                covar_mtx = build_covariance_matrix(cor(prices_mtx[1:idx-1,:]), transpose(std(prices_mtx[1:idx-1,:], dims=1))[:,1])
                exp_val = transpose(mean(pred, dims=1))[:,1]
                w = markowitz(exp_val, covar_mtx, quantile(exp_val, 0.8))
            else
                w = weights[end]
            end
        else
            pred = transpose((predictions[idx - idx_start + 1, :] - past_prices_mtx[end,:]) ./ past_prices_mtx[end,:])
            covar_mtx = build_covariance_matrix(cor(prices_mtx[1:idx-1,:]), transpose(std(prices_mtx[1:idx-1,:], dims=1))[:,1])
            exp_val = transpose(mean(pred, dims=1))[:,1]
            w = markowitz(exp_val, covar_mtx, quantile(exp_val, 0.8))
        end

        profit = sum(w .* dif_prices_mtx[idx-1,:]) + 1 # no-change day is 1, not 0
        push!(weights, w)
        push!(profits, profit*profits[end])
    end

    return profits[2:end], weights
end

p_tech, w_tech = backtest(prices_mtx_tech, timestamps_tech, Date(timestamps_tech[151]), Date(timestamps_tech[151+1252]), "Markowitz", estimation_days = 150, eval_interval = 10^5)
p_all, w_all = backtest(all_prices_mtx, timestamps_tech, Date(timestamps_tech[151]), Date(timestamps_tech[151+1252]), "Markowitz", estimation_days = 150, eval_interval = 10^5)
p_reeval, w_reeval = backtest(prices_mtx_tech, timestamps_tech, Date(timestamps_tech[151]), Date(timestamps_tech[151+1252]), "Markowitz", estimation_days = 150, eval_interval = 150)

a=Animation(); [frame(a, pie(stocks_tech, w, title = Date(timestamps_tech[151*(i-1)+1]))) for (i,w) in enumerate(unique(w_reeval))]; gif(a, fps = 1)

pie(stocks_tech, w_reeval[end], title = "Last evaluation - 25/10/2018")
pie(stocks_tech, w_tech[end], title = "Buy and hold - 25/10/2018")

sp500_returns = cumprod(vcat(1, diff(sp500["open"]) ./ sp500["open"][1:end-1] .+ 1))
idx_sp500 = findall(x -> x in timestamps_tech[151:151+1252], sp500["timestamp"])

plot(timestamps_tech[151:151+1252], p_tech, label = "Markowitz - Technology Sector")
plot!(sp500["timestamp"][idx_sp500], sp500_returns[idx_sp500], label = "S&P 500", legend = :topleft)
plot!(timestamps_tech[151:151+1252], p_all, label = "Markowitz - All Stocks")
plot!(timestamps_tech[151:151+1252], p_reeval, label = "Markowitz - Technology Stocks - Reevaluating")
scatter!(timestamps_tech[151:151+1252][1:150:1253], p_reeval[1:150:1253], label = "Reevaluation")


@time p_arima, w_arima = backtest(prices_mtx_tech, timestamps_tech, Date(timestamps[151]), Date(timestamps[151+90]), "Arima", estimation_days = 30, eval_interval = 30, prediction_days = 30)
p_mark, w_mark = backtest(prices_mtx_tech, timestamps_tech, Date(timestamps[151]), Date(timestamps[151+90]), "Markowitz", estimation_days = 150, eval_interval = 10)
idx_sp500 = findall(x -> x in timestamps[151:151+90], sp500["timestamp"])

plot(timestamps[151:151+90], p_mark, label = "Markowitz")
plot!(timestamps[151:151+90], p_arima, label = "ARIMA")
plot!(sp500["timestamp"][idx_sp500], sp500_returns[idx_sp500], label = "S&P 500", legend = :topleft)


@time arima_prediction(rand(15), 10)

plot(legend = :topleft)
for i in 1:10
    rets = cumprod(dif_prices_mtx[151:151+1252,i] .+ 1)
    plot!(timestamps[151:151+1252], rets, label = stocks[i])
end
hline!([1], color = :black, label = "Return 0")




p_lstm, w_lstm = backtest(prices_mtx_tech, timestamps_tech, Date(timestamps_tech[2423]), Date(timestamps_tech[2423+61]), "LSTM", eval_interval = 1)
p_dp, w_dp = backtest(prices_mtx_tech, timestamps_tech, Date(timestamps_tech[2423]), Date(timestamps_tech[2423+61]), "DP_LSTM", eval_interval = 1)
p_news, w_news = backtest(prices_mtx_tech, timestamps_tech, Date(timestamps_tech[2423]), Date(timestamps_tech[2423+61]), "LSTM_news", eval_interval = 1)
p_mark, w_mark = backtest(prices_mtx_tech, timestamps_tech, Date(timestamps_tech[2423]), Date(timestamps_tech[2423+61]), "Markowitz", eval_interval = 1, estimation_days = 5)
p_arima, w_arima = backtest(prices_mtx_tech, timestamps_tech, Date(timestamps_tech[2423]), Date(timestamps_tech[2423+61]), "Arima", eval_interval = 31, estimation_days = 30)


idx_sp500 = findall(x -> x in timestamps_tech[2423:2423+61], sp500["timestamp"])
sp500_returns = cumprod(vcat(1, diff(sp500["open"][2423:2423+61]) ./ sp500["open"][2423:2423+60] .+ 1))

plot(timestamps_tech[2423:2423+61], p_mark, label = "Markowitz")
plot!(sp500["timestamp"][idx_sp500], sp500_returns, label = "S&P 500", legend = :topleft)
plot!(timestamps_tech[2423:2423+61], p_lstm, label = "LSTM")
plot!(timestamps_tech[2423:2423+61], p_dp, label = "LSTM DP")
plot!(timestamps_tech[2423:2423+61], p_news, label = "LSTM News")
plot!(timestamps_tech[2423:2423+61], p_arima, label = "Arima")


a=Animation(); [frame(a, pie(stocks_tech, w, title = "LSTM - $(Date(timestamps_tech[2422+i]))")) for (i,w) in enumerate(w_lstm)]; gif(a, fps = 3)
a=Animation(); [frame(a, pie(stocks_tech, w, title = "LSTM DP - $(Date(timestamps_tech[2422+i]))")) for (i,w) in enumerate(w_dp)]; gif(a, fps = 3)
a=Animation(); [frame(a, pie(stocks_tech, w, title = "LSTM News - $(Date(timestamps_tech[2422+i]))")) for (i,w) in enumerate(w_news)]; gif(a, fps = 3)
a=Animation(); [frame(a, pie(stocks_tech, w, title = "Markowitz - $(Date(timestamps_tech[2422+i]))")) for (i,w) in enumerate(w_mark)]; gif(a, fps = 3)



p_lstm[end], p_dp[end], p_news[end], p_arima[end], p_mark[end]

[cumprod((diff(prices_mtx_tech,dims=1) ./ prices_mtx_tech[1:end-1,:])[2423:2423+61,i] .+ 1)[end] for i in 1:10]



[frame(a, pie(stocks_tech, w, title = "LSTM - $(Date(timestamps_tech[2422+i]))")) for (i,w) in enumerate(w_lstm)]; gif(a, fps = 1)



scatter(mean(dif_prices_mtx_tech, dims=1)[1,:], std(dif_prices_mtx_tech, dims=1)[1,:], xlabel = "Média", ylabel = "Variância", legend = false, series_annotations = text.(stocks_tech, 8, :bottom), color = 1:10)

