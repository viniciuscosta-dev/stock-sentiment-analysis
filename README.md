# Tech Stock Forecasting with News Sentiment Analysis

An academic project that tests whether the **sentiment of technology news headlines** improves price forecasts for US tech stocks. It also uses those forecasts to **build a portfolio** (Markowitz) and backtests it against the S&P 500.

> ⚠️ **Disclaimer:** this is an academic project built for learning purposes. **It is not investment advice.** The models have not been validated for real-world use, and past results do not guarantee future returns.

## Overview

1. **News collection:** scraping of headlines from the technology sections of BBC, The Wall Street Journal, The New York Times and CNN, using archived snapshots from the [Wayback Machine](https://web.archive.org/). The period runs from Jan 2022 to Jun 2023.
2. **Stock prices:** daily prices for 10 tech stocks (AAPL, MSFT, NVDA, AVGO, CRM, CSCO, ACN, ADBE, AMD, ORCL) from Yahoo Finance, plus selection of correlated stocks.
3. **Sentiment analysis:** **VADER** (NLTK) *compound* score for each headline, averaged per day and per newspaper.
4. **Forecasting models** (a 15-day window to predict the next 10 days):
   - **LSTM**, using price history only;
   - **LSTM with news**, using price history plus the daily sentiment of each newspaper;
   - **DP-LSTM**, the LSTM with news trained on data augmented with Gaussian noise added to the sentiment ([Li et al., 2019](https://arxiv.org/abs/1912.10806)).
5. **Portfolio and backtest (Julia):** Markowitz mean-variance optimization (JuMP + Ipopt), with expected returns taken from the historical mean, from ARIMA or from the LSTM forecasts. Results are compared with the S&P 500.

## Project structure

| Path | Contents |
|---|---|
| `0_WebScrapping.ipynb` | Headline scraping (BeautifulSoup + Wayback Machine) |
| `1_DataProcessing.ipynb` | Cleaning and duplicate removal |
| `2_StockInformation.ipynb` | Price download and correlation-based selection |
| `3_SentimentAnalysis.ipynb` | VADER sentiment and daily aggregation |
| `4_CombiningData.ipynb` | Merging prices and sentiment |
| `5_AddingNoise.ipynb` | Gaussian noise for the DP-LSTM |
| `6.x_LSTM*.ipynb` | Price-only LSTM (`.0` one stock, `.1` all stocks) |
| `7.x_LSTM_with_news*.ipynb` | LSTM with sentiment |
| `8.x_DP_LSTM*.ipynb` | DP-LSTM |
| `9_Results.ipynb` | Model comparison (MSE, absolute error and accuracy) |
| `INF1032_Ações.ipynb` | Early exploration with Brazilian (B3) stocks: State-Space, ETS and a first LSTM |
| `exploratory.jl` | Mean-variance analysis and correlation graphs for B3 stocks |
| `backtest/` | Markowitz, ARIMA and portfolio backtesting, in Julia |
| `dados/` | Headlines, sentiment scores, prices, predictions (`.npy`), network weights (`.h5`) and statistics |
| `img/` | Charts from the exploratory analysis |

Some file names and code comments are in Portuguese (for example, `dados/` means "data").

## How to run

**Python** (the notebooks were built in Google Colab and Jupyter):

```bash
pip install pandas numpy matplotlib plotly seaborn beautifulsoup4 requests nltk yfinance pandas-datareader tensorflow statsmodels scikit-learn
```

Run the notebooks in numerical order (`0_` to `9_`). The intermediate data is already in `dados/`, so you can start from any step.

> The libraries have changed since 2023. For example, `keras.layers.core` and `yf.pdr_override()` no longer exist in current versions. You may need versions from that time (TensorFlow 2.12 and yfinance 0.2.x) or to update the imports.

**Julia** (backtest):

```julia
using Pkg
Pkg.add(["CSV", "DataFrames", "YFinance", "Statistics", "Dates", "Plots", "PyCall", "JuMP", "Ipopt", "MathOptInterface"])
```

ARIMA is called through PyCall and needs the Python package `pmdarima`. Run `backtest/backtest.jl` from the repository root.

## Data

- **News:** the repository stores only **headlines, dates and sentiment scores**, not the article text. Headlines belong to their respective publishers.
- **Prices:** Yahoo Finance, through `yfinance` and `YFinance.jl`.
- **Stock lists:** `bolsa_americana.csv` (US-listed stocks) and `bolsa_brasileira.csv` (B3 stocks).

## Authors and contributions

A two-person project for the course **INF1032** (PUC-Rio), 2023.

**[Vinicius Costa](https://github.com/viniciuscosta-dev)**, who built the news pipeline and the forecasting models:
- Headline scraping from the four newspapers through the Wayback Machine (`0_WebScrapping`) and data cleaning (`1_DataProcessing`)
- Price collection and correlated-stock selection (`2_StockInformation`)
- VADER sentiment analysis (`3_SentimentAnalysis`) and merging with prices (`4_CombiningData`)
- Noise-based data augmentation (`5_AddingNoise`)
- Implementation, training and evaluation of the LSTM, LSTM with news and DP-LSTM for all 10 stocks (`6.x` to `8.x`), plus the results comparison (`9_Results`)
- First LSTM experiments in the exploratory notebook (`INF1032_Ações`)

**[Pedro Hamacher](https://github.com/PHamacher)**, who built the exploratory analysis and the portfolio side:
- Created the original repository and the US and B3 stock lists
- Mean-variance and correlation analysis, with correlation graphs in Julia (`exploratory.jl`, `img/`)
- State-Space and ETS statistical models (`INF1032_Ações`)
- Markowitz portfolio optimization and ARIMA forecasting (`backtest/selection.jl`, `backtest/prediction.jl`)
- Portfolio backtests using the LSTM forecasts, compared with the S&P 500 (`backtest/backtest.jl`)

The project started in a repository created by Pedro Hamacher. This repository keeps its full commit history.

## License

Released under the MIT License. See [LICENSE](LICENSE).
