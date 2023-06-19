using PyCall

function arima_prediction(vals::Vector{Float64}, steps_ahead::Int64)

    py"""
    import pandas as pd
    import pmdarima as pm

    def arima_prediction_python(vals, steps_ahead):
        y = pd.Series(vals)
        arima = pm.auto_arima(y, error_action='ignore', trace=True,
        suppress_warnings=True, maxiter=5, seasonal=False)

        return arima.predict(steps_ahead).values
    """

    return py"arima_prediction_python"(vals, steps_ahead) 
end

function read_npy_file(path::String)

    py"""
    import numpy as np
    def read_file(path):
        return np.load(path)
    """

    return py"read_file"(path)
end

