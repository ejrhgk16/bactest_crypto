
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint, adfuller
from pykalman import KalmanFilter

def calculate_kalman_hedge_ratio(series1: pd.Series, series2: pd.Series) -> pd.Series:
    """
    Calculates the time-varying hedge ratio using a Kalman Filter.

    Args:
        series1 (pd.Series): The dependent variable series (e.g., ETH).
        series2 (pd.Series): The independent variable series (e.g., BTC).

    Returns:
        pd.Series: A time series of the calculated hedge ratios (the slope).
    """
    # Use series2 as the observation matrix. Add a dimension for the intercept.
    obs_mat = np.vstack([series2.values, np.ones(len(series2))]).T[:, np.newaxis, :]

    # Get the initial state guess from a static OLS regression on the first few points
    initial_window = 30
    initial_model = sm.OLS(series1.iloc[:initial_window], sm.add_constant(series2.iloc[:initial_window]))
    initial_results = initial_model.fit()
    initial_state_mean = initial_results.params.values
    initial_state_covariance = np.eye(2)

    # Initialize the Kalman Filter with the initial state
    kf = KalmanFilter(
        n_dim_state=2,
        n_dim_obs=1,
        observation_matrices=obs_mat,
        transition_matrices=np.eye(2),
        transition_covariance=np.eye(2) * 1e-5, # Process noise
        observation_covariance=1.0, # Measurement noise
        initial_state_mean=initial_state_mean,
        initial_state_covariance=initial_state_covariance
    )

    # Filter the data
    state_means, _ = kf.filter(series1.values)

    # Extract the hedge ratio (slope)
    hedge_ratios = pd.Series(state_means[:, 0], index=series1.index)
    return hedge_ratios

def calculate_half_life(series: pd.Series) -> int | None:
    """
    Calculates the half-life of a mean-reverting time series.

    Args:
        series (pd.Series): The time series to analyze (e.g., a spread).

    Returns:
        int | None: The calculated half-life in periods. Returns None if the series
                    is not mean-reverting (coefficient is >= 1).
    """
    # Create a lagged version of the series
    lagged_series = series.shift(1).fillna(method="bfill")
    delta = series - lagged_series
    
    # Run OLS regression: delta(y_t) = (lambda * y_{t-1}) * dt
    # We regress the change on the lagged level.
    model = sm.OLS(delta, sm.add_constant(lagged_series))
    results = model.fit()
    
    # The coefficient for the lagged series is lambda.
    lambda_ = results.params.iloc[1]

    # The half-life is ln(2) / -lambda
    if lambda_ >= 0:
        return None # Not mean-reverting

    half_life = -np.log(2) / lambda_
    return int(round(half_life))

def calculate_correlation(series1, series2, hedge_ratio=1.0):
    """
    Calculates the correlation between two series after applying a hedge ratio.

    Args:
        series1 (pd.Series): The first time series.
        series2 (pd.Series): The second time series.
        hedge_ratio (float): The hedge ratio to apply to series2.

    Returns:
        float: The correlation between the two series.
    """
    return series1.corr(series2 * hedge_ratio)

def perform_cointegration_test(series1, series2):
    """
    Performs an Engle-Granger cointegration test on two time series.

    This test determines if a linear combination of the two series is stationary.
    The `coint` function from statsmodels handles the OLS regression internally
    to find the hedge ratio and then tests the residuals for stationarity.

    Args:
        series1 (pd.Series): The first time series.
        series2 (pd.Series): The second time series.

    Returns:
        tuple: A tuple containing the cointegration test statistic, p-value, and critical values.
    """
    # Ensure series are of equal length by aligning them
    series1, series2 = series1.align(series2, join='inner')
    
    # Perform cointegration test
    # The coint function finds the optimal hedge ratio itself.
    score, p_value, crit_values = coint(series1, series2)
    return score, p_value, crit_values

def perform_adf_test(series):
    """
    Performs the Augmented Dickey-Fuller test on a series.

    Args:
        series (pd.Series): The time series to test.

    Returns:
        tuple: A tuple containing the ADF test statistic, p-value, and critical values.
    """
    result = adfuller(series)
    return result[0], result[1], result[4]

def calculate_hedge_ratio(series1, series2):
    """
    Calculates the hedge ratio between two series using OLS regression.

    Args:
        series1 (pd.Series): The dependent variable series (e.g., ETH).
        series2 (pd.Series): The independent variable series (e.g., BTC).

    Returns:
        float: The calculated hedge ratio (slope of the regression line).
    """
    # Ensure series are of equal length
    min_len = min(len(series1), len(series2))
    series1 = series1[-min_len:]
    series2 = series2[-min_len:]

    # Add a constant to the independent variable for the regression model
    series2_with_const = sm.add_constant(series2)

    # Fit the OLS model
    model = sm.OLS(series1, series2_with_const)
    results = model.fit()

    # The hedge ratio is the coefficient of the independent variable
    hedge_ratio = results.params.iloc[1]

    return hedge_ratio

