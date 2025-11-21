import pandas as pd
import matplotlib.pyplot as plt
import itertools
import argparse
from correlation_util import perform_adf_test, calculate_kalman_hedge_ratio

def analyze_pair_kalman(symbol1, symbol2, timeframe):
    """
    Performs and visualizes a Kalman Filter hedge ratio analysis, including Z-score,
    for a pair of symbols for a given timeframe.
    """
    print(f"\n--- Kalman Filter Analysis for {symbol1}/{symbol2} (Timeframe: {timeframe}) ---")

    try:
        path1 = f'data/{symbol1.lower()}_{timeframe}_data_2022_to_2025.csv'
        path2 = f'data/{symbol2.lower()}_{timeframe}_data_2022_to_2025.csv'
        df1 = pd.read_csv(path1, index_col='timestamp', parse_dates=True)['close']
        df2 = pd.read_csv(path2, index_col='timestamp', parse_dates=True)['close']
        df = pd.concat([df1, df2], axis=1, keys=[symbol1, symbol2])
        df.dropna(inplace=True)
        series1 = df[symbol1]
        series2 = df[symbol2]
        if len(series1) < 100: 
            print("Not enough overlapping data to perform analysis.")
            return
    except FileNotFoundError as e:
        print(f"Error: Could not find data file for timeframe '{timeframe}'. {e}")
        return

    # 1. Calculate Time-Varying Hedge Ratio using Kalman Filter
    hedge_ratios = calculate_kalman_hedge_ratio(series1, series2)
    print("1. Calculated time-varying hedge ratios using Kalman Filter.")

    # 2. Calculate the spread
    spread = series1 - hedge_ratios * series2
    spread.dropna(inplace=True)
    print("2. Calculated spread.")

    # 3. Calculate Z-score of the spread
    zscore_window = 30 # Window for calculating rolling mean and std for Z-score
    spread_mean = spread.rolling(window=zscore_window).mean()
    spread_std = spread.rolling(window=zscore_window).std()
    z_score = (spread - spread_mean) / spread_std
    print("3. Calculated Z-score of the spread.")

    # 4. Perform ADF Test on the spread
    print("\n--- Cointegration Test (ADF Test on Kalman Spread) ---")
    adf_statistic, adf_p_value, adf_crit_values = perform_adf_test(spread.dropna())
    print(f"ADF Statistic: {adf_statistic:.4f}")
    print(f"P-value: {adf_p_value:.4f}")
    if adf_p_value < 0.05:
        print("Result: The spread is stationary, therefore the series are likely cointegrated.")
    else:
        print("Result: The spread is not stationary, therefore the series are likely not cointegrated.")

    # 5. Visualize the results
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
    
    # Plot 1: Hedge Ratio
    ax1.plot(hedge_ratios.index, hedge_ratios)
    ax1.set_title(f'Kalman Filter Hedge Ratio for {symbol1}/{symbol2} ({timeframe})')
    ax1.set_ylabel('Hedge Ratio')
    ax1.grid(True)

    # Plot 2: Spread
    ax2.plot(spread.index, spread)
    ax2.set_title('Resulting Spread')
    ax2.set_ylabel('Spread Value')
    ax2.axhline(spread.mean(), color='gray', linestyle='--')
    ax2.grid(True)

    # Plot 3: Z-score
    ax3.plot(z_score.index, z_score)
    ax3.set_title('Spread Z-score')
    ax3.set_ylabel('Z-score')
    # Add standard deviation lines for trading signals
    ax3.axhline(2.0, color='red', linestyle='--')
    ax3.axhline(1.0, color='orange', linestyle='--')
    ax3.axhline(0.0, color='gray', linestyle='-')
    ax3.axhline(-1.0, color='orange', linestyle='--')
    ax3.axhline(-2.0, color='red', linestyle='--')
    ax3.grid(True)

    plt.xlabel('Date')
    plt.tight_layout()
    
    output_filename = f'kalman_analysis_{symbol1}_{symbol2}_{timeframe}.png'
    plt.savefig(output_filename)
    print(f"\n5. Generated analysis plot with Z-score: {output_filename}")

def main():
    """
    Main function to orchestrate the analysis of all asset pairs for a given timeframe.
    """
    parser = argparse.ArgumentParser(description='Perform Kalman Filter cointegration analysis for crypto pairs.')
    parser.add_argument('-t', '--timeframe', type=str, default='240m', help="The timeframe to analyze (e.g., '60m', '240m', 'd').")
    args = parser.parse_args()

    # Analyze only the pairs requested by the user
    asset_pairs = [('btc', 'sol'), ('eth', 'sol'), ('eth', 'xrp')]

    print(f"Starting Kalman Filter analysis for selected pairs on timeframe: {args.timeframe}")

    for pair in asset_pairs:
        symbol1, symbol2 = pair
        print(f"\n--------------------------------------------------------")
        try:
            analyze_pair_kalman(symbol1, symbol2, args.timeframe)
        except Exception as e:
            print(f"An unexpected error occurred while analyzing {pair} on {args.timeframe}: {e}")

    print("\n--------------------------------------------------------")
    print("All analyses complete.")

if __name__ == "__main__":
    main()