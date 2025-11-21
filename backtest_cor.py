import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import itertools
from correlation_util import calculate_kalman_hedge_ratio, perform_adf_test
from statsmodels.tsa.stattools import coint

class DynamicPairTrader:
    def __init__(self, symbol1, symbol2, timeframe, initial_capital, entry_threshold, exit_threshold, stop_loss_threshold, commission_bps, coint_check_window, coint_check_p_value):
        # Asset & Strategy Params
        self.symbol1, self.symbol2 = symbol1, symbol2
        self.timeframe = timeframe
        self.initial_capital = initial_capital
        self.commission_rate = commission_bps / 10000.0
        
        # Trading Rules
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.stop_loss_threshold = stop_loss_threshold
        
        # Dynamic Filter Params
        self.coint_check_window = coint_check_window
        self.coint_check_p_value = coint_check_p_value
        
        self.df = None

    def _prepare_data(self):
        print(f"1. Preparing data for {self.symbol1}/{self.symbol2}...")
        try:
            path1 = f'data/{self.symbol1.lower()}_{self.timeframe}_data_2022_to_2025.csv'
            path2 = f'data/{self.symbol2.lower()}_{self.timeframe}_data_2022_to_2025.csv'
            df1 = pd.read_csv(path1, index_col='timestamp', parse_dates=True)['close'].rename(self.symbol1)
            df2 = pd.read_csv(path2, index_col='timestamp', parse_dates=True)['close'].rename(self.symbol2)
            df = pd.concat([df1, df2], axis=1).dropna()

            if len(df) < self.coint_check_window: return False

            df['hedge_ratio'] = calculate_kalman_hedge_ratio(df[self.symbol1], df[self.symbol2])
            df['spread'] = df[self.symbol1] - df['hedge_ratio'] * df[self.symbol2]
            zscore_window = 30
            df['z_score'] = (df['spread'] - df['spread'].rolling(window=zscore_window).mean()) / df['spread'].rolling(window=zscore_window).std()
            self.df = df.dropna()
            return True
        except FileNotFoundError as e:
            print(f"Error loading data: {e}")
            return False

    def run_backtest(self):
        if not self._prepare_data(): return
        print("2. Running backtest with Dynamic Cointegration Filter...")
        
        cash, asset1_shares, asset2_shares, position = self.initial_capital, 0.0, 0.0, 0
        portfolio_history, position_history = [], []

        for i in range(len(self.df)):
            price1 = self.df[self.symbol1].iloc[i]
            price2 = self.df[self.symbol2].iloc[i]
            hedge_ratio = self.df['hedge_ratio'].iloc[i]
            z_score = self.df['z_score'].iloc[i-1] if i > 0 else 0
            
            current_portfolio_value = cash + asset1_shares * price1 + asset2_shares * price2
            portfolio_history.append(current_portfolio_value)

            # 1. Check for Exit
            if position != 0 and (
                (position == 1 and z_score >= -self.exit_threshold) or (position == -1 and z_score <= self.exit_threshold) or \
                (position == 1 and z_score < -self.stop_loss_threshold) or (position == -1 and z_score > self.stop_loss_threshold)):
                
                cash += (asset1_shares * price1) + (asset2_shares * price2)
                cash -= (abs(asset1_shares) * price1 + abs(asset2_shares) * price2) * self.commission_rate
                asset1_shares, asset2_shares, position = 0.0, 0.0, 0

            # 2. Check for Entry
            elif position == 0:
                is_long_signal = z_score < -self.entry_threshold
                is_short_signal = z_score > self.entry_threshold

                if is_long_signal or is_short_signal:
                    # DYNAMIC FILTER: Check for cointegration on recent data before entering
                    if i >= self.coint_check_window:
                        recent_df = self.df.iloc[i - self.coint_check_window : i]
                        _, p_value, _ = coint(recent_df[self.symbol1], recent_df[self.symbol2])
                        
                        if p_value < self.coint_check_p_value: # If still cointegrated, proceed with trade
                            investment_value = current_portfolio_value * 0.5
                            if is_long_signal:
                                shares1 = investment_value / price1
                                shares2 = - (shares1 * hedge_ratio)
                                position = 1
                            else: # is_short_signal
                                shares1 = - (investment_value / price1)
                                shares2 = abs(shares1) * hedge_ratio
                                position = -1
                            
                            asset1_shares, asset2_shares = shares1, shares2
                            entry_value1 = abs(asset1_shares * price1)
                            entry_value2 = abs(asset2_shares * price2)
                            cash -= (entry_value1 - entry_value2) if position == 1 else (entry_value2 - entry_value1)
                            cash -= (entry_value1 + entry_value2) * self.commission_rate
            
            position_history.append(position)

        self.df['portfolio_value'] = portfolio_history
        self.df['position'] = position_history
        print("3. Backtest simulation complete.")

    def calculate_performance(self):
        if 'portfolio_value' not in self.df.columns: print("Run backtest first."); return
        print("4. Calculating performance...")
        returns = self.df['portfolio_value'].pct_change().dropna()
        total_return = (self.df['portfolio_value'].iloc[-1] / self.initial_capital) - 1
        annualized_factor = np.sqrt(252 * 24)
        sharpe_ratio = annualized_factor * returns.mean() / returns.std() if returns.std() != 0 else 0
        rolling_max = self.df['portfolio_value'].cummax()
        drawdown = self.df['portfolio_value'] / rolling_max - 1.0
        max_drawdown = drawdown.min()

        print("\n--- Backtest Results ---")
        print(f"Total Return: {total_return:.2%}")
        print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
        print(f"Max Drawdown: {max_drawdown:.2%}")

        fig, ax1 = plt.subplots(1, 1, figsize=(15, 7))
        ax1.plot(self.df.index, self.df['portfolio_value'])
        ax1.set_title(f'Portfolio Value Over Time for {self.symbol1}/{self.symbol2}')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.grid(True)
        plt.xlabel('Date')
        plt.tight_layout()
        output_filename = f'portfolio_backtest_{self.symbol1}_{self.symbol2}_{self.timeframe}.png'
        plt.savefig(output_filename)
        print(f"Generated backtest plot: {output_filename}")

if __name__ == '__main__':
    PAIRS_TO_TEST = [('eth', 'sol'), ('btc', 'sol'), ('eth', 'xrp')]
    TIMEFRAME = '60m'
    INITIAL_CAPITAL = 10000.0
    
    # Main Strategy Params
    ENTRY_THRESHOLD = 2.5
    EXIT_THRESHOLD = 0.0
    STOP_LOSS_THRESHOLD = 5.0
    COMMISSION_BPS = 0

    # Dynamic Filter Params
    COINT_CHECK_WINDOW = 90 # Look at last 90 hours of data for cointegration check
    COINT_CHECK_P_VALUE = 0.05 # p-value threshold to confirm cointegration

    for pair in PAIRS_TO_TEST:
        print(f"\n========================================================")
        print(f"--- Starting Backtest for {pair[0]}/{pair[1]} ---")
        
        backtester = DynamicPairTrader(
            symbol1=pair[0], symbol2=pair[1], timeframe=TIMEFRAME,
            initial_capital=INITIAL_CAPITAL, entry_threshold=ENTRY_THRESHOLD,
            exit_threshold=EXIT_THRESHOLD, stop_loss_threshold=STOP_LOSS_THRESHOLD,
            commission_bps=COMMISSION_BPS, coint_check_window=COINT_CHECK_WINDOW,
            coint_check_p_value=COINT_CHECK_P_VALUE
        )
        backtester.run_backtest()
        backtester.calculate_performance()
    
    print(f"\n========================================================")
    print("All requested backtests complete.")