import pandas as pd
import matplotlib.pyplot as plt
import backtest8
import util
import os
from datetime import datetime

def plot_results(all_pnl_history_dfs, all_symbols, strategy_name="Backtest v8"):
    """
    여러 백테스트 결과를 하나의 차트에 시각화하고 이미지로 저장합니다.
    """
    plt.figure(figsize=(14, 8))

    for pnl_history_df, symbol in zip(all_pnl_history_dfs, all_symbols):
        plt.plot(pnl_history_df['timestamp'], pnl_history_df['capital'], label=f'{symbol} Capital')

    plt.title(f'Combined {strategy_name} Backtest Results')
    plt.xlabel('Date')
    plt.ylabel('Capital')
    plt.legend()
    plt.grid(True)
    
    # 결과 이미지 저장
    if not os.path.exists('resultImg'):
        os.makedirs('resultImg')
    filename = f'resultImg/combined_{strategy_name}_results.png'
    plt.savefig(filename)
    print(f"Combined results plot saved to {filename}")
    plt.show()

def display_trades_for_date(trades_data, df_with_indicators, target_date_str, symbol):
    """
    특정 날짜의 거래 내역을 출력하고, 거래가 없으면 해당 날짜의 지표 값을 출력합니다.
    """
    print(f"\n--- Trades for {symbol} on {target_date_str} ---")
    target_date = pd.to_datetime(target_date_str).date()
    
    found_trades = []
    for trade in trades_data:
        if 'entry_time' in trade and pd.to_datetime(trade['entry_time']).date() == target_date:
            found_trades.append(trade)
        elif 'partial_exit_time_1' in trade and pd.to_datetime(trade['partial_exit_time_1']).date() == target_date:
            found_trades.append(trade)
        elif 'final_exit_time' in trade and pd.to_datetime(trade['final_exit_time']).date() == target_date:
            found_trades.append(trade)

    if found_trades:
        trades_df = pd.DataFrame(found_trades)
        print(trades_df.to_string())
    else:
        print(f"No trades found for {symbol} on {target_date_str}.")

    print(f"\n--- Indicator values for {symbol} on {target_date_str} ---")
    # 해당 날짜의 지표 값 출력
    date_filter = df_with_indicators['timestamp'].dt.date == target_date
    indicators_on_date = df_with_indicators[date_filter][[
        'timestamp', 'open', 'high', 'low', 'close',
        'bb_upper', 'bb_lower', 'ADX_14',
        'ema_5', 'ema_10'
    ]]
    print(f"DEBUG: indicators_on_date.empty = {indicators_on_date.empty}")
    if not indicators_on_date.empty:
        print(indicators_on_date.to_string())
    else:
        print(f"No indicator data available for {symbol} on {target_date_str}.")

if __name__ == '__main__':
    symbols = ['BTC', 'ETH', 'SOL', 'XRP'] # 여러 심볼 설정
    interval = '60' # 1시간봉 고정
    initial_capital = 10000

    # --- 백테스트 기간 설정 ---
    backtest_start_date = "2021-01-01"  # 백테스트 시작 날짜 (YYYY-MM-DD)
    backtest_end_date = "2025-12-30"    # 백테스트 종료 날짜 (YYYY-MM-DD)

    all_results = []
    all_pnl_history_dfs = []
    all_symbols_for_plot = []
    all_trades_data = {} # 심볼별 거래 내역 저장
    all_dfs_with_indicators = {} # 심볼별 지표 데이터프레임 저장

    for symbol in symbols:
        print(f"\n--- Running backtest for {symbol} from {backtest_start_date} to {backtest_end_date} ---")
        # 1. 데이터 로드 (전체 기간)
        df = util.load_data(symbol, interval)
        if df is None:
            print(f"Data loading failed for {symbol}. Skipping.")
            continue
        
        # 2. 지표 계산 (전체 기간 데이터에 대해)
        df_with_indicators = backtest8.calculate_indicators(df.copy())
        
        # 3. 백테스트 기간 필터링 (지표 계산 후)
        df_with_indicators['timestamp'] = pd.to_datetime(df_with_indicators['timestamp'])
        backtest_df = df_with_indicators[
            (df_with_indicators['timestamp'] >= backtest_start_date) & 
            (df_with_indicators['timestamp'] <= backtest_end_date)
        ].copy()

        if backtest_df.empty:
            print(f"No data available for the specified date range for {symbol}. Skipping.")
            continue

        all_dfs_with_indicators[symbol] = backtest_df # 필터링된 데이터프레임 저장
        
        # 4. 백테스트 실행 (필터링된 데이터로)
        trades, pnl_history_df = backtest8.run_backtest_v8(backtest_df, initial_capital)
        all_trades_data[symbol] = trades # 심볼별 거래 내역 저장
        
        # 결과 저장 및 플롯을 위한 데이터 수집
        final_capital = pnl_history_df['capital'].iloc[-1] if not pnl_history_df.empty else initial_capital
        total_pnl = final_capital - initial_capital
        win_rate = (len([t for t in trades if t.get('total_pnl', 0) > 0]) / len(trades) * 100) if trades else 0

        all_results.append({
            'symbol': symbol,
            'final_capital': final_capital,
            'total_pnl': total_pnl,
            'total_trades': len(trades),
            'win_rate': win_rate
        })
        all_pnl_history_dfs.append(pnl_history_df)
        all_symbols_for_plot.append(symbol)
    
    print("\n--- 모든 백테스트 요약 ---")
    summary_df = pd.DataFrame(all_results)
    print(summary_df.to_string())

    # 5. 모든 결과 시각화
    if all_pnl_history_dfs:
        plot_results(all_pnl_history_dfs, all_symbols_for_plot)

    # 6. 특정 날짜의 거래 내역 출력
    while True:
        date_input = input("\n거래 및 지표를 조회할 날짜를 입력하세요 (YYYY-MM-DD), 종료하려면 'q'를 입력하세요: ")
        if date_input.lower() == 'q':
            break
        try:
            datetime.strptime(date_input, '%Y-%m-%d')
            for symbol in symbols:
                display_trades_for_date(all_trades_data.get(symbol, []), all_dfs_with_indicators.get(symbol), date_input, symbol)
        except ValueError:
            print("잘못된 날짜 형식입니다. YYYY-MM-DD 형식으로 입력해주세요.")
