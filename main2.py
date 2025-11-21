from util import load_data, add_dmi, add_ma
from backtest4 import run_backtest_dmi_adx
import matplotlib.pyplot as plt
import pandas as pd

if __name__ == "__main__":
    # --- 백테스트 설정 ---
    symbols_to_process = ["BTC", "ETH"]  # 테스트할 심볼 리스트
    interval = "240m"  # 1시간봉은 '60m', 4시간봉은 '240m'
    initial_capital = 10000.0

    # --- 전략 변수 (금액 기준) ---
    stop_loss_percentage = 2.0      # 2% 스탑로스
    initial_entry_dollars = 500.0  # 초기 진입 금액 (예: 1000 USDT)
    additional_entry_dollars = 500.0 # 추가 진입 금액
    max_additional_entries = 2       # 최대 추가 진입 횟수

    all_results = []

    for symbol in symbols_to_process:
        print(f"\n{'='*50}")
        print(f"Processing {symbol} data for backtesting (DMI/ADX Strategy with 20MA Filter)")
        print(f"{ '='*50}")

        # --- 데이터 로드 및 지표 추가 ---
        # 4시간봉 데이터 로드
        df_4h = load_data(symbol=symbol, interval=interval)
        if df_4h is None or df_4h.empty:
            print(f"Could not load 4h data for {symbol}.")
            continue

        # 일봉 데이터 로드 및 20일선 계산
        df_daily = load_data(symbol=symbol, interval="d")
        if df_daily is None or df_daily.empty:
            print(f"Could not load daily data for {symbol}.")
            continue
        
        df_daily_with_ma = add_ma(df_daily, length=20)
        
        # 4시간봉에 DMI/ADX 추가
        df_4h_with_indicators = add_dmi(df_4h, length=14)

        # 4시간봉 데이터에 일봉 20MA 값 합치기
        # merge_asof를 위해 timestamp 기준으로 데이터 정렬
        df_4h_with_indicators = df_4h_with_indicators.sort_values(by='timestamp')
        df_daily_with_ma = df_daily_with_ma.sort_values(by='timestamp')

        merged_df = pd.merge_asof(
            df_4h_with_indicators,
            df_daily_with_ma[['timestamp', 'MA_20']],
            on='timestamp',
            direction='backward' # 4시간봉 캔들에 가장 가까운 과거의 일봉 MA 값을 사용
        )

        if merged_df is not None:
            # --- 백테스트 실행 ---
            results = run_backtest_dmi_adx(
                df=merged_df,
                initial_capital=initial_capital,
                stop_loss_percentage=stop_loss_percentage,
                initial_entry_dollars=initial_entry_dollars,
                additional_entry_dollars=additional_entry_dollars,
                max_additional_entries=max_additional_entries,
                symbol=symbol
            )
            all_results.append(results)
        else:
            print(f"Failed to merge data for {symbol}.")

    # --- 결과 요약 및 시각화 ---
    print("\n\n==================================================")
    print("          Overall Backtest Summary (DMI/ADX + 20MA Filter)")
    print("==================================================")

    plt.figure(figsize=(14, 8))

    for result in all_results:
        symbol = result['symbol']
        pnl_history = result['pnl_history']
        
        timestamps = [item['timestamp'] for item in pnl_history]
        pnl_values = [item['pnl'] for item in pnl_history]
        
        plt.plot(timestamps, pnl_values, label=f'{symbol} PnL')

        print(f"\n--- {symbol} Summary ---")
        print(f"Total PnL: {result['total_pnl']:.2f}")
        print(f"Win Rate: {result['win_rate']:.2f}%")
        print(f"Profit Factor: {result['profit_factor']:.2f}")

    plt.title('Cumulative PnL (DMI/ADX Strategy - Dollar-based Entry)')
    plt.xlabel('Date')
    plt.ylabel('Cumulative PnL')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    # 그래프 이미지 파일로 저장
    plot_filename = 'backtest4_dmi_adx_dollar_based_results.png'
    plt.savefig(plot_filename)
    print(f"\nCumulative PnL chart saved to {plot_filename}")

    print("\nAll requested symbols have been processed.")
