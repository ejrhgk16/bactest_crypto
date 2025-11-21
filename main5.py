from util import prepare_data_for_v7
from backtest7 import run_backtest_vortex_bb_v7
import matplotlib.pyplot as plt
from datetime import datetime

def print_trades_for_date(all_results, target_date_str):
    """특정 날짜에 발생(진입 또는 종료)한 모든 거래를 심볼별로 출력하는 함수"""
    try:
        target_date = datetime.strptime(target_date_str, '%Y-%m-%d').date()
    except ValueError:
        print("잘못된 날짜 형식입니다. YYYY-MM-DD 형식으로 입력해주세요.")
        return

    print(f"\n--- {target_date_str}의 거래 내역 ---")
    found_any_trades = False
    for result in all_results:
        symbol = result['symbol']
        trades_on_date = []
        for trade in result.get('trades', []):
            entry_time = trade.get('entry_time')
            exit_time = trade.get('exit_time')
            
            if (entry_time and entry_time.date() == target_date) or \
               (exit_time and exit_time.date() == target_date):
                trades_on_date.append(trade)

        print(f"\n--- {symbol} ---")
        if trades_on_date:
            found_any_trades = True
            for trade in trades_on_date:
                print(f"  - 포지션: {trade.get('position_type')}")
                print(f"    진입 시간: {trade.get('entry_time')}")
                print(f"    진입 가격: {trade.get('entry_price'):.4f}")
                if 'exit_time' in trade:
                    print(f"    종료 시간: {trade.get('exit_time')}")
                    print(f"    종료 가격: {trade.get('exit_price'):.4f}")
                    print(f"    수익: {trade.get('pnl'):.2f}")
                    print(f"    종료 이유: {trade.get('exit_reason')}")
                else:
                    print("    (포지션 종료되지 않음)")
                print("-" * 20)
        else:
            print(f"  해당 날짜에 {symbol} 거래 내역이 없습니다.")

    if not found_any_trades:
        print("\n모든 심볼에 대해 해당 날짜에 거래 내역이 없습니다.")


if __name__ == "__main__":
    # --- 백테스트 설정 ---
    symbols_to_process = ["BTC", "ETH"]  # 테스트할 심볼 리스트 , "SOL", "XRP"
    initial_capital = 10000.0
    backtest_start_date = "2021-01-01"  # 백테스트 시작 날짜 (YYYY-MM-DD)
    backtest_end_date = "2025-11-01"    # 백테스트 종료 날짜 (YYYY-MM-DD)
    
    # 볼린저밴드 표준편차 설정
    bollinger_entry_std_val = 1.0
    bollinger_entry_std_2_val = 2.0
    bollinger_entry_std_3_val = 3.0
    bollinger_stop_std_val = 4.0

    all_results = []

    for symbol in symbols_to_process:
        print(f"\n{'='*50}")
        print(f"Processing {symbol} for Vortex + ADX + BB Strategy v7")
        print(f"Period: {backtest_start_date} to {backtest_end_date}")
        print(f"--- DEBUG: main5.py passing: entry_std={bollinger_entry_std_val}, stop_std={bollinger_stop_std_val} ---")
        print(f"{'='*50}")

        # --- 데이터 준비 ---
        df_4h, df_1h = prepare_data_for_v7(
            symbol,
            start_date=backtest_start_date,
            end_date=backtest_end_date,
            bollinger_entry_std=bollinger_entry_std_val,
            bollinger_entry_std_2=bollinger_entry_std_2_val,
            bollinger_entry_std_3=bollinger_entry_std_3_val,
            bollinger_stop_std=bollinger_stop_std_val
        )

        if df_4h is not None and df_1h is not None:
            # --- 백테스트 실행 ---
            results = run_backtest_vortex_bb_v7(
                df_4h=df_4h,
                df_1h=df_1h,
                initial_capital=initial_capital,
                symbol=symbol,
                bollinger_entry_std=bollinger_entry_std_val,
                bollinger_entry_std_2=bollinger_entry_std_2_val,
                bollinger_entry_std_3=bollinger_entry_std_3_val,
                bollinger_stop_std=bollinger_stop_std_val
            )
            all_results.append(results)
        else:
            print(f"Skipping {symbol} due to missing data.")

    # --- 결과 요약 및 시각화 ---
    print("\n\n==================================================")
    print("          Overall Backtest Summary (Vortex + ADX + BB v7)")
    print("==================================================")

    plt.figure(figsize=(14, 8))

    for result in all_results:
        symbol = result['symbol']
        pnl_history = result['pnl_history']
        
        if pnl_history:
            timestamps = [item['timestamp'] for item in pnl_history]
            pnl_values = [item['pnl'] for item in pnl_history]
            plt.plot(timestamps, pnl_values, label=f'{symbol} PnL')

        print(f"\n--- {symbol} Summary ---")
        print(f"Total PnL: {result.get('total_pnl', 0):.2f}")
        print(f"Win Rate: {result.get('win_rate', 0):.2f}%")
        print(f"Total Trades: {len(result.get('trades', []))}")

    plt.title('Cumulative PnL (Vortex + ADX + BB Strategy v7)')
    plt.xlabel('Date')
    plt.ylabel('Cumulative PnL')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    # 그래프 이미지 파일로 저장
    plot_filename = 'backtest7_results.png'
    plt.savefig(plot_filename)
    print(f"\nCumulative PnL chart saved to {plot_filename}")

    print("\nAll requested symbols have been processed.")

    # --- 날짜별 거래 내역 조회 ---
    while True:
        date_input = input("\n조회할 날짜를 입력하세요 (YYYY-MM-DD) 또는 종료하려면 Enter를 누르세요: ")
        if not date_input:
            break
        print_trades_for_date(all_results, date_input)
