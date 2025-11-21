from util import load_data, add_dmi
from backtest2 import run_backtest_hedge
from backtest3 import run_backtest_session
import matplotlib.pyplot as plt
from datetime import timedelta, datetime
import pandas as pd
from util import fetch_and_save_symbol_data


if __name__ == "__main__":
    # --- 4시간봉 데이터 다운로드 ---
    print("--- 4시간봉 데이터 다운로드를 시작합니다. ---")
    symbols_to_fetch = ["BTC", "ETH", "SOL", "XRP"]
    for symbol in symbols_to_fetch:
        fetch_and_save_symbol_data(symbol=symbol, interval='240')
    print("--- 데이터 다운로드가 완료되었습니다. 프로그램을 종료합니다. ---")
    exit()

    symbols_to_process = ["BTC", "ETH"]
    initial_capital = 3000
    
    # 각 코인별 헷지 손실 제한 설정
    symbol_hedge_loss_caps = {
        "BTC": 0.25,  # -1%
        "ETH": 0.8,  # -2%
        "SOL": 3   # -3%
    }

    # 각 코인별 손절 퍼센티지 설정
    symbol_stop_loss_percentages = {
        "BTC": 1,  # -1% 손절
        "ETH": 2,  # -2% 손절
        "SOL": 3   # -3% 손절
    }

    #기준 옵션데이터
    symbolOptionData = {
        "BTC" : {
            "underlying_base" : 5000.0,
            "delta_base" : 0.5,
            "delta_increment" : 0.1,
            "delta_decay" : 0.01,
            "step_unit" : 500.0,
            "theta_per_hour" : 1,
            "premium" : 33.0

        },

        "ETH" : {
            "underlying_base" : 4000.0,
            "delta_base" : 0.5,
            "delta_increment" : 0.07,
            "delta_decay" : 0.01,
            "step_unit" : 25.0,
            "theta_per_hour" : 1.1,
            "premium" : 40.0
        }
    }

    all_hedge_results = []
    all_session_results = []
    all_hedge_results_reverse = []
    all_stoploss_results = []

    for symbol in symbols_to_process:
        print(f"\n{'='*50}")
        print(f"Processing {symbol} data for backtesting")
        print(f"{'='*50}")

        # --- 일봉 데이터 처리 (DMI 추가) ---
        dmi_df = load_data(symbol=symbol, interval="d")
        if dmi_df is None: continue
        dmi_length = 7 # DMI 길이 변경
        dmi_df_with_dmi = add_dmi(dmi_df, length=dmi_length)
        if dmi_df_with_dmi is None: continue
            # 5일 시가-종가 차이 백분율 평균 계산
        try:
            dmi_df_with_dmi['price_diff_percent'] = abs((dmi_df_with_dmi['close'] - dmi_df_with_dmi['open']) / dmi_df_with_dmi['open']) * 100
            dmi_df_with_dmi['5_day_avg_diff'] = dmi_df_with_dmi['price_diff_percent'].rolling(window=5).mean().shift(1)
            print("\n5일 시가-종가 차이 백분율 평균:")
            print(dmi_df_with_dmi[['timestamp', 'open', 'close', 'price_diff_percent', '5_day_avg_diff']].tail())
        except FileNotFoundError:
            print(f"\nWarning: Daily data file not found at {dmi_df_with_dmi}")
        except Exception as e:
            print(f"\nAn error occurred during the 5-day average calculation: {e}")


        # --- 5분봉 데이터 처리 (RSI 추가) ---
        five_min_df = load_data(symbol=symbol, interval="5")
        if five_min_df is None: continue

        five_min_df_with_rsi = add_rsi(five_min_df, 20, 20)
        if five_min_df_with_rsi is None: continue
        five_min_df_with_rsi_dmi = add_dmi2(five_min_df_with_rsi, 14)
        # five_min_df_with_ma = add_ma(five_min_df_with_rsi_dmi)

        # print(five_min_df_with_rsi_dmi.head(30))
        

        # --- 헷지 백테스팅 실행 (정방향) ---
        hedge_loss_cap_percentage = symbol_hedge_loss_caps[symbol]
        optionData = symbolOptionData[symbol]
        # hedge_result_forward = run_backtest_hedge(
        #     dmi_df_with_dmi, five_min_df_with_rsi_dmi, initial_capital, symbol, 
        #     hedge_loss_cap_percentage, dmi_length, 
        #     daily_loss_limit_percent=hedge_loss_cap_percentage, 
        #     reverse_dmi_logic=False,
        #     underlying_base=optionData['underlying_base'],
        #     delta_base=optionData['delta_base'],
        #     delta_increment=optionData['delta_increment'],
        #     delta_decay=optionData['delta_decay'],
        #     step_unit=optionData['step_unit'],
        #     theta_per_hour=optionData['theta_per_hour'],
        #     premium=optionData['premium']
        # )
        # all_hedge_results.append(hedge_result_forward)

        # --- 세션 백테스팅 실행 ---
        session_result = run_backtest_session(
            dmi_df_with_dmi, five_min_df_with_rsi_dmi, initial_capital, symbol, 
            hedge_loss_cap_percentage, dmi_length, 
            daily_loss_limit_percent=hedge_loss_cap_percentage, 
            reverse_dmi_logic=False,
            underlying_base=optionData['underlying_base'],
            delta_base=optionData['delta_base'],
            delta_increment=optionData['delta_increment'],
            delta_decay=optionData['delta_decay'],
            step_unit=optionData['step_unit'],
            theta_per_hour=optionData['theta_per_hour'],
            premium=optionData['premium']
        )
        all_session_results.append(session_result)

        # --- 헷지 백테스팅 실행 (역방향) ---
        # hedge_result_reverse = run_backtest_hedge(daily_df_with_dmi, five_min_df_with_rsi_dmi, initial_capital, symbol, hedge_loss_cap_percentage, dmi_length, reverse_dmi_logic=True)
        # all_hedge_results_reverse.append(hedge_result_reverse)

        # # --- 손절 백테스팅 실행 ---
        # stop_loss_percentage = symbol_stop_loss_percentages[symbol]
        # stoploss_result = run_backtest_stoploss(daily_df_with_dmi, five_min_df_with_rsi, initial_capital, symbol, stop_loss_percentage, dmi_length)
        # all_stoploss_results.append(stoploss_result)

    # --- 결과 요약 및 시각화 ---
    print("\n\n==================================================")
    print("              Overall Backtest Results")
    print("==================================================")

    plt.figure(figsize=(12, 7))

    for i in range(len(symbols_to_process)):
        # hedge_result_forward = all_hedge_results[i]
        session_result = all_session_results[i]

        # 헷지 전략 (정방향) 결과 플로팅
        # symbol_hedge = hedge_result_forward['symbol']
        # pnl_history_data_hedge_forward = hedge_result_forward['pnl_history']
        # timestamps_hedge_forward = [item['timestamp'] for item in pnl_history_data_hedge_forward]
        # pnl_values_hedge_forward = [item['pnl'] for item in pnl_history_data_hedge_forward]
        # plt.plot(timestamps_hedge_forward, pnl_values_hedge_forward, label=f'{symbol_hedge} Hedge PnL (Forward)')

        # 세션 전략 결과 플로팅
        symbol_session = session_result['symbol']
        pnl_history_data_session = session_result['pnl_history']
        timestamps_session = [item['timestamp'] for item in pnl_history_data_session]
        pnl_values_session = [item['pnl'] for item in pnl_history_data_session]
        plt.plot(timestamps_session, pnl_values_session, label=f'{symbol_session} Session PnL')

        # 헷지 전략 (역방향) 결과 플로팅
        # pnl_history_data_hedge_reverse = hedge_result_reverse['pnl_history']
        # timestamps_hedge_reverse = [item['timestamp'] for item in pnl_history_data_hedge_reverse]
        # pnl_values_hedge_reverse = [item['pnl'] for item in pnl_history_data_hedge_reverse]
        # plt.plot(timestamps_hedge_reverse, pnl_values_hedge_reverse, label=f'{symbol_hedge} Hedge PnL (Reverse)')

        # 각 전략별 상세 결과 출력
        # print(f"\n--- {symbol_hedge} Hedge Summary (Forward) ---")
        # print(f"Total PnL: {hedge_result_forward['total_pnl']:.2f}")
        # print(f"Win Rate: {hedge_result_forward['win_rate']:.2f}%")
        # print(f"Profit Factor: {hedge_result_forward['profit_factor']:.2f}")
        # print(f"  ADX < 25 Win Rate: {hedge_result_forward['adx_low_win_rate']:.2f}% (Trades: {hedge_result_forward['adx_low_trades']})")
        # print(f"  ADX >= 25 Win Rate: {hedge_result_forward['adx_high_win_rate']:.2f}% (Trades: {hedge_result_forward['adx_high_trades']})")

        print(f"\n--- {symbol_session} Session Summary ---")
        print(f"Total PnL: {session_result['total_pnl']:.2f}")
        print(f"Win Rate: {session_result['win_rate']:.2f}%")
        print(f"Profit Factor: {session_result['profit_factor']:.2f}")
        print(f"  ADX > 25 & ADX Incr. -> Win Rate: {session_result['win_rate_cond']:.2f}% | Profit Factor: {session_result['profit_factor_cond']:.2f} (Trades: {session_result['adx_cond_trades']})")
        print(f"  Other Conditions -> Win Rate: {session_result['win_rate_other']:.2f}% | Profit Factor: {session_result['profit_factor_other']:.2f} (Trades: {session_result['adx_other_trades']})")
        
        # print(f"\n--- {symbol_hedge} Hedge Summary (Reverse) ---")
        # print(f"Total PnL: {hedge_result_reverse['total_pnl']:.2f}")
        # print(f"Win Rate: {hedge_result_reverse['win_rate']:.2f}%")
        # print(f"Profit Factor: {hedge_result_reverse['profit_factor']:.2f}")
        # print(f"  ADX < 25 Win Rate: {hedge_result_reverse['adx_low_win_rate']:.2f}% (Trades: {hedge_result_reverse['adx_low_trades']})")
        # print(f"  ADX >= 25 Win Rate: {hedge_result_reverse['adx_high_win_rate']:.2f}% (Trades: {hedge_result_reverse['adx_high_trades']})")

        # 상세 승률 분석 (주말/평일, 시간대별) - 헷지 전략 (정방향)
        # print(f"\n--- {symbol_hedge} Hedge Detailed Win Rate Analysis (Forward) ---")
        # reconstructed_trades_hedge_forward = [t for t in hedge_result_forward['trades'] if t['type'] == 'trade_summary']
        
        weekday_wins_hedge_forward = 0
        weekday_total_hedge_forward = 0
        weekend_wins_hedge_forward = 0
        weekend_total_hedge_forward = 0

        # for trade in reconstructed_trades_hedge_forward:
        #     is_win = trade['pnl'] > 0
        #     if trade['entry_time'].weekday() < 5:
        #         weekday_total_hedge_forward += 1
        #         if is_win: weekday_wins_hedge_forward += 1
        #     else:
        #         weekend_total_hedge_forward += 1
        #         if is_win: weekend_wins_hedge_forward += 1
        
        # weekday_win_rate_hedge_forward = (weekday_wins_hedge_forward / weekday_total_hedge_forward * 100) if weekday_total_hedge_forward > 0 else 0
        # weekend_win_rate_hedge_forward = (weekend_wins_hedge_forward / weekend_total_hedge_forward * 100) if weekend_total_hedge_forward > 0 else 0

        # print(f"  Weekday Win Rate: {weekday_win_rate_hedge_forward:.2f}% (Trades: {weekday_total_hedge_forward})")
        # print(f"  Weekend Win Rate: {weekend_win_rate_hedge_forward:.2f}% (Trades: {weekend_total_hedge_forward})")

        # # --- 평균 이익률 및 손실률 계산 (Forward) ---
        # profit_rates_forward = []
        # loss_rates_forward = []
        # for trade in reconstructed_trades_hedge_forward:
        #     rate = (trade['pnl'] / initial_capital) * 100
        #     if trade['pnl'] > 0:
        #         profit_rates_forward.append(rate)
        #     else:
        #         loss_rates_forward.append(rate)

        # avg_profit_rate_forward = (sum(profit_rates_forward) / len(profit_rates_forward)) if profit_rates_forward else 0
        # avg_loss_rate_forward = (sum(loss_rates_forward) / len(loss_rates_forward)) if loss_rates_forward else 0

        # print(f"  Average Profit Rate: {avg_profit_rate_forward:.2f}%")
        # print(f"  Average Loss Rate: {avg_loss_rate_forward:.2f}%")

        # # --- 평균 보유 시간 계산 (Forward) ---
        # holding_times_forward = []
        # for trade in reconstructed_trades_hedge_forward:
        #     if trade.get('entry_time') and trade.get('exit_time'):
        #         holding_duration = trade['exit_time'] - trade['entry_time']
        #         holding_times_forward.append(holding_duration)
        
        # if holding_times_forward:
        #     average_holding_time_forward = sum(holding_times_forward, timedelta(0)) / len(holding_times_forward)
        # else:
        #     average_holding_time_forward = timedelta(0)
            
        # print(f"  Average Holding Time: {average_holding_time_forward}")

        # hourly_trades_hedge_forward = {h: {'wins': 0, 'total': 0} for h in range(24)}
        # for trade in reconstructed_trades_hedge_forward:
        #     is_win = trade['pnl'] > 0
        #     entry_hour = trade['entry_time'].hour
        #     hourly_trades_hedge_forward[entry_hour]['total'] += 1
        #     if is_win: hourly_trades_hedge_forward[entry_hour]['wins'] += 1
        
        # print("  Hourly Win Rates (Forward):")
        # for hour in range(24):
        #     total = hourly_trades_hedge_forward[hour]['total']
        #     wins = hourly_trades_hedge_forward[hour]['wins']
        #     hourly_win_rate = (wins / total * 100) if total > 0 else 0
        #     print(f"    Hour {hour:02d}: {hourly_win_rate:.2f}% (Trades: {total})")

    plt.title('Cumulative PnL Comparison (Hedge vs Session)')
    plt.xlabel('Date')
    plt.ylabel('Cumulative PnL')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.gcf().autofmt_xdate()
    
    plot_filename = '프로텍티드풋_세션전략_btc_1.5_7.png'
    plt.savefig(plot_filename)
    print(f"\nCumulative PnL chart saved to {plot_filename}")

    print("\nAll requested symbols have been processed.")

    # --- 거래 내역 조회 루프 ---
    all_trades_by_symbol = {res['symbol']: res['trades'] for res in all_session_results}

    while True:
        try:
            user_input = input("\nEnter a date to view trades (YYYY-MM-DD), or type 'q' to quit: ").strip()
            if user_input.lower() in ['q', 'quit', 'exit']:
                break

            target_date = datetime.strptime(user_input, '%Y-%m-%d').date()
            print(f"\n--- Trades for {target_date} ---")
            found_any_trades = False

            for symbol, trades in all_trades_by_symbol.items():
                symbol_has_trades_on_date = False
                for trade in trades:
                    if isinstance(trade.get('entry_time'), datetime) and trade['entry_time'].date() == target_date:
                        if not symbol_has_trades_on_date:
                            print(f"  Symbol: {symbol}")
                            symbol_has_trades_on_date = True
                            found_any_trades = True
                        print(f"    Entry: {trade['entry_time']} at {trade['entry_price']:.2f}, Exit: {trade['exit_time']} at {trade['exit_price']:.2f}, PnL: {trade['pnl']:.2f}, 5day_avg_diff: {trade.get('5_day_avg_diff', 'N/A')}")
            
            if not found_any_trades:
                print("  No trades found for this date.")

        except ValueError:
            print("Invalid date format. Please use YYYY-MM-DD.")
        except Exception as e:
            print(f"An error occurred: {e}")