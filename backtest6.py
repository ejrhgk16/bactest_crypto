import pandas as pd
import numpy as np
from datetime import datetime, timezone

def run_backtest_dmi_ma_bollinger_v6(
    df_4h: pd.DataFrame,
    df_1h: pd.DataFrame,
    initial_capital: float,
    symbol: str,
    bollinger_period: int = 120,
    bollinger_entry_std: float = 1.0,
    bollinger_stop_std: float = 2.0,
    ma_period_reentry: int = 120
):
    """
    DMI(4h)와 Bollinger Bands(1h, 120기간)를 사용한 백테스트 전략 함수.

    - 전략:
        - 방향 결정: 상위 시간봉(4h)의 DMI 지표
        - 진입: 1시간봉 120 이평선 기준 볼린저밴드 1 표준편차 하단(롱) 또는 상단(숏) 터치
        - 손절: 1시간봉 120 이평선 기준 볼린저밴드 2 표준편차
        - 익절: 1시간봉 120 이평선 기준 볼린저밴드 1 표준편차 반대편 밴드
        - 재진입: 손절 후, 1시간봉 종가가 120 이평선 위(롱) 또는 아래(숏)에 있을 때 재진입 허용
    """
    print(f"--- Running DMI + MA Bollinger Backtest v6 for {symbol} (in backtest6.py) ---")

    # 백테스팅 변수 초기화
    capital = initial_capital
    position = 0  # 0: 없음, 1: 롱, -1: 숏
    position_size = 0
    entry_price = 0
    stop_loss_price = 0
    last_exit_was_stop_loss = False # 손절 직후 재진입 방지 플래그
    direction_of_last_stop_loss = 0 # 마지막 손절 방향 (1: 롱, -1: 숏)
    
    limit_order_fee_rate = 0.0002
    market_order_fee_rate = 0.0004

    trades = []
    total_pnl = 0
    win_trades = 0
    trade_count = 0
    pnl_history = []

    re_entry_allowed = True
    log_counter = 0 # Initialize log_counter outside the loop

    # 1시간봉 데이터 기준으로 루프 실행
    for i in range(1, len(df_1h)):
        h1_row = df_1h.iloc[i]

        # 지표 값 가져오기 (이전 봉 기준)
        bbu_entry = h1_row[f'prev_BBU_{bollinger_period}_{bollinger_entry_std}']
        bbl_entry = h1_row[f'prev_BBL_{bollinger_period}_{bollinger_entry_std}']
        bbu_stop = h1_row[f'prev_BBU_{bollinger_period}_{bollinger_stop_std}']
        bbl_stop = h1_row[f'prev_BBL_{bollinger_period}_{bollinger_stop_std}']
        prev_ma_reentry = h1_row[f'prev_MA_{ma_period_reentry}']

        # --- 1. 포지션 종료 확인 ---
        if position != 0:
            exit_reason = None
            pnl = 0
            exit_price = 0

            if position == 1: # 롱 포지션 종료
                if h1_row['low'] <= stop_loss_price:
                    exit_reason = "Stop Loss"
                    exit_price = stop_loss_price
                    pnl = (exit_price - entry_price) * position_size

                    last_exit_was_stop_loss = True
                    re_entry_allowed = False
                    direction_of_last_stop_loss = 1

                elif h1_row['high'] >= bbu_entry:
                    exit_reason = "Take Profit"
                    exit_price = bbu_entry
                    pnl = (exit_price - entry_price) * position_size
                    last_exit_was_stop_loss = False
                    re_entry_allowed = True
                    direction_of_last_stop_loss = 0

            
            elif position == -1: # 숏 포지션 종료
                if h1_row['high'] >= stop_loss_price:
                    exit_reason = "Stop Loss"
                    exit_price = stop_loss_price
                    pnl = (entry_price - exit_price) * position_size

                    last_exit_was_stop_loss = True
                    re_entry_allowed = False
                    direction_of_last_stop_loss = -1

                elif h1_row['low'] <= bbl_entry:
                    exit_reason = "Take Profit"
                    exit_price = bbl_entry
                    pnl = (entry_price - exit_price) * position_size
                    last_exit_was_stop_loss = False
                    direction_of_last_stop_loss = 0


            if exit_reason:
                exit_fee = 0
                if exit_reason == "Stop Loss":
                    exit_fee = exit_price * position_size * market_order_fee_rate
                elif exit_reason == "Take Profit":
                    exit_fee = exit_price * position_size * limit_order_fee_rate

                capital -= exit_fee
                pnl -= exit_fee

                total_pnl += pnl
                capital += pnl
                trade_count += 1
                if pnl > 0: win_trades += 1

                if trades:
                    trades[-1].update({
                        'exit_time': h1_row['timestamp'],
                        'exit_price': exit_price,
                        'pnl': pnl,
                        'exit_reason': exit_reason,
                        'fee': trades[-1].get('fee', 0) + exit_fee
                    })
                
                position = 0 # 포지션 종료

        # --- 2. 신규 진입 ---
        if position == 0:
            h4_row_slice = df_4h[df_4h['timestamp'] <= h1_row['timestamp']]
            if h4_row_slice.empty:
                pnl_history.append({'timestamp': h1_row['timestamp'], 'pnl': total_pnl})
                continue
            h4_row = h4_row_slice.iloc[-1]

            dmp = h4_row['prev_DMP_14']
            dmn = h4_row['prev_DMN_14']
            adx = h4_row['prev_ADX_14']

            common_signal = ((adx >10) and (abs(dmp - dmn) > 5))

            is_long_signal = (dmp > dmn)
            is_short_signal = (dmn > dmp)

                        # --- 특정 날짜/시간 범위에 대한 로그 조건 --- #

            log_target_date = datetime(2025, 7, 7, tzinfo=timezone.utc).date()

            if h1_row['timestamp'].date() == log_target_date:

                print(f"\n--- Debugging Entry on {h1_row['timestamp']} ---")

                print(f"  common_signal: {common_signal}")

                print(f"  is_long_signal: {is_long_signal}")

                print(f"  is_short_signal: {is_short_signal}")

                print(f"  ADX: {adx:.2f}, DMP: {dmp:.2f}, DMN: {dmn:.2f}")

                print(f"  last_exit_was_stop_loss: {last_exit_was_stop_loss}")

                print(f"  re_entry_allowed: {re_entry_allowed}")

                if last_exit_was_stop_loss:

                    print(f"    (Re-entry check) h1_row[close]: {h1_row['close']:.4f}, prev_ma_reentry: {prev_ma_reentry:.4f}")

                print(f"  (Long Entry Check) h1_row[low]: {h1_row['low']:.4f}, bbl_entry: {bbl_entry:.4f} -> {h1_row['low'] <= bbl_entry}")

                print(f"  (Short Entry Check) h1_row[high]: {h1_row['high']:.4f}, bbu_entry: {bbu_entry:.4f} -> {h1_row['high'] >= bbu_entry}")

                print("------------------------------------")

            # --- 로그 조건 끝 --- #

            if not common_signal:
                pnl_history.append({'timestamp': h1_row['timestamp'], 'pnl': total_pnl})
                continue

            # 신호가 바뀌었으면 재진입 제한 해제
            if last_exit_was_stop_loss:
                if (is_long_signal and direction_of_last_stop_loss == -1) or \
                   (is_short_signal and direction_of_last_stop_loss == 1):
                    last_exit_was_stop_loss = False
                    re_entry_allowed = True
                    direction_of_last_stop_loss = 0

            # 손절 후 재진입 조건 확인
            
            if last_exit_was_stop_loss:
                if is_long_signal and h1_row['close'] > prev_ma_reentry:
                    re_entry_allowed = True
                    last_exit_was_stop_loss = False
                    direction_of_last_stop_loss = 0
                    continue
                if is_short_signal and h1_row['close'] < prev_ma_reentry:
                    re_entry_allowed = True
                    last_exit_was_stop_loss = False
                    direction_of_last_stop_loss = 0
                    continue

            if re_entry_allowed:
                if is_long_signal and h1_row['low'] <= bbl_entry:
                    entry_price = bbl_entry
                    take_profit_target_at_entry = bbu_entry
                    stop_loss_price = bbl_stop

                    risk_per_share = abs(entry_price - stop_loss_price)
                    if risk_per_share == 0: continue

                    risk_dollars = initial_capital * 0.02
                    if adx > 30:
                        risk_dollars = (initial_capital * 0.02) * 1.5
                    position_size = risk_dollars / risk_per_share

                    entry_fee = entry_price * position_size * limit_order_fee_rate
                    capital -= entry_fee

                    position = 1
                    last_exit_was_stop_loss = False
                    direction_of_last_stop_loss = 0
                    trades.append({
                        'entry_time': h1_row['timestamp'],
                        'position_type': 'Long',
                        'entry_price': entry_price,
                        'stop_loss': stop_loss_price,
                        'take_profit_at_entry': take_profit_target_at_entry,
                        'size': position_size,
                        'fee': entry_fee,
                        'adx_at_entry': adx
                    })

                    # --- 진입 봉에서 즉시 종료 확인 ---
                    exit_reason = None
                    pnl = 0
                    exit_price = 0

                    # 손절 우선 확인
                    if h1_row['low'] <= stop_loss_price:
                        exit_reason = "Stop Loss (Same Candle)"
                        exit_price = stop_loss_price
                        pnl = (exit_price - entry_price) * position_size
                        last_exit_was_stop_loss = True
                        re_entry_allowed = False
                        direction_of_last_stop_loss = 1
                    # 익절 확인
                    elif h1_row['high'] >= take_profit_target_at_entry:
                        exit_reason = "Take Profit (Same Candle)"
                        exit_price = take_profit_target_at_entry
                        pnl = (exit_price - entry_price) * position_size
                        last_exit_was_stop_loss = False
                        re_entry_allowed = True
                        direction_of_last_stop_loss = 0

                    if exit_reason:
                        exit_fee = 0
                        if "Stop Loss" in exit_reason:
                            exit_fee = exit_price * position_size * market_order_fee_rate
                        elif "Take Profit" in exit_reason:
                            exit_fee = exit_price * position_size * limit_order_fee_rate

                        capital -= exit_fee
                        pnl -= exit_fee

                        total_pnl += pnl
                        capital += pnl
                        trade_count += 1
                        if pnl > 0: win_trades += 1

                        if trades:
                            trades[-1].update({
                                'exit_time': h1_row['timestamp'],
                                'exit_price': exit_price,
                                'pnl': pnl,
                                'exit_reason': exit_reason,
                                'fee': trades[-1].get('fee', 0) + exit_fee
                            })

                        position = 0 # 포지션 즉시 종료

                elif is_short_signal and h1_row['high'] >= bbu_entry:
                    entry_price = bbu_entry
                    take_profit_target_at_entry = bbl_entry
                    stop_loss_price = bbu_stop

                    risk_per_share = abs(entry_price - stop_loss_price)
                    if risk_per_share == 0: continue

                    risk_dollars = initial_capital * 0.02
                    if adx > 30:
                        risk_dollars = (initial_capital * 0.02) * 1.5
                    position_size = risk_dollars / risk_per_share

                    entry_fee = entry_price * position_size * limit_order_fee_rate
                    capital -= entry_fee

                    position = -1
                    last_exit_was_stop_loss = False
                    direction_of_last_stop_loss = 0
                    trades.append({
                        'entry_time': h1_row['timestamp'],
                        'position_type': 'Short',
                        'entry_price': entry_price,
                        'stop_loss': stop_loss_price,
                        'take_profit_at_entry': take_profit_target_at_entry,
                        'size': position_size,
                        'fee': entry_fee,
                        'adx_at_entry': adx
                    })

                    # --- 진입 봉에서 즉시 종료 확인 ---
                    exit_reason = None
                    pnl = 0
                    exit_price = 0

                    # 손절 우선 확인
                    if h1_row['high'] >= stop_loss_price:
                        exit_reason = "Stop Loss (Same Candle)"
                        exit_price = stop_loss_price
                        pnl = (entry_price - exit_price) * position_size
                        last_exit_was_stop_loss = True
                        direction_of_last_stop_loss = -1
                        re_entry_allowed = False
                    # 익절 확인
                    elif h1_row['low'] <= take_profit_target_at_entry:
                        exit_reason = "Take Profit (Same Candle)"
                        exit_price = take_profit_target_at_entry
                        pnl = (entry_price - exit_price) * position_size
                        last_exit_was_stop_loss = False
                        direction_of_last_stop_loss = 0
                        re_entry_allowed = True

                    if exit_reason:
                        exit_fee = 0
                        if "Stop Loss" in exit_reason:
                            exit_fee = exit_price * position_size * market_order_fee_rate
                        elif "Take Profit" in exit_reason:
                            exit_fee = exit_price * position_size * limit_order_fee_rate

                        capital -= exit_fee
                        pnl -= exit_fee

                        total_pnl += pnl
                        capital += pnl
                        trade_count += 1
                        if pnl > 0: win_trades += 1

                        if trades:
                            trades[-1].update({
                                'exit_time': h1_row['timestamp'],
                                'exit_price': exit_price,
                                'pnl': pnl,
                                'exit_reason': exit_reason,
                                'fee': trades[-1].get('fee', 0) + exit_fee
                            })

                        position = 0 # 포지션 즉시 종료

        pnl_history.append({'timestamp': h1_row['timestamp'], 'pnl': total_pnl})

    # --- 4. 결과 계산 및 출력 ---
    win_rate = (win_trades / trade_count * 100) if trade_count > 0 else 0

    # ADX별 승률 계산
    high_adx_trades = 0
    high_adx_wins = 0
    low_adx_trades = 0
    low_adx_wins = 0

    for trade in trades:
        if 'pnl' in trade: # Ensure the trade was closed
            if trade.get('adx_at_entry', 0) > 30:
                high_adx_trades += 1
                if trade['pnl'] > 0:
                    high_adx_wins += 1
            else:
                low_adx_trades += 1
                if trade['pnl'] > 0:
                    low_adx_wins += 1
    
    high_adx_win_rate = (high_adx_wins / high_adx_trades * 100) if high_adx_trades > 0 else 0
    low_adx_win_rate = (low_adx_wins / low_adx_trades * 100) if low_adx_trades > 0 else 0


    print(f"\n--- Backtest Results for {symbol} ---")
    print(f"Final Capital: {capital:.2f}")
    print(f"Total PnL: {total_pnl:.2f}")
    print(f"Total Trades: {trade_count}")
    print(f"Win Rate: {win_rate:.2f}%")
    print(f"  - ADX > 30 Win Rate: {high_adx_win_rate:.2f}% ({high_adx_wins}/{high_adx_trades})")
    print(f"  - ADX <= 30 Win Rate: {low_adx_win_rate:.2f}% ({low_adx_wins}/{low_adx_trades})")
    print("------------------------------------")

    return {
        'symbol': symbol,
        'total_pnl': total_pnl,
        'win_rate': win_rate,
        'trades': trades,
        'pnl_history': pnl_history
    }
