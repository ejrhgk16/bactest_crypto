import pandas as pd
from datetime import datetime, timedelta
import numpy as np

# 백테스팅 함수
def run_backtest_hedge(daily_df: pd.DataFrame, five_min_df: pd.DataFrame, initial_capital: float, symbol: str, loss_cap_percentage: float, dmi_length: int, daily_loss_limit_percent: float, reverse_dmi_logic: bool = False):
    print(f"\n--- Running Backtest for {symbol} (Loss Cap: -{loss_cap_percentage}%, Daily Loss Limit: -{daily_loss_limit_percent}%) ---")

    # 1. 데이터 준비 및 병합
    daily_df['date'] = daily_df['timestamp'].dt.date
    five_min_df['date'] = five_min_df['timestamp'].dt.date

    prev_dmp_col = f'prev_DMP_{dmi_length}'
    prev_dmn_col = f'prev_DMN_{dmi_length}'
    prev_adx_col = f'prev_ADX_{dmi_length}'
    prev2_adx_col = f'prev2_ADX_{dmi_length}'

    merged_df = pd.merge(
        five_min_df,
        daily_df[['date', prev_dmp_col, prev_dmn_col, prev_adx_col, prev2_adx_col]],
        on='date',
        how='left'
    )
    merged_df = merged_df.sort_values(by='timestamp').reset_index(drop=True)

    # 백테스팅 변수 초기화
    capital = initial_capital
    position_type = 0
    position_size = 0
    initial_position_size = 0
    avg_entry_price = 0
    entry_time = None
    entry_adx = None
    TRADE_FEE = 13
    trade_count = 0
    win_trades = 0
    total_pnl = 0
    current_trade_pnl = 0
    pnl_history = []
    trades = []
    isPlusToMinus_count = 0
    adx_low_trades, adx_low_wins, adx_high_trades, adx_high_wins = 0, 0, 0, 0

    # 일일 손실 제한 관련 변수
    current_day = None
    daily_pnl = 0.0
    trading_halted_today = False
    daily_loss_limit = - (initial_capital * daily_loss_limit_percent / 100)

    # PnL 및 거래 상태 업데이트 함수
    def update_pnl(pnl_change):
        nonlocal total_pnl, capital, daily_pnl
        total_pnl += pnl_change
        capital += pnl_change
        daily_pnl += pnl_change

    def close_trade_summary(exit_time, pnl_of_last_action):
        nonlocal current_trade_pnl, win_trades, adx_low_trades, adx_low_wins, adx_high_trades, adx_high_wins
        nonlocal position_type, position_size, avg_entry_price, entry_time, entry_adx, initial_position_size
        nonlocal trading_halted_today
        
        update_pnl(pnl_of_last_action)
        current_trade_pnl += pnl_of_last_action

        # if daily_pnl < daily_loss_limit and not trading_halted_today:
        #     trading_halted_today = True
        #     print(f"!!! Daily loss limit of {daily_loss_limit:.2f} reached on {current_day}. Trading halted for the day. !!!")

        if current_trade_pnl > 0: win_trades += 1

        if entry_adx is not None:
            if entry_adx < 25:
                adx_low_trades += 1
                if current_trade_pnl > 0: adx_low_wins += 1
            else:
                adx_high_trades += 1
                if current_trade_pnl > 0: adx_high_wins += 1
        
        trades.append({'type': 'trade_summary', 'entry_time': entry_time, 'exit_time': exit_time, 'pnl': current_trade_pnl})
        pnl_history.append({'timestamp': exit_time, 'pnl': total_pnl})

        position_type, position_size, avg_entry_price, entry_time, current_trade_pnl, entry_adx, initial_position_size = 0, 0, 0, None, 0, None, 0

    # 2. 백테스팅 루프
    for i, row in merged_df.iterrows():
        if current_day != row['date']:
            current_day = row['date']
            daily_pnl = 0.0
            trading_halted_today = False

        if pd.isna(row[prev_dmp_col]) or pd.isna(row[prev_dmn_col]) or pd.isna(row[prev2_adx_col]):
            pnl_history.append({'timestamp': row['timestamp'], 'pnl': total_pnl})
            continue
        
        # if trading_halted_today:
        #     pnl_history.append({'timestamp': row['timestamp'], 'pnl': total_pnl})
        #     continue

        rsi_value = row['RSI_20']
        current_price = row['close']

        # --- 포지션 관리 (익절, 청산) ---
        if position_type != 0:
            # 롱 포지션 청산 로직
            if position_type == 1:
                # 1. 가격 기반 부분 익절 (최대 수익률 도달 시)
                if position_size == initial_position_size: # 최초 1회만 실행
                    max_profit_price = avg_entry_price * (1 + (loss_cap_percentage * 1.2 / 100))
                    if row['high'] >= max_profit_price:
                        partial_size = position_size / 2
                        pnl = partial_size * (max_profit_price - avg_entry_price)
                        update_pnl(pnl)
                        current_trade_pnl += pnl
                        position_size -= partial_size

                # 2. RSI 기반 익절 (close 기준)
                # if position_size == initial_position_size and rsi_value >= 50:
                #     partial_size = position_size / 2
                #     pnl = partial_size * (current_price - avg_entry_price)
                #     max_loss = -(loss_cap_percentage / 100 * partial_size * avg_entry_price)
                #     if pnl < max_loss: pnl = max_loss
                #     update_pnl(pnl)
                #     current_trade_pnl += pnl
                    # position_size -= partial_size

                if rsi_value > 70:
                    pnl = position_size * (current_price - avg_entry_price)
                    max_loss = -(loss_cap_percentage / 100 * position_size * avg_entry_price)
                    if pnl < max_loss: pnl = max_loss
                    close_trade_summary(row['timestamp'], pnl)
                    continue

            # 숏 포지션 청산 로직
            elif position_type == -1:
                # 1. 가격 기반 부분 익절 (최대 수익률 도달 시)
                if position_size == initial_position_size: # 최초 1회만 실행
                    max_profit_price = avg_entry_price * (1 - (loss_cap_percentage * 1.2 / 100))
                    if row['low'] <= max_profit_price:
                        partial_size = position_size / 2
                        pnl = partial_size * (avg_entry_price - max_profit_price)
                        update_pnl(pnl)
                        current_trade_pnl += pnl
                        position_size -= partial_size

                # 2. RSI 기반 익절 (close 기준)
                # if position_size == initial_position_size and rsi_value <= 50:
                #     partial_size = position_size / 2
                #     pnl = partial_size * (avg_entry_price - current_price)
                #     max_loss = -(loss_cap_percentage / 100 * partial_size * avg_entry_price)
                #     if pnl < max_loss: pnl = max_loss
                #     update_pnl(pnl)
                #     current_trade_pnl += pnl
                #     position_size -= partial_size

                if rsi_value < 30:
                    pnl = position_size * (avg_entry_price - current_price)
                    max_loss = -(loss_cap_percentage / 100 * position_size * avg_entry_price)
                    if pnl < max_loss: pnl = max_loss
                    close_trade_summary(row['timestamp'], pnl)
                    continue
            
            # 3. EOD 청산 로직
            is_eod_candle = (row['timestamp'].hour == 23 and row['timestamp'].minute == 55)
            if is_eod_candle:
                pnl = position_size * (current_price - avg_entry_price) if position_type == 1 else position_size * (avg_entry_price - current_price)
                max_loss = -(loss_cap_percentage / 100 * position_size * avg_entry_price)
                if pnl < max_loss: pnl = max_loss
                close_trade_summary(row['timestamp'], pnl)
                continue

        # --- 포지션 진입 ---
        is_dmi_bullish_signal = row[prev_dmp_col] > row[prev_dmn_col]
        is_dmi_bearish_signal = row[prev_dmp_col] < row[prev_dmn_col]
        is_bullish_dmi, is_bearish_dmi = False, False

        if row[prev_adx_col] >= 20:
            if is_dmi_bullish_signal: is_bullish_dmi = True
            elif is_dmi_bearish_signal: is_bearish_dmi = True
        else:
            if row[prev_adx_col] > row[prev2_adx_col]:
                if is_dmi_bullish_signal: is_bullish_dmi = True
                elif is_dmi_bearish_signal: is_bearish_dmi = True
            elif row[prev_adx_col] < row[prev2_adx_col]:
                if is_dmi_bullish_signal: is_bearish_dmi = True
                elif is_dmi_bearish_signal: is_bullish_dmi = True

        if position_type == 0:
            #롱
            if is_bullish_dmi and rsi_value < 30:
                position_size = initial_capital / current_price
                initial_position_size = position_size
                avg_entry_price = current_price
                entry_time = row['timestamp']
                entry_adx = row[prev_adx_col]
                trade_count += 1
                update_pnl(-TRADE_FEE)
                current_trade_pnl = -TRADE_FEE
                position_type = 1

            #숏
            elif is_bearish_dmi and rsi_value > 70:
                position_size = initial_capital / current_price
                initial_position_size = position_size
                avg_entry_price = current_price
                entry_time = row['timestamp']
                entry_adx = row[prev_adx_col]
                trade_count += 1
                update_pnl(-TRADE_FEE)
                current_trade_pnl = -TRADE_FEE
                position_type = -1
        
        if position_type == 0:
             pnl_history.append({'timestamp': row['timestamp'], 'pnl': total_pnl})

    # 3. 백테스팅 종료 시 강제 청산
    if position_type != 0 and position_size > 0:
        final_pnl = position_size * (merged_df.iloc[-1]['close'] - avg_entry_price) if position_type == 1 else position_size * (avg_entry_price - merged_df.iloc[-1]['close'])
        
        max_loss = -(loss_cap_percentage / 100 * position_size * avg_entry_price)
        if final_pnl < max_loss: final_pnl = max_loss

        close_trade_summary(merged_df.iloc[-1]['timestamp'], final_pnl)

    # 4. 결과 계산 및 출력
    win_rate = (win_trades / trade_count * 100) if trade_count > 0 else 0
    adx_low_win_rate = (adx_low_wins / adx_low_trades * 100) if adx_low_trades > 0 else 0
    adx_high_win_rate = (adx_high_wins / adx_high_trades * 100) if adx_high_trades > 0 else 0
    total_gross_profit = sum(t['pnl'] for t in trades if t['pnl'] > 0)
    total_gross_loss = sum(t['pnl'] for t in trades if t['pnl'] < 0)
    profit_factor = abs(total_gross_profit / total_gross_loss) if total_gross_loss != 0 else np.inf

    print(f"Backtest for {symbol} completed.")
    print(f"Total Trades: {trade_count}")
    print(f"Win Rate: {win_rate:.2f}%\n")
    print(f"Total PnL: {total_pnl:.2f}")
    print(f"Profit Factor: {profit_factor:.2f}")
    print(f"수익이던 거래가 손실로전환 : {isPlusToMinus_count}")

    return {
        'symbol': symbol, 'total_pnl': total_pnl, 'win_rate': win_rate, 'profit_factor': profit_factor,
        'pnl_history': pnl_history, 'trades': trades, 'adx_low_win_rate': adx_low_win_rate,
        'adx_low_trades': adx_low_trades, 'adx_high_win_rate': adx_high_win_rate, 'adx_high_trades': adx_high_trades
    }
