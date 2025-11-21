import pandas as pd
from datetime import datetime, timedelta
import numpy as np
import math

# 백테스팅 함수 (옵션 PnL 로직 + 동적 프리미엄 적용)
def run_backtest_hedge(
    dmi_df: pd.DataFrame, 
    five_min_df: pd.DataFrame, 
    initial_capital: float, 
    symbol: str, 
    loss_cap_percentage: float, 
    dmi_length: int, 
    daily_loss_limit_percent: float, 
    reverse_dmi_logic: bool = False,
    underlying_base: float = 4450.0,
    delta_base: float = 0.1,
    delta_increment: float = 0.1,
    delta_decay: float = 0.01,
    step_unit: float = 4450.0,
    theta_per_hour: float = 0.01,
    premium: float = 40.0
):
    print(f"\n--- Running Backtest for {symbol} with Dynamic Premium Options PnL (in backtest2.py) ---")

    # 1. 데이터 준비 및 병합 (일봉 DMI 적용을 위해 merge_asof 사용)
    
    # merge_asof를 위해 timestamp 기준으로 데이터 정렬
    five_min_df = five_min_df.sort_values(by='timestamp')
    dmi_df = dmi_df.sort_values(by='timestamp') # 일봉 데이터

    prev_dmp_col = f'prev_DMP_{dmi_length}'
    prev_dmn_col = f'prev_DMN_{dmi_length}'
    prev_adx_col = f'prev_ADX_{dmi_length}'
    prev2_adx_col = f'prev2_ADX_{dmi_length}'

    # 각 5분봉에 가장 가까운 과거의 일봉 DMI 데이터를 연결
    merged_df = pd.merge_asof(
        five_min_df,
        dmi_df[['timestamp', prev_dmp_col, prev_dmn_col, prev_adx_col, prev2_adx_col]],
        on='timestamp',
        direction='backward'
    )
    # 일일 손익 계산을 위해 'date' 컬럼 추가
    merged_df['date'] = merged_df['timestamp'].dt.date

    # --- 옵션 PnL 계산 함수 ---
    def calc_option_pnl(entry_price, exit_price, is_long, holding_hours, actual_trade_premium, is_half=False):
        if entry_price == 0:
            return 0

        price_diff = (exit_price - entry_price) if is_long else (entry_price - exit_price)
        
        # 델타 계산
        step_count = math.floor(price_diff / step_unit) if step_unit > 0 else 0

        delta = delta_base + (delta_increment*step_count - step_count*delta_decay)*0.5
        delta = min(delta, 1.0)

        # 보유 기간에 대한 세타 손실 적용
        theta_loss = theta_per_hour * holding_hours
        if theta_loss > 20 :
            print(holding_hours)

        # PnL 계산
        pct_change = price_diff / entry_price
        pnl = pct_change * underlying_base * delta - theta_loss

        fee = 2.5
        pnl_pre = actual_trade_premium #pnl비교용

        if is_half:
            pnl *= 0.5
            fee *= 0.5
            pnl_pre *= 0.5

        # 최대 손실은 '실제 진입 프리미엄'으로 제한
        pnl = max(pnl, -pnl_pre)
        
        # 수수료 차감
        return pnl - fee

    # 백테스팅 변수 초기화
    capital = initial_capital
    position_type = 0
    position_size = 0
    initial_position_size = 0
    avg_entry_price = 0
    entry_time = None
    entry_adx = None
    current_trade_actual_premium = 0 # 현재 거래의 실제 진입 프리미엄 저장
    trade_count = 0
    win_trades = 0
    total_pnl = 0
    current_trade_pnl = 0
    pnl_history = []
    trades = []
    adx_low_trades, adx_low_wins, adx_high_trades, adx_high_wins = 0, 0, 0, 0

    # 일일 손실 제한 관련 변수
    current_day = None
    daily_pnl = 0.0
    
    def update_pnl(pnl_change):
        nonlocal total_pnl, capital, daily_pnl
        total_pnl += pnl_change
        capital += pnl_change
        daily_pnl += pnl_change

    def close_trade_summary(exit_time, pnl_of_last_action):
        nonlocal current_trade_pnl, win_trades, adx_low_trades, adx_low_wins, adx_high_trades, adx_high_wins
        nonlocal position_type, position_size, avg_entry_price, entry_time, entry_adx, initial_position_size, current_trade_actual_premium
        
        update_pnl(pnl_of_last_action)
        current_trade_pnl += pnl_of_last_action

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

        position_type, position_size, avg_entry_price, entry_time, current_trade_pnl, entry_adx, initial_position_size, current_trade_actual_premium = 0, 0, 0, None, 0, None, 0, 0

    # 2. 백테스팅 루프
    for i, row in merged_df.iterrows():
        if current_day != row['date']:
            current_day = row['date']
            daily_pnl = 0.0

        if pd.isna(row[prev_dmp_col]) or pd.isna(row[prev_dmn_col]) or pd.isna(row[prev2_adx_col]):
            pnl_history.append({'timestamp': row['timestamp'], 'pnl': total_pnl})
            continue
        
        rsi_value = row['RSI_20']
        current_price = row['close']
        is_inSession= (row['timestamp'].hour >= 8 and row['timestamp'].minute >= 1)

        # --- 포지션 관리 (익절, 청산) ---
        if position_type != 0:
            holding_hours = (row['timestamp'] - entry_time).total_seconds() / 3600
            is_long = position_type == 1

            # 1. 가격 기반 부분 익절
            if position_size == initial_position_size: 
                max_profit_price_long = avg_entry_price * (1 + (loss_cap_percentage * 1.2 / 100))
                max_profit_price_short = avg_entry_price * (1 - (loss_cap_percentage * 1.2 / 100))

                if is_long and row['high'] >= max_profit_price_long:
                    pnl = calc_option_pnl(avg_entry_price, max_profit_price_long, is_long, holding_hours, current_trade_actual_premium, is_half=True)
                    update_pnl(pnl)
                    current_trade_pnl += pnl
                    position_size /= 2 
                
                elif not is_long and row['low'] <= max_profit_price_short:
                    pnl = calc_option_pnl(avg_entry_price, max_profit_price_short, is_long, holding_hours, current_trade_actual_premium, is_half=True)
                    update_pnl(pnl)
                    current_trade_pnl += pnl
                    position_size /= 2 

            # 2. RSI 기반 전체 청산
            if (is_long and rsi_value > 70) or (not is_long and rsi_value < 30):
                pnl = calc_option_pnl(avg_entry_price, current_price, is_long, holding_hours, current_trade_actual_premium, is_half=(position_size != initial_position_size))
                close_trade_summary(row['timestamp'], pnl)
                continue

            # 3. EOD 청산 로직
            is_eod_candle = (row['timestamp'].hour == 23 and row['timestamp'].minute == 55)
            if is_eod_candle:
                pnl = calc_option_pnl(avg_entry_price, current_price, is_long, holding_hours, current_trade_actual_premium, is_half=(position_size != initial_position_size))
                close_trade_summary(row['timestamp'], pnl)
                continue


        # --- 포지션 진입 ---
        is_dmi_bullish_signal = row[prev_dmp_col] > row[prev_dmn_col] and is_inSession
        is_dmi_bearish_signal = row[prev_dmp_col] < row[prev_dmn_col] and is_inSession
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
            entry_condition = (is_bullish_dmi and rsi_value < 30) or (is_bearish_dmi and rsi_value > 70)
            if entry_condition:
                # 실제 진입 프리미엄 계산
                entry_time = row['timestamp']
                # sod_time = entry_time.replace(hour=0, minute=0, second=0, microsecond=0)
                # hours_from_sod = (entry_time - sod_time).total_seconds() / 3600
                # actual_premium = premium - (hours_from_sod * theta_per_hour)
                
                # if actual_premium <= 0: # 프리미엄이 0 이하면 진입 안함
                #     pnl_history.append({'timestamp': row['timestamp'], 'pnl': total_pnl})
                #     continue

                current_trade_actual_premium = premium
                position_size = 1 
                initial_position_size = position_size
                avg_entry_price = current_price
                entry_adx = row[prev_adx_col]
                trade_count += 1
                current_trade_pnl = 0
                position_type = 1 if (is_bullish_dmi and rsi_value < 30) else -1

        if position_type == 0:
             pnl_history.append({'timestamp': row['timestamp'], 'pnl': total_pnl})

    # 3. 백테스팅 종료 시 강제 청산
    if position_type != 0 and position_size > 0:
        holding_hours = (merged_df.iloc[-1]['timestamp'] - entry_time).total_seconds() / 3600
        final_pnl = calc_option_pnl(avg_entry_price, merged_df.iloc[-1]['close'], position_type == 1, holding_hours, current_trade_actual_premium, is_half=(position_size != initial_position_size))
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
    print(f"Win Rate: {win_rate:.2f}%")
    print(f"Total PnL: {total_pnl:.2f}")
    print(f"Profit Factor: {profit_factor:.2f}")

    return {
        'symbol': symbol, 'total_pnl': total_pnl, 'win_rate': win_rate, 'profit_factor': profit_factor,
        'pnl_history': pnl_history, 'trades': trades, 'adx_low_win_rate': adx_low_win_rate,
        'adx_low_trades': adx_low_trades, 'adx_high_win_rate': adx_high_win_rate, 'adx_high_trades': adx_high_trades
    }