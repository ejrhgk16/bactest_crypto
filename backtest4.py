import pandas as pd
import numpy as np

def run_backtest_dmi_adx(
    df: pd.DataFrame,
    initial_capital: float,
    stop_loss_percentage: float,
    initial_entry_dollars: float,
    additional_entry_dollars: float,
    max_additional_entries: int,
    symbol: str
):
    """
    DMI와 ADX를 사용한 백테스트 전략 함수 (금액 기준 진입, 트레일링 스탑)

    - 전략:
        - 롱 진입: +DI > -DI, ADX > 25, ADX 증가, 현재가 > 20일선
        - 숏 진입: -DI > +DI, ADX > 25, ADX 증가, 현재가 < 20일선
        - 추가 진입: 포지션 보유 중 ADX 증가 시. 추가 진입 시 스탑로스 갱신 (유리한 방향으로만)
        - 포지션 종료: ADX 감소 또는 스탑로스 도달 시
    """
    print(f"--- Running DMI/ADX Backtest for {symbol} (in backtest4.py) ---")

    # ADX 이전 값 칼럼 추가
    df['ADX_prev'] = df['ADX_14'].shift(1)

    # 백테스팅 변수 초기화
    capital = initial_capital
    position = 0  # 0: 없음, 1: 롱, -1: 숏
    position_size = 0 # 계약 수량
    avg_entry_price = 0
    total_entry_cost = 0 # 총 진입 비용
    additional_entries_count = 0
    current_stop_loss_price = 0 # 현재 스탑로스 가격
    
    trades = []
    total_pnl = 0
    win_trades = 0
    trade_count = 0
    pnl_history = []

    # 백테스팅 루프
    for i in range(1, len(df)):
        row = df.iloc[i]
        current_price = row['close']

        # --- 1. 포지션 종료 및 스탑로스 확인 ---
        if position != 0:
            pnl = 0
            exit_condition = False
            stop_loss_triggered = False

            # 스탑로스 확인
            if position == 1 and current_price <= current_stop_loss_price:
                stop_loss_triggered = True
            elif position == -1 and current_price >= current_stop_loss_price:
                stop_loss_triggered = True
            
            # ADX 상승세 둔화 시 종료
            if row['ADX_14'] <= row['ADX_prev']:
                exit_condition = True

            if stop_loss_triggered or exit_condition:
                if position == 1:
                    pnl = (current_price - avg_entry_price) * position_size
                else: # 숏
                    pnl = (avg_entry_price - current_price) * position_size
                
                total_pnl += pnl
                capital += pnl
                trade_count += 1
                if pnl > 0:
                    win_trades += 1

                trades.append({
                    'entry_time': entry_time,
                    'exit_time': row['timestamp'],
                    'position_type': 'Long' if position == 1 else 'Short',
                    'entry_price': avg_entry_price,
                    'exit_price': current_price,
                    'pnl': pnl,
                    'reason': 'Stop Loss' if stop_loss_triggered else 'ADX Trend End'
                })

                # 포지션 초기화
                position = 0
                position_size = 0
                avg_entry_price = 0
                total_entry_cost = 0
                additional_entries_count = 0
                current_stop_loss_price = 0

        # --- 2. 신규 진입 ---
        if position == 0:
            if pd.isna(row['MA_20']):
                pnl_history.append({'timestamp': row['timestamp'], 'pnl': total_pnl})
                continue

            is_long_signal = (row['DMP_14'] > row['DMN_14'] and row['ADX_14'] > 25 and 
                              row['ADX_14'] > row['ADX_prev'] )#and current_price > row['MA_20']
            is_short_signal = (row['DMN_14'] > row['DMP_14'] and row['ADX_14'] > 25 and 
                               row['ADX_14'] > row['ADX_prev'] )#and current_price < row['MA_20']

            if is_long_signal or is_short_signal:
                position = 1 if is_long_signal else -1
                entry_quantity = initial_entry_dollars / current_price
                
                position_size = entry_quantity
                avg_entry_price = current_price
                total_entry_cost = initial_entry_dollars
                entry_time = row['timestamp']
                additional_entries_count = 0

                # 초기 스탑로스 설정
                if position == 1:
                    current_stop_loss_price = avg_entry_price * (1 - stop_loss_percentage / 100)
                else:
                    current_stop_loss_price = avg_entry_price * (1 + stop_loss_percentage / 100)

        # --- 3. 추가 진입 (물타기) 및 스탑로스 갱신 ---
        elif position != 0 and additional_entries_count < max_additional_entries:
            if row['ADX_14'] > row['ADX_prev']:
                additional_quantity = additional_entry_dollars / current_price
                total_entry_cost += additional_entry_dollars
                position_size += additional_quantity
                avg_entry_price = total_entry_cost / position_size
                additional_entries_count += 1
                
                # 스탑로스 갱신 (Trailing Stop)
                if position == 1: # 롱 포지션
                    new_stop_loss = avg_entry_price * (1 - stop_loss_percentage / 100)
                    current_stop_loss_price = max(current_stop_loss_price, new_stop_loss)
                else: # 숏 포지션
                    new_stop_loss = avg_entry_price * (1 + stop_loss_percentage / 100)
                    current_stop_loss_price = min(current_stop_loss_price, new_stop_loss)

                trades.append({
                    'entry_time': row['timestamp'],
                    'position_type': 'Additional Entry',
                    'entry_price': current_price,
                    'size': additional_quantity
                })
        
        pnl_history.append({'timestamp': row['timestamp'], 'pnl': total_pnl})


    # --- 4. 결과 계산 및 출력 ---
    win_rate = (win_trades / trade_count * 100) if trade_count > 0 else 0
    total_gross_profit = sum(t['pnl'] for t in trades if 'pnl' in t and t['pnl'] > 0)
    total_gross_loss = sum(t['pnl'] for t in trades if 'pnl' in t and t['pnl'] < 0)
    profit_factor = abs(total_gross_profit / total_gross_loss) if total_gross_loss != 0 else np.inf

    print(f"\n--- Backtest Results for {symbol} ---")
    print(f"Initial Capital: {initial_capital:.2f}")
    print(f"Final Capital: {capital:.2f}")
    print(f"Total PnL: {total_pnl:.2f}")
    print("------------------------------------")
    print(f"Total Trades: {trade_count}")
    print(f"Win Rate: {win_rate:.2f}%")
    print(f"Profit Factor: {profit_factor:.2f}")
    print(f"Total Gross Profit: {total_gross_profit:.2f}")
    print(f"Total Gross Loss: {total_gross_loss:.2f}")
    print("------------------------------------")

    return {
        'symbol': symbol,
        'total_pnl': total_pnl,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'trades': trades,
        'pnl_history': pnl_history
    }
