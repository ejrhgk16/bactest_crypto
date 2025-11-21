import pandas as pd
import pandas_ta as ta
import numpy as np

def calculate_indicators(df, bb_window=120, bb_std=1, adx_period=14):
    """
    볼린저 밴드, Alligator, ADX 지표를 계산합니다.
    볼린저 밴드는 직접 계산합니다.
    """
    # 1. 볼린저 밴드 (직접 계산)
    df['bb_middle'] = df['close'].rolling(window=bb_window).mean()
    df['bb_std'] = df['close'].rolling(window=bb_window).std(ddof=0)
    df['bb_upper'] = df['bb_middle'] + (df['bb_std'] * bb_std)
    df['bb_lower'] = df['bb_middle'] - (df['bb_std'] * bb_std)

    # 2. Alligator 지표 -> EMA로 변경
    # # 기존 Alligator 로직 (SMMA)
    # df['alligator_jaw'] = df['close'].ewm(alpha=1/13, adjust=False).mean().shift(8)
    # df['ema_10'] = df['close'].ewm(alpha=1/8, adjust=False).mean().shift(5)
    # df['ema_5'] = df['close'].ewm(alpha=1/5, adjust=False).mean().shift(3)

    # EMA 로직
    df['alligator_jaw'] = df.ta.ema(length=13, append=False)
    df['ema_10'] = df.ta.ema(length=10, append=False).shift(1)
    df['ema_5'] = df.ta.ema(length=5, append=False).shift(1)

    # 3. ADX 지표 (pandas_ta 사용)
    df.ta.adx(length=adx_period, append=True)
    
    df.dropna(inplace=True)
    return df

def run_backtest_v8(df, initial_capital=10000):
    """
    볼린저밴드 상단 돌파 및 ADX > 25시 진입, Alligator 지표를 이용한 분할 청산 전략 백테스트
    """
    print("--- Running Backtest v888 ---")
    
    TRADING_FEE = 0.0005 # 0.04%
    capital = initial_capital
    position_quantity = 0
    position_price = 0
    position_type = 'none' # 'long', 'short', 'none'
    entry_time = None
    partial_exit_done = False # 50% 분할 청산 여부
    trades = []
    pnl_history = []

    for i in range(1, len(df)):
        row = df.iloc[i]
        prev_row = df.iloc[i-1]

        # 진입 조건 확인
        if position_type == 'none':
            # 롱 진입 조건
            if prev_row['close'] > prev_row['bb_upper'] and prev_row[f'ADX_14'] > 20 and prev_row['close'] > prev_row['ema_10'] and prev_row['close'] > prev_row['ema_5']:
                position_quantity = (initial_capital * (1 - TRADING_FEE)) / row['open']
                position_price = row['open']
                entry_time = row['timestamp']
                partial_exit_done = False
                position_type = 'long'
                trades.append({
                    'entry_time': entry_time,
                    'entry_price': position_price,
                    'quantity': position_quantity,
                    'type': 'long'
                })
            # 숏 진입 조건
            elif prev_row['close'] < prev_row['bb_lower'] and prev_row[f'ADX_14'] > 20 and prev_row['close'] < prev_row['ema_10'] and prev_row['close'] < prev_row['ema_5']:
                position_quantity = (initial_capital * (1 - TRADING_FEE)) / row['open'] # 숏 포지션도 일단 동일하게 계산
                position_price = row['open']
                entry_time = row['timestamp']
                partial_exit_done = False
                position_type = 'short'
                trades.append({
                    'entry_time': entry_time,
                    'entry_price': position_price,
                    'quantity': position_quantity,
                    'type': 'short'
                })


        # 청산 조건 확인
        if position_type == 'long':
            # Determine which line is the 'first' exit target (closer to current price, below current price)
            # and which is the 'second' exit target (further from current price, below current price)
            first_exit_line = None
            second_exit_line = None
            first_exit_name = None
            second_exit_name = None

            # For long, price falls. So we look for lines below current price.
            # The higher line is the 'first' to be hit if price falls.
            if prev_row['ema_5'] > prev_row['ema_10'] :
                first_exit_line = prev_row['ema_5']
                first_exit_name = 'ema_5'
                second_exit_line = prev_row['ema_10']
                second_exit_name = 'ema_10'
            else:
                first_exit_line = prev_row['ema_10']
                first_exit_name = 'ema_10'
                second_exit_line = prev_row['ema_5']
                second_exit_name = 'ema_5'

            # 1. Check for Partial Exit
            if not partial_exit_done:
                if row['low'] <= first_exit_line: # Price falls to or below the first exit line
                    exit_price = first_exit_line
                    # Process partial exit PnL for the 50% quantity
                    pnl = (exit_price - position_price) * (position_quantity * 0.5) * (1 - TRADING_FEE)
                    capital += pnl

                    # Update trade record for partial exit
                    trade = trades[-1]
                    trade['partial_exit_time_1'] = row['timestamp']
                    trade['partial_exit_price_1'] = exit_price
                    trade['pnl_1'] = pnl
                    trade['partial_exit_line_name'] = first_exit_name

                    # Update position state
                    position_quantity *= 0.5 # Reduce quantity by 50%
                    partial_exit_done = True

            # 2. Check for Final Exit - can happen in the same candle
            if partial_exit_done and position_quantity > 0: # Ensure there's still a position
                if row['low'] <= second_exit_line: # Price falls to or below the second exit line
                    exit_price = second_exit_line
                    # Process final exit PnL for the remaining quantity
                    pnl = (exit_price - position_price) * position_quantity * (1 - TRADING_FEE)
                    capital += pnl

                    # Update trade record for final exit
                    trade = trades[-1]
                    trade['final_exit_time'] = row['timestamp']
                    trade['final_exit_price'] = exit_price
                    trade['pnl_final'] = pnl
                    trade['total_pnl'] = trade.get('pnl_1', 0) + trade.get('pnl_final', 0)
                    trade['final_exit_line_name'] = second_exit_name

                    # Reset position state
                    position_quantity = 0
                    position_price = 0
                    entry_time = None
                    partial_exit_done = False
                    position_type = 'none'

        if position_type == 'short':
            # Determine which line is the 'first' exit target (closer to current price, above current price)
            # and which is the 'second' exit target (further from current price, above current price)
            first_exit_line = None
            second_exit_line = None
            first_exit_name = None
            second_exit_name = None

            # For short, price rises. So we look for lines above current price.
            # The lower line is the 'first' to be hit if price rises.
            if prev_row['ema_5'] < prev_row['ema_10']:
                first_exit_line = prev_row['ema_5']
                first_exit_name = 'ema_5'
                second_exit_line = prev_row['ema_10']
                second_exit_name = 'ema_10'
            else:
                first_exit_line = prev_row['ema_10']
                first_exit_name = 'ema_10'
                second_exit_line = prev_row['ema_5']
                second_exit_name = 'ema_5'

            # 1. Check for Partial Exit
            if not partial_exit_done:
                if row['high'] >= first_exit_line: # Price rises to or above the first exit line
                    exit_price = first_exit_line
                    # Process partial exit PnL for the 50% quantity
                    pnl = (position_price - exit_price) * (position_quantity * 0.5) * (1 - TRADING_FEE)
                    capital += pnl
                    
                    # Update trade record for partial exit
                    trade = trades[-1]
                    trade['partial_exit_time_1'] = row['timestamp']
                    trade['partial_exit_price_1'] = exit_price
                    trade['pnl_1'] = pnl
                    trade['partial_exit_line_name'] = first_exit_name

                    # Update position state
                    position_quantity *= 0.5 # Reduce quantity by 50%
                    partial_exit_done = True

            # 2. Check for Final Exit - can happen in the same candle
            if partial_exit_done and position_quantity > 0: # Ensure there's still a position
                if row['high'] >= second_exit_line: # Price rises to or above the second exit line
                    exit_price = second_exit_line
                    # Process final exit PnL for the remaining quantity
                    pnl = (position_price - exit_price) * position_quantity * (1 - TRADING_FEE)
                    capital += pnl

                    # Update trade record for final exit
                    trade = trades[-1]
                    trade['final_exit_time'] = row['timestamp']
                    trade['final_exit_price'] = exit_price
                    trade['pnl_final'] = pnl
                    trade['total_pnl'] = trade.get('pnl_1', 0) + trade.get('pnl_final', 0)
                    trade['final_exit_line_name'] = second_exit_name

                    # Reset position state
                    position_quantity = 0
                    position_price = 0
                    entry_time = None
                    partial_exit_done = False
                    position_type = 'none'

        
        pnl_history.append({'timestamp': row['timestamp'], 'capital': capital})

    final_pnl = capital - initial_capital
    win_trades = len([t for t in trades if t.get('total_pnl', 0) > 0])
    loss_trades = len([t for t in trades if t.get('total_pnl', 0) <= 0])
    win_rate = (win_trades / len(trades) * 100) if trades else 0

    print("\n--- Backtest Results ---")
    print(f"Final Capital: {capital:.2f}")
    print(f"Total PnL: {final_pnl:.2f}")
    print(f"Total Trades: {len(trades)}")
    print(f"Win Rate: {win_rate:.2f}%")
    print(f"Wins: {win_trades}, Losses: {loss_trades}")
    
    return trades, pd.DataFrame(pnl_history)


