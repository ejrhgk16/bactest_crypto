import pandas as pd
import numpy as np
from datetime import datetime, timezone

def run_backtest_vortex_bb_v7(
    df_4h: pd.DataFrame,
    df_1h: pd.DataFrame,
    initial_capital: float,
    symbol: str,
    bollinger_period: int = 120,
    bollinger_entry_std: float = 1.0, # 1차 진입 표준편차
    bollinger_entry_std_2: float = 2.0, # 2차 진입 표준편차
    bollinger_entry_std_3: float = 3.0, # 3차 진입 표준편차
    bollinger_stop_std: float = 4.0, # 최종 손절 표준편차
    ma_period_reentry: int = 120,
    dmi_period: int = 14,
    vortex_period: int = 14
):
    """
    Vortex(4h)와 ADX(4h), Bollinger Bands(1h)를 사용한 백테스트 전략 함수 (스케일링 인).

    - 전략:
        - 방향 결정: 상위 시간봉(4h)의 Vortex 지표 (VI+ > VI-)
        - 추세 필터: 상위 시간봉(4h)의 ADX > 20
        - 진입:
            - 1차: 1시간봉 종가 기준 볼린저밴드 1 표준편차 하단(롱) 또는 상단(숏) 터치
            - 2차: 1시간봉 종가 기준 볼린저밴드 2 표준편차 하단(롱) 또는 상단(숏) 터치 (추가 진입)
            - 3차: 1시간봉 종가 기준 볼린저밴드 3 표준편차 하단(롱) 또는 상단(숏) 터치 (추가 진입)
        - 손절: 1시간봉 120 이평선 기준 볼린저밴드 4 표준편차
        - 익절: 1시간봉 120 이평선 기준 볼린저밴드 1 표준편차 반대편 밴드
        - 재진입: 손절 후, 1시간봉 종가가 120 이평선 위(롱) 또는 아래(숏)에 있을 때 재진입 허용
    """
    print(f"--- Running Vortex + ADX + BB Backtest v7 for {symbol} (in backtest7.py) ---")

    # 백테스팅 변수 초기화
    capital = initial_capital
    current_quantity = 0  # 현재 보유 수량 (0이면 포지션 없음)
    position_direction = 0 # 0: 없음, 1: 롱, -1: 숏
    avg_entry_price = 0  # 평균 진입 가격
    current_stop_loss_price = 0 # 현재 포지션의 손절가
    current_take_profit_price = 0 # 현재 포지션의 익절가 (매 봉마다 동적으로 업데이트)
    fixed_stop_loss_price = 0 # 초기 진입 시 고정되는 손절가
    fixed_bbl_entry2_price = 0 # 2차 진입 하단 밴드 고정 가격
    fixed_bbu_entry2_price = 0 # 2차 진입 상단 밴드 고정 가격
    fixed_bbl_entry3_price = 0 # 3차 진입 하단 밴드 고정 가격
    fixed_bbu_entry3_price = 0 # 3차 진입 상단 밴드 고정 가격
    
    last_exit_was_stop_loss = False
    direction_of_last_stop_loss = 0 # 마지막 손절이 났을 때의 포지션 방향 (재진입 제한 목적)
    last_entry_band_std = 0 # 마지막으로 진입한 표준편차 밴드 (스케일링인 단계 추적)
    total_fees_paid = 0 # 이 포지션 전체에 대한 누적 수수료
    
    limit_order_fee_rate = 0.0002
    market_order_fee_rate = 0.0004

    trades = []
    total_pnl = 0
    win_trades = 0
    trade_count = 0
    pnl_history = []

    re_entry_allowed = True

    # H1 밴드/MA 컬럼 이름 정의
    bbl_entry_col = f'prev_BBL_{bollinger_period}_{bollinger_entry_std}'
    bbu_entry_col = f'prev_BBU_{bollinger_period}_{bollinger_entry_std}'
    bbl_entry2_col = f'prev_BBL_{bollinger_period}_{bollinger_entry_std_2}'
    bbu_entry2_col = f'prev_BBU_{bollinger_period}_{bollinger_entry_std_2}'
    bbl_entry3_col = f'prev_BBL_{bollinger_period}_{bollinger_entry_std_3}'
    bbu_entry3_col = f'prev_BBU_{bollinger_period}_{bollinger_entry_std_3}'
    bbl_stop_col = f'prev_BBL_{bollinger_period}_{bollinger_stop_std}'
    bbu_stop_col = f'prev_BBU_{bollinger_period}_{bollinger_stop_std}'
    ma_reentry_col = f'prev_MA_{ma_period_reentry}'

    # 1시간봉 데이터 기준으로 루프 실행
    for i in range(1, len(df_1h)):
        h1_row = df_1h.iloc[i]
        current_timestamp = h1_row['timestamp']
        current_close = h1_row['close']

        # 지표 값 가져오기 (이전 봉 기준)
        bbl_entry = h1_row[bbl_entry_col]
        bbu_entry = h1_row[bbu_entry_col]
        bbl_entry2 = h1_row[bbl_entry2_col]
        bbu_entry2 = h1_row[bbu_entry2_col]
        bbl_entry3 = h1_row[bbl_entry3_col]
        bbu_entry3 = h1_row[bbu_entry3_col]
        bbl_stop = h1_row[bbl_stop_col]
        bbu_stop = h1_row[bbu_stop_col]
        prev_ma_reentry = h1_row[ma_reentry_col]

        # --- 1. 포지션 종료 확인 ---
        if position_direction != 0: # 포지션을 가지고 있을 때만 종료 확인
            exit_reason = None
            exit_price = 0

            # 익절가는 매 봉마다 동적으로 업데이트
            if position_direction == 1: # 롱 포지션
                current_take_profit_price = bbu_entry # 롱 익절가는 1차 진입 BBU
            elif position_direction == -1: # 숏 포지션
                current_take_profit_price = bbl_entry # 숏 익절가는 1차 진입 BBL

            if position_direction == 1: # 롱 포지션
                if h1_row['low'] <= fixed_stop_loss_price: # 손절 조건
                    exit_reason = "Stop Loss"
                    exit_price = fixed_stop_loss_price
                elif h1_row['high'] >= current_take_profit_price: # 익절 조건 (1차 진입 밴드 반대편)
                    exit_reason = "Take Profit"
                    exit_price = current_take_profit_price

            elif position_direction == -1: # 숏 포지션
                if h1_row['high'] >= fixed_stop_loss_price: # 손절 조건
                    exit_reason = "Stop Loss"
                    exit_price = fixed_stop_loss_price
                elif h1_row['low'] <= current_take_profit_price: # 익절 조건
                    exit_reason = "Take Profit"
                    exit_price = current_take_profit_price

            if exit_reason:
                trade_pnl = 0
                if position_direction == 1: # 롱
                    trade_pnl = (exit_price - avg_entry_price) * current_quantity
                else: # 숏
                    trade_pnl = (avg_entry_price - exit_price) * current_quantity
                
                exit_fee = exit_price * current_quantity * market_order_fee_rate # 시장가로 청산
                total_fees_paid += exit_fee # 누적 수수료에 반영
                trade_pnl -= exit_fee
                
                capital += trade_pnl
                total_pnl += trade_pnl
                trade_count += 1
                if trade_pnl > 0: win_trades += 1

                # 이전 entry trade 정보에 exit 정보 추가 (가장 최근의 open trade에 업데이트)
                for trade_record in reversed(trades): 
                    if 'exit_time' not in trade_record: 
                        trade_record.update({
                            'exit_time': current_timestamp,
                            'exit_price': exit_price,
                            'pnl': trade_pnl, # 이 포지션 전체에 대한 PnL
                            'exit_reason': exit_reason,
                            'fee_total': total_fees_paid # 이 포지션 전체에 대한 누적 수수료
                        })
                        break

                # 포지션 관련 변수 초기화
                current_quantity = 0
                position_direction = 0
                avg_entry_price = 0
                fixed_stop_loss_price = 0
                current_take_profit_price = 0 # 동적 익절이므로 초기화
                total_fees_paid = 0
                last_entry_band_std = 0
                fixed_bbl_entry2_price = 0
                fixed_bbu_entry2_price = 0
                fixed_bbl_entry3_price = 0
                fixed_bbu_entry3_price = 0

                if exit_reason == "Stop Loss":
                    last_exit_was_stop_loss = True
                    re_entry_allowed = False # 손절 시 재진입 제한
                    direction_of_last_stop_loss = position_direction # 마지막 손절 시 포지션 방향 기록
                else: # 익절 시
                    last_exit_was_stop_loss = False
                    re_entry_allowed = True # 익절 시 재진입 허용
                    direction_of_last_stop_loss = 0 # 방향 초기화

        # --- 2. 신규 진입 또는 추가 진입 확인 ---
        h4_row_slice = df_4h[df_4h['timestamp'] <= current_timestamp]
        if h4_row_slice.empty:
            pnl_history.append({'timestamp': current_timestamp, 'pnl': total_pnl})
            continue
        h4_row = h4_row_slice.iloc[-1]

        # 4시간봉 지표 가져오기
        adx = h4_row[f'prev_ADX_{dmi_period}']
        vtxp = h4_row[f'prev_VTXP_{vortex_period}']
        vtxm = h4_row[f'prev_VTXM_{vortex_period}']

        # 신호 정의
        common_signal = (adx > 20)
        is_long_signal = (vtxp > vtxm)
        is_short_signal = (vtxm > vtxp)

        if not common_signal:
            pnl_history.append({'timestamp': current_timestamp, 'pnl': total_pnl})
            continue

        # 신호가 바뀌었으면 재진입 제한 해제 (예: 롱 손절 후 숏 신호 발생 시)
        if last_exit_was_stop_loss and \
           ((is_long_signal and direction_of_last_stop_loss == -1) or \
            (is_short_signal and direction_of_last_stop_loss == 1)):
            last_exit_was_stop_loss = False
            re_entry_allowed = True
            direction_of_last_stop_loss = 0

        # 손절 후 재진입 조건 확인 (동일 방향 재진입 허용 조건 - 종가 + MA)
        if last_exit_was_stop_loss and not re_entry_allowed: # 손절했었고, 아직 재진입이 허용 안된 상태
            if (is_long_signal and current_close > prev_ma_reentry) or \
               (is_short_signal and current_close < prev_ma_reentry):
                re_entry_allowed = True # 재진입 허용
                last_exit_was_stop_loss = False
                direction_of_last_stop_loss = 0
            else:
                pnl_history.append({'timestamp': current_timestamp, 'pnl': total_pnl})
                continue

        # --- 진입 또는 스케일링 인 로직 ---
        # 이 단계에서는 현재 가격이 각 밴드에 도달했는지 확인하고, 진입 가능한 밴드를 찾음.
        # 여러 밴드에 동시에 도달할 수 있으므로, 가장 보수적인 (더 깊은) 밴드를 선택함.
        entry_opportunity_price = 0
        selected_entry_band_std = 0
        is_new_entry = (position_direction == 0) # 신규 진입인지, 추가 진입인지 판단

        if is_long_signal and re_entry_allowed: # 롱 포지션 기회
            if is_new_entry: # 포지션이 없는 경우, 1차 진입 밴드 확인
                if h1_row['low'] <= bbl_entry:
                    entry_opportunity_price = bbl_entry
                    selected_entry_band_std = bollinger_entry_std
            elif position_direction == 1: # 롱 포지션 중 추가 진입 기회
                # 현재 진입한 밴드보다 더 깊은 밴드로만 진입 허용 (고정된 가격 목표 사용)
                if last_entry_band_std < bollinger_entry_std_2 and h1_row['low'] <= fixed_bbl_entry2_price: # 2차 진입 고정 가격
                    entry_opportunity_price = fixed_bbl_entry2_price
                    selected_entry_band_std = bollinger_entry_std_2
                elif last_entry_band_std < bollinger_entry_std_3 and h1_row['low'] <= fixed_bbl_entry3_price: # 3차 진입 고정 가격
                    # 가장 깊은 밴드가 우선되므로, 2차 밴드에 도달했어도 3차 밴드 기회가 있으면 3차 밴드 기회 우선
                    if selected_entry_band_std < bollinger_entry_std_3: # 이전에 2차 밴드 기회가 있었더라도 3차 밴드 기회 우선
                       entry_opportunity_price = fixed_bbl_entry3_price
                       selected_entry_band_std = bollinger_entry_std_3

            # 실제 진입 또는 추가 진입 처리
            if entry_opportunity_price != 0 and current_close <= entry_opportunity_price: # 종가가 밴드 아래로 내려갔을 때 진입
                # 이전 시점(prev_...) 밴드 가격으로 진입
                target_entry_price = entry_opportunity_price
                target_position_direction = 1

                # 리스크 계산
                risk_per_share = abs(target_entry_price - fixed_stop_loss_price) # 롱은 fixed_stop_loss_price가 손절가
                if risk_per_share == 0 or capital <= 0: 
                    pnl_history.append({'timestamp': current_timestamp, 'pnl': total_pnl})
                    continue # 잔고 부족 또는 리스크 0이면 진입 안함

                risk_dollars = initial_capital * 0.02 # 초기자본의 2% 리스크
                if adx > 25:
                    risk_dollars = (initial_capital * 0.02) * 1.5 # ADX가 강하면 리스크 증액
                
                new_entry_quantity = risk_dollars / risk_per_share

                # 포지션 업데이트
                if is_new_entry: # 초기 진입
                    avg_entry_price = target_entry_price
                    current_quantity = new_entry_quantity
                    position_direction = target_position_direction
                    fixed_stop_loss_price = bbl_stop # 롱 포지션의 손절가는 BBL_STOP (초기 진입 시 고정)
                    # 익절가는 매 봉마다 동적으로 업데이트되므로 여기서 고정하지 않음
                    last_entry_band_std = selected_entry_band_std
                    # 고정된 추가 진입 가격 설정
                    fixed_bbl_entry2_price = bbl_entry2
                    fixed_bbu_entry2_price = bbu_entry2
                    fixed_bbl_entry3_price = bbl_entry3
                    fixed_bbu_entry3_price = bbu_entry3
                else: # 추가 진입 (스케일링 인)
                    old_total_value = avg_entry_price * current_quantity
                    new_total_value = target_entry_price * new_entry_quantity
                    current_quantity += new_entry_quantity
                    avg_entry_price = (old_total_value + new_total_value) / current_quantity
                    # 손절/익절가는 초기 진입 시 설정된 값으로 유지. 추가 진입 시 업데이트하지 않음
                
                entry_fee = target_entry_price * new_entry_quantity * limit_order_fee_rate # 지정가 수수료
                capital -= entry_fee
                total_fees_paid += entry_fee

                trades.append({
                    'entry_time': current_timestamp,
                    'position_type': 'Long',
                    'entry_price': target_entry_price,
                    'avg_entry_price_after_entry': avg_entry_price,
                    'stop_loss_set': fixed_stop_loss_price,
                    'take_profit_set': current_take_profit_price, # 동적 익절이므로 이 값은 의미 없음
                    'quantity_entered': new_entry_quantity,
                    'current_total_quantity': current_quantity,
                    'fee_this_entry': entry_fee,
                    'adx_at_entry': adx,
                    'entry_band_std': selected_entry_band_std
                })
        
        elif is_short_signal and re_entry_allowed: # 숏 포지션 기회
            if is_new_entry: # 포지션이 없는 경우, 1차 진입 밴드 확인
                if h1_row['high'] >= bbu_entry:
                    entry_opportunity_price = bbu_entry
                    selected_entry_band_std = bollinger_entry_std
            elif position_direction == -1: # 숏 포지션 중 추가 진입 기회
                if last_entry_band_std < bollinger_entry_std_2 and h1_row['high'] >= fixed_bbu_entry2_price: # 2차 진입 고정 가격
                    entry_opportunity_price = fixed_bbu_entry2_price
                    selected_entry_band_std = bollinger_entry_std_2
                elif last_entry_band_std < bollinger_entry_std_3 and h1_row['high'] >= fixed_bbu_entry3_price: # 3차 진입 고정 가격
                    if selected_entry_band_std < bollinger_entry_std_3:
                       entry_opportunity_price = fixed_bbu_entry3_price
                       selected_entry_band_std = bollinger_entry_std_3

            # 실제 진입 또는 추가 진입 처리
            if entry_opportunity_price != 0 and current_close >= entry_opportunity_price: # 종가가 밴드 위로 올라갔을 때 진입
                target_entry_price = entry_opportunity_price
                target_position_direction = -1

                # 리스크 계산
                risk_per_share = abs(fixed_stop_loss_price - target_entry_price) # 숏은 fixed_stop_loss_price가 손절가
                if risk_per_share == 0 or capital <= 0: 
                    pnl_history.append({'timestamp': current_timestamp, 'pnl': total_pnl})
                    continue # 잔고 부족 또는 리스크 0이면 진입 안함

                risk_dollars = initial_capital * 0.02 # 초기자본의 2% 리스크
                if adx > 25:
                    risk_dollars = (initial_capital * 0.02) * 1.5 # ADX가 강하면 리스크 증액
                
                new_entry_quantity = risk_dollars / risk_per_share

                # 포지션 업데이트
                if is_new_entry: # 초기 진입
                    avg_entry_price = target_entry_price
                    current_quantity = new_entry_quantity
                    position_direction = target_position_direction
                    fixed_stop_loss_price = bbu_stop # 숏 포지션의 손절가는 BBU_STOP (초기 진입 시 고정)
                    # 익절가는 매 봉마다 동적으로 업데이트되므로 여기서 고정하지 않음
                    last_entry_band_std = selected_entry_band_std
                    # 고정된 추가 진입 가격 설정
                    fixed_bbl_entry2_price = bbl_entry2
                    fixed_bbu_entry2_price = bbu_entry2
                    fixed_bbl_entry3_price = bbl_entry3
                    fixed_bbu_entry3_price = bbu_entry3
                else: # 추가 진입 (스케일링 인)
                    old_total_value = avg_entry_price * current_quantity
                    new_total_value = target_entry_price * new_entry_quantity
                    current_quantity += new_entry_quantity
                    avg_entry_price = (old_total_value + new_total_value) / current_quantity
                    # 손절/익절가는 초기 진입 시 설정된 값으로 유지. 추가 진입 시 업데이트하지 않음

                entry_fee = target_entry_price * new_entry_quantity * limit_order_fee_rate # 지정가 수수료
                capital -= entry_fee
                total_fees_paid += entry_fee

                trades.append({
                    'entry_time': current_timestamp,
                    'position_type': 'Short',
                    'entry_price': target_entry_price,
                    'avg_entry_price_after_entry': avg_entry_price,
                    'stop_loss_set': fixed_stop_loss_price,
                    'take_profit_set': current_take_profit_price, # 동적 익절이므로 이 값은 의미 없음
                    'quantity_entered': new_entry_quantity,
                    'current_total_quantity': current_quantity,
                    'fee_this_entry': entry_fee,
                    'adx_at_entry': adx,
                    'entry_band_std': selected_entry_band_std
                })

        pnl_history.append({'timestamp': current_timestamp, 'pnl': total_pnl})

    # --- 4. 결과 계산 및 출력 ---
    win_rate = (win_trades / trade_count * 100) if trade_count > 0 else 0
    
    high_adx_trades = 0
    high_adx_wins = 0
    low_adx_trades = 0
    low_adx_wins = 0

    for trade_record in trades: # 'trade_record'로 변수명 변경
        if 'pnl' in trade_record: # 종료된 거래만 고려
            if trade_record.get('adx_at_entry', 0) > 25:
                high_adx_trades += 1
                if trade_record['pnl'] > 0:
                    high_adx_wins += 1
            else:
                low_adx_trades += 1
                if trade_record['pnl'] > 0:
                    low_adx_wins += 1
    
    high_adx_win_rate = (high_adx_wins / high_adx_trades * 100) if high_adx_trades > 0 else 0
    low_adx_win_rate = (low_adx_wins / low_adx_trades * 100) if low_adx_trades > 0 else 0

    print(f"\n--- Backtest Results for {symbol} ---")
    print(f"Final Capital: {capital:.2f}")
    print(f"Total PnL: {total_pnl:.2f}")
    print(f"Total Trades: {trade_count}")
    print(f"Win Rate: {win_rate:.2f}%")
    print(f"  - ADX > 25 Win Rate: {high_adx_win_rate:.2f}% ({high_adx_wins}/{high_adx_trades})")
    print(f"  - ADX <= 25 Win Rate: {low_adx_win_rate:.2f}% ({low_adx_wins}/{low_adx_trades})")
    print("------------------------------------")

    return {
        'symbol': symbol,
        'total_pnl': total_pnl,
        'win_rate': win_rate,
        'trades': trades,
        'pnl_history': pnl_history
    }
