from pybit.unified_trading import HTTP
from datetime import datetime, timezone
import time
import pandas as pd
import pandas_ta as ta
import os

def fetch_and_save_symbol_data(symbol: str, interval: str):
    """지정된 심볼과 인터벌의 과거 K-line 데이터를 가져와 CSV 파일로 저장합니다."""
    
    # --- 설정 ---
    interval_unit = f"{interval}m" if interval.isdigit() else str(interval).lower()
    FILENAME = f"{symbol.lower()}_{interval_unit}_data_2022_to_2025.csv"
    start_date_limit = datetime(2020, 1, 1, 0, 0, tzinfo=timezone.utc)
    start_date_limit_ts = int(start_date_limit.timestamp() * 1000)
    bybit_symbol = f"{symbol}USDT"

    # --- 초기화 ---
    session = HTTP(testnet=False)
    all_kline_data = []
    next_request_end_ts = None

    print(f"\n{'='*50}")
    print(f"Starting data fetch for {bybit_symbol} ({interval_unit} interval, linear)")
    print(f"Target period: {start_date_limit} to present.")
    print(f"{ '='*50}\n")

    while True:
        try:
            response = session.get_kline(
                category="linear",
                symbol=bybit_symbol,
                interval=interval,
                end=next_request_end_ts,
                limit=1000
            )

            if response.get('retCode') == 0 and response.get('retMsg') == 'OK':
                kline_list = response.get('result', {}).get('list', [])
                
                if not kline_list:
                    print("No more data found. Fetching complete.")
                    break

                oldest_ts_in_batch = int(kline_list[-1][0])
                all_kline_data.extend(kline_list)

                print(f"Fetched {len(kline_list)} records for {bybit_symbol}. Total: {len(all_kline_data)}. Oldest: {datetime.fromtimestamp(oldest_ts_in_batch / 1000, tz=timezone.utc)}")

                if oldest_ts_in_batch < start_date_limit_ts:
                    print("Target start date reached. Fetching complete.")
                    break

                next_request_end_ts = oldest_ts_in_batch - 1000
                time.sleep(0.2)

            else:
                print(f"API Error for {bybit_symbol}: {response.get('retMsg')}. Skipping symbol.")
                return

        except Exception as e:
            print(f"An unexpected error for {bybit_symbol}: {e}. Skipping symbol.")
            return

    if not all_kline_data:
        print(f"\nNo data was fetched for {bybit_symbol}.")
        return

    all_kline_data.sort(key=lambda k: int(k[0]))
    final_data = [k for k in all_kline_data if int(k[0]) >= start_date_limit_ts]

    if not final_data:
        print(f"No data for {bybit_symbol} within the specified date range.")
        return

    print(f"\nConverting data for {bybit_symbol} to DataFrame...")
    columns = ["timestamp", "open", "high", "low", "close", "volume", "turnover"]
    df = pd.DataFrame(final_data, columns=columns)

    for col in ["open", "high", "low", "close", "volume", "turnover"]:
        df[col] = pd.to_numeric(df[col])

    df['timestamp'] = pd.to_numeric(df['timestamp'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)

    try:
        if not os.path.exists('data'):
            os.makedirs('data')
        filepath = os.path.join('data', FILENAME)
        print(f"Saving {len(df)} records for {bybit_symbol} to {filepath}...")
        df.to_csv(filepath, index=False)
        print(f"Successfully saved data to {filepath}")
    except IOError as e:
        print(f"\nError saving file for {bybit_symbol}: {e}")

    final_start_time = df['timestamp'].min()
    final_end_time = df['timestamp'].max()
    print("\n--------------------------------------------------")
    print(f"          {bybit_symbol} ({interval_unit}) Summary")
    print("--------------------------------------------------")
    print(f"Total candles fetched: {len(df)}")
    print(f"Data period start: {final_start_time}")
    print(f"Data period end:   {final_end_time}")
    print("--------------------------------------------------")

def load_data(symbol: str, interval: str):
    """지정된 심볼과 인터벌의 CSV 파일을 data 폴더에서 찾아 데이터프레임으로 로드합니다."""
    print(f"\n--- Loading Data: {symbol} ({interval}) ---")
    interval_unit = f"{interval}m" if interval.isdigit() else str(interval).lower()
    filename = f"{symbol.lower()}_{interval_unit}_data_2022_to_2025.csv"
    filepath = os.path.join('data', filename)

    if not os.path.exists(filepath):
        print(f"Error: File not found at {filepath}")
        return None

    try:
        df = pd.read_csv(filepath, parse_dates=['timestamp'])
        print(f"Successfully loaded {len(df)} records from {filepath}")
        return df
    except Exception as e:
        print(f"Error loading CSV file: {e}")
        return None

def add_dmi(df, length=14):
    """데이터프레임에 DMI/ADX 지표를 계산하고 추가합니다."""
    print(f"\n--- Calculating DMI (length={length}) ---")
    try:
        df.ta.adx(length=length, append=True)
        print("Successfully calculated and added DMI/ADX columns.")
        return df
    except Exception as e:
        print(f"Error calculating DMI: {e}")
        return None

def add_vortex(df, length=14):
    """데이터프레임에 Vortex 지표를 계산하고 추가합니다."""
    print(f"\n--- Calculating Vortex (length={length}) ---")
    try:
        df.ta.vortex(length=length, append=True)
        print("Successfully calculated and added Vortex columns.")
        return df
    except Exception as e:
        print(f"Error calculating Vortex: {e}")
        return None

def add_ma(df, length=20):
    """데이터프레임에 지정된 길이의 이동평균선을 추가합니다."""
    print(f"\n--- Calculating Moving Average (length={length}) ---")
    try:
        ma_col = f'MA_{length}'
        df[ma_col] = df['close'].rolling(window=length).mean()
        print(f"Successfully calculated and added {ma_col} column.")
        return df
    except Exception as e:
        print(f"Error calculating MA: {e}")
        return None

def prepare_data_for_v7(
    symbol: str, start_date: str = None, end_date: str = None,
    bollinger_period: int = 120, bollinger_entry_std: float = 1.0,
    bollinger_entry_std_2: float = 2.0, bollinger_entry_std_3: float = 3.0,
    bollinger_stop_std: float = 4.0, ma_period_reentry: int = 120,
    dmi_period: int = 14, vortex_period: int = 14
):
    """
    Vortex + ADX + Bollinger 전략(v7)에 필요한 데이터와 지표를 준비합니다.
    """
    # --- 데이터 로드 ---
    df_4h_full = load_data(symbol, '240') # 4시간봉 데이터 사용
    if df_4h_full is None: return None, None
    df_1h_full = load_data(symbol, '60')
    if df_1h_full is None: return None, None

    # --- 4시간봉 지표 계산 ---
    df_4h_with_indicators = add_dmi(df_4h_full, length=dmi_period)
    if df_4h_with_indicators is None: return None, None
    df_4h_with_indicators = add_vortex(df_4h_with_indicators, length=vortex_period)
    if df_4h_with_indicators is None: return None, None

    df_4h_with_indicators['prev_ADX_14'] = df_4h_with_indicators['ADX_14'].shift(1)
    df_4h_with_indicators['prev_VTXP_14'] = df_4h_with_indicators['VTXP_14'].shift(1)
    df_4h_with_indicators['prev_VTXM_14'] = df_4h_with_indicators['VTXM_14'].shift(1)

    # --- 1시간봉 지표 계산 (수동 계산으로 버그 우회) ---
    sma = df_1h_full['close'].rolling(window=bollinger_period).mean()
    std_dev = df_1h_full['close'].rolling(window=bollinger_period).std(ddof=0)

    # 진입 표준편차 (1차)
    df_1h_full[f'BBU_{bollinger_period}_{bollinger_entry_std}'] = sma + (std_dev * bollinger_entry_std)
    df_1h_full[f'BBL_{bollinger_period}_{bollinger_entry_std}'] = sma - (std_dev * bollinger_entry_std)

    # 진입 표준편차 (2차)
    df_1h_full[f'BBU_{bollinger_period}_{bollinger_entry_std_2}'] = sma + (std_dev * bollinger_entry_std_2)
    df_1h_full[f'BBL_{bollinger_period}_{bollinger_entry_std_2}'] = sma - (std_dev * bollinger_entry_std_2)

    # 진입 표준편차 (3차)
    df_1h_full[f'BBU_{bollinger_period}_{bollinger_entry_std_3}'] = sma + (std_dev * bollinger_entry_std_3)
    df_1h_full[f'BBL_{bollinger_period}_{bollinger_entry_std_3}'] = sma - (std_dev * bollinger_entry_std_3)

    # 손절 표준편차
    df_1h_full[f'BBU_{bollinger_period}_{bollinger_stop_std}'] = sma + (std_dev * bollinger_stop_std)
    df_1h_full[f'BBL_{bollinger_period}_{bollinger_stop_std}'] = sma - (std_dev * bollinger_stop_std)

    # 재진입용 이동평균선
    df_1h_full[f'MA_{ma_period_reentry}'] = sma # 중심선과 동일

    # 이전 봉의 지표 값을 사용하기 위해 shift
    df_1h_full[f'prev_BBU_{bollinger_period}_{bollinger_entry_std}'] = df_1h_full[f'BBU_{bollinger_period}_{bollinger_entry_std}'].shift(1)
    df_1h_full[f'prev_BBL_{bollinger_period}_{bollinger_entry_std}'] = df_1h_full[f'BBL_{bollinger_period}_{bollinger_entry_std}'].shift(1)
    df_1h_full[f'prev_BBU_{bollinger_period}_{bollinger_entry_std_2}'] = df_1h_full[f'BBU_{bollinger_period}_{bollinger_entry_std_2}'].shift(1)
    df_1h_full[f'prev_BBL_{bollinger_period}_{bollinger_entry_std_2}'] = df_1h_full[f'BBL_{bollinger_period}_{bollinger_entry_std_2}'].shift(1)
    df_1h_full[f'prev_BBU_{bollinger_period}_{bollinger_entry_std_3}'] = df_1h_full[f'BBU_{bollinger_period}_{bollinger_entry_std_3}'].shift(1)
    df_1h_full[f'prev_BBL_{bollinger_period}_{bollinger_entry_std_3}'] = df_1h_full[f'BBL_{bollinger_period}_{bollinger_entry_std_3}'].shift(1)
    df_1h_full[f'prev_BBU_{bollinger_period}_{bollinger_stop_std}'] = df_1h_full[f'BBU_{bollinger_period}_{bollinger_stop_std}'].shift(1)
    df_1h_full[f'prev_BBL_{bollinger_period}_{bollinger_stop_std}'] = df_1h_full[f'BBL_{bollinger_period}_{bollinger_stop_std}'].shift(1)
    df_1h_full[f'prev_MA_{ma_period_reentry}'] = df_1h_full[f'MA_{ma_period_reentry}'].shift(1)

    # --- NaN 값 제거 ---
    required_4h_cols = [f'prev_ADX_{dmi_period}', f'prev_VTXP_{vortex_period}', f'prev_VTXM_{vortex_period}']
    required_1h_cols = [
        f'prev_BBU_{bollinger_period}_{bollinger_entry_std}', f'prev_BBL_{bollinger_period}_{bollinger_entry_std}',
        f'prev_BBU_{bollinger_period}_{bollinger_entry_std_2}', f'prev_BBL_{bollinger_period}_{bollinger_entry_std_2}',
        f'prev_BBU_{bollinger_period}_{bollinger_entry_std_3}', f'prev_BBL_{bollinger_period}_{bollinger_entry_std_3}',
        f'prev_BBU_{bollinger_period}_{bollinger_stop_std}', f'prev_BBL_{bollinger_period}_{bollinger_stop_std}',
        f'prev_MA_{ma_period_reentry}'
    ]
    df_4h_with_indicators.dropna(subset=required_4h_cols, inplace=True)
    df_1h_full.dropna(subset=required_1h_cols, inplace=True)
    print(f"Data cleaned. 4h points: {len(df_4h_with_indicators)}, 1h points: {len(df_1h_full)}")

    # --- 날짜 필터링 ---
    df_4h_filtered = df_4h_with_indicators.copy()
    df_1h_filtered = df_1h_full.copy()

    if start_date:
        df_4h_filtered = df_4h_filtered[df_4h_filtered['timestamp'] >= start_date]
        df_1h_filtered = df_1h_filtered[df_1h_filtered['timestamp'] >= start_date]
    if end_date:
        df_4h_filtered = df_4h_filtered[df_4h_filtered['timestamp'] <= end_date]
        df_1h_filtered = df_1h_filtered[df_1h_filtered['timestamp'] <= end_date]

    if df_4h_filtered.empty or df_1h_filtered.empty:
        print(f"No data available for the specified date range: {start_date} to {end_date}")
        return None, None
    
    print(f"Data filtered from {start_date} to {end_date}. 4h data: {len(df_4h_filtered)}, 1h data: {len(df_1h_filtered)}")

    return df_4h_filtered, df_1h_filtered