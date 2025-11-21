import pandas as pd

# 일일 데이터 파일을 읽어옵니다.
try:
    daily_data = pd.read_csv('data/btc_d_data_2023_to_2025.csv')
except FileNotFoundError:
    print("Error: 'data/btc_d_data_2023_to_2025.csv' not found.")
    exit()

# 시가와 종가 간의 백분율 차이를 계산합니다.
daily_data['price_diff_percent'] = ((daily_data['close'] - daily_data['open']) / daily_data['open']) * 100

# 5일 이동 평균을 계산합니다.
daily_data['5_day_avg_diff'] = daily_data['price_diff_percent'].rolling(window=5).mean()

# 결과를 출력합니다.
print("5일 시가-종가 차이 백분율 평균:")
print(daily_data[['timestamp', 'open', 'close', 'price_diff_percent', '5_day_avg_diff']].tail(10))
