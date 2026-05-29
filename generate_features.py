import pandas as pd
import os

print("Engineering features from raw data...")
df = pd.read_csv('data/raw/mercedes_sales.csv', parse_dates=['date'])

# Sort chronologically
df = df.sort_values(['region', 'car_model', 'date']).reset_index(drop=True)

# Build feature dependencies (Lags & rolling windows)
grp = df.groupby(['region', 'car_model'])['units_sold']
df['lag_1w'] = grp.shift(1)
df['lag_4w'] = grp.shift(4)
df['lag_12w'] = grp.shift(12)
df['roll_4w'] = grp.transform(lambda x: x.rolling(4, min_periods=1).mean())

# Calendar features
df['month'] = df['date'].dt.month
df['quarter'] = df['date'].dt.quarter
df['week'] = df['date'].dt.isocalendar().week.astype(int)

# Mocking additional project columns expected by your model features list
df['promo_active'] = 0
df['promo_discount_pct'] = 0.0
df['is_quarter_end'] = df['date'].dt.is_quarter_end.astype(int)
df['gdp_index'] = 100.0
df['competitor_pressure'] = 0.5

# Drop rows with NaNs caused by lagging features
df = df.dropna().reset_index(drop=True)

os.makedirs('data/processed', exist_ok=True)
df.to_csv('data/processed/mercedes_features.csv', index=False)
print("Saved → data/processed/mercedes_features.csv successfully!")
