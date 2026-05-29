import os
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error
import xgboost as xgb

# Clean relative path starting from root directory
df = pd.read_csv('data/processed/mercedes_features.csv', parse_dates=['date'])

cutoff_test  = df['date'].max() - pd.Timedelta(weeks=12)
cutoff_val   = cutoff_test - pd.Timedelta(weeks=12)

train = df[df['date'] < cutoff_val]
val   = df[(df['date'] >= cutoff_val) & (df['date'] < cutoff_test)]
test  = df[df['date'] >= cutoff_test]

print(f"Train: {len(train)} rows | Val: {len(val)} | Test: {len(test)}")

FEATURES = ['lag_1w', 'lag_4w', 'lag_12w', 'roll_4w',
            'month', 'quarter', 'week',
            'promo_active', 'promo_discount_pct',
            'is_quarter_end', 'gdp_index', 'competitor_pressure']
TARGET = 'units_sold'

X_train, y_train = train[FEATURES], train[TARGET]
X_val,   y_val   = val[FEATURES],   val[TARGET]
X_test,  y_test  = test[FEATURES],  test[TARGET]

model_xgb = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0
)
model_xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

pred_xgb = model_xgb.predict(X_test)
mape_xgb = mean_absolute_percentage_error(y_test, pred_xgb) * 100
print(f"\n🚀 XGBoost Model Trained Successfully!")
print(f"XGBoost MAPE: {mape_xgb:.2f}%")

os.makedirs('models', exist_ok=True)
with open('models/xgb_model.pkl', 'wb') as f:
    pickle.dump(model_xgb, f)
print("Saved model -> models/xgb_model.pkl")


import matplotlib.pyplot as plt

importances = pd.Series(model_xgb.feature_importances_, index=FEATURES)
importances.sort_values().plot(kind='barh', figsize=(8, 5))
plt.title('XGBoost — feature importance')
plt.tight_layout()
plt.show()
# lag_1w and roll_4w will dominate — that's expected


# Pick one region + model to visualise
mask = (test['region'] == 'Munich') & (test['car_model'] == 'C-Class')
sub  = test[mask].copy()
sub['pred'] = model_xgb.predict(sub[FEATURES])

plt.figure(figsize=(12, 4))
plt.plot(sub['date'], sub['units_sold'], label='Actual', marker='o')
plt.plot(sub['date'], sub['pred'],       label='XGBoost forecast', marker='x', linestyle='--')
plt.title('Munich C-Class — actual vs forecast')
plt.legend()
plt.tight_layout()
plt.show()


# Flag weeks where actual is more than 2 std deviations above forecast
test_copy = test.copy()
test_copy['pred']     = model_xgb.predict(X_test)
test_copy['residual'] = test_copy['units_sold'] - test_copy['pred']
std = test_copy['residual'].std()
test_copy['anomaly']  = (test_copy['residual'].abs() > 2 * std).astype(int)

print(f"Anomalies detected: {test_copy['anomaly'].sum()}")
test_copy[test_copy['anomaly'] == 1][['date','region','car_model','units_sold','pred']]