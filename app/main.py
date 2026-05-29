import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_percentage_error

st.set_page_config(page_title="Mercedes Demand Forecast", layout="wide")
st.title("Mercedes-Benz Vehicle Demand Forecasting")

@st.cache_data
def load_data():
    return pd.read_csv('data/processed/mercedes_features.csv', parse_dates=['date'])

@st.cache_resource
def load_model():
    with open('models/xgb_model.pkl', 'rb') as f:
        return pickle.load(f)

df    = load_data()
model = load_model()

FEATURES = ['lag_1w','lag_4w','lag_12w','roll_4w','month','quarter',
            'week','promo_active','promo_discount_pct','is_quarter_end',
            'gdp_index','competitor_pressure']

st.sidebar.header("Filters")
region = st.sidebar.selectbox("Region", sorted(df['region'].unique()))
model_name = st.sidebar.selectbox("Car model", sorted(df['car_model'].unique()))

sub = df[(df['region']==region) & (df['car_model']==model_name)].copy()
sub['forecast'] = model.predict(sub[FEATURES])
sub['residual'] = sub['units_sold'] - sub['forecast']
std = sub['residual'].std()
sub['anomaly'] = sub['residual'].abs() > 2 * std

mape = mean_absolute_percentage_error(sub['units_sold'], sub['forecast']) * 100
col1, col2, col3 = st.columns(3)
col1.metric("Model MAPE", f"{mape:.1f}%")
col2.metric("Anomalies detected", int(sub['anomaly'].sum()))
col3.metric("Avg weekly forecast", f"{sub['forecast'].mean():.0f} units")

fig = go.Figure()
fig.add_trace(go.Scatter(x=sub['date'], y=sub['units_sold'], name='Actual', line=dict(color='#185FA5')))
fig.add_trace(go.Scatter(x=sub['date'], y=sub['forecast'], name='Forecast', line=dict(color='#E24B4A', dash='dash')))
anomalies = sub[sub['anomaly']]
fig.add_trace(go.Scatter(x=anomalies['date'], y=anomalies['units_sold'], mode='markers', name='Anomaly', marker=dict(color='#EF9F27', size=10, symbol='circle-open')))

fig.update_layout(title=f"{region} — {model_name} weekly demand", xaxis_title="Week", yaxis_title="Units sold")
st.plotly_chart(fig, use_container_width=True)

csv = sub[['date','units_sold','forecast','anomaly']].to_csv(index=False)
st.download_button("Download forecast CSV", csv, "forecast.csv", "text/csv")
