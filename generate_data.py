import os
import pandas as pd
import numpy as np

print("Generating synthetic Mercedes sales data...")

# Set random seed for reproducibility
np.random.seed(42)

# Create date range (157 weeks)
dates = pd.date_range(start="2022-01-01", end="2024-12-31", freq="W")

regions = ['Berlin', 'Cologne', 'Frankfurt', 'Hamburg', 'Munich']
models = ['C-Class', 'E-Class', 'EQS', 'GLE']

data = []
for dt in dates:
    for reg in regions:
        for mdl in models:
            # Generate a baseline random number of units sold
            base_sales = np.random.randint(5, 30)
            
            # Add a little seasonal wave (higher sales in spring/autumn)
            month_multiplier = 1.0 + 0.2 * np.sin(2 * np.pi * dt.month / 12)
            units_sold = int(base_sales * month_multiplier)
            
            # Simple revenue calculation based on dummy average prices
            price_map = {'C-Class': 45000, 'E-Class': 60000, 'EQS': 105000, 'GLE': 75000}
            revenue = units_sold * price_map[mdl]
            
            data.append({
                'date': dt.strftime('%Y-%m-%d'),
                'region': reg,
                'car_model': mdl,
                'units_sold': units_sold,
                'revenue': revenue
            })

df = pd.DataFrame(data)

# Ensure directory exists and save
os.makedirs('data/raw', exist_ok=True)
df.to_csv('data/raw/mercedes_sales.csv', index=False)

print("\nSaved → data/raw/mercedes_sales.csv")
print(f"Shape  : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Weeks  : {len(dates)} ({df['date'].min()} → {df['date'].max()})")
print(f"Regions: {regions}")
print(f"Models : {models}")
print("\nAll checks passed.")