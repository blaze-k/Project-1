import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.seasonal import seasonal_decompose
from pandas.tseries.offsets import DateOffset
import io

print("Loading and preparing data from Nat_Gas.csv...")
df = pd.read_csv('Nat_Gas.csv')

df['Dates'] = pd.to_datetime(df['Dates'], format='%m/%d/%y')

df = df.set_index('Dates')
df = df.rename(columns={'Prices': 'Price'})

print("Data loaded successfully. Head:")
print(df.head())
print("\n" + "="*50 + "\n")


print("Analyzing data for trends and seasonality...")

plt.figure(figsize=(14, 7))
plt.plot(df.index, df['Price'], marker='o', linestyle='-')
plt.title('Monthly Natural Gas Price (Oct 2020 - Sep 2024)')
plt.xlabel('Date')
plt.ylabel('Price ($/MMBtu)')
plt.grid(True)
plt.savefig('gas_price_timeseries.png')

decomposition = seasonal_decompose(df['Price'], model='additive', period=12)
fig = decomposition.plot()
fig.set_size_inches(12, 8)
plt.suptitle('Seasonal Decomposition of Natural Gas Prices', y=1.02)
plt.tight_layout()
plt.savefig('gas_price_decomposition.png')

plt.figure(figsize=(12, 6))
df_copy = df.copy()
df_copy['Month'] = df_copy.index.month_name()
month_order = ['January', 'February', 'March', 'April', 'May', 'June', 
               'July', 'August', 'September', 'October', 'November', 'December']

sns.boxplot(x='Month', y='Price', data=df_copy, order=month_order)
plt.title('Natural Gas Price Distribution by Month')
plt.xlabel('Month')
plt.ylabel('Price ($/MMBtu)')
plt.xticks(rotation=45)
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('gas_price_monthly_boxplot.png')

print("Analysis complete. Plots show a clear upward trend and strong yearly seasonality.")
print("\n" + "="*50 + "\n")


print("Building price estimation model...")

model_df = df.copy()
start_date = model_df.index.min()

model_df['days_since_start'] = (model_df.index - start_date).days

model_df['month_sin'] = np.sin(2 * np.pi * model_df.index.month / 12)
model_df['month_cos'] = np.cos(2 * np.pi * model_df.index.month / 12)

features = ['days_since_start', 'month_sin', 'month_cos']
X_train = model_df[features]
y_train = model_df['Price']

model = LinearRegression()
model.fit(X_train, y_train)

print(f"Model trained successfully.")
print(f"Coefficients: {model.coef_}")
print(f"Intercept: {model.intercept_}")
print("\n" + "="*50 + "\n")


def get_price_estimate(date_str: str) -> float:
    try:
        input_date = pd.to_datetime(date_str)
        
        days_since_start = (input_date - start_date).days
        month_sin = np.sin(2 * np.pi * input_date.month / 12)
        month_cos = np.cos(2 * np.pi * input_date.month / 12)
        
        input_features = pd.DataFrame(
            [[days_since_start, month_sin, month_cos]],
            columns=features
        )
        
        predicted_price = model.predict(input_features)[0]
        
        return max(0.1, predicted_price) 
        
    except Exception as e:
        print(f"Error processing date {date_str}: {e}")
        return np.nan

print("Price estimation function 'get_price_estimate' is ready.")
print("\n" + "="*50 + "\n")


print("Generating model visualization with 1-year extrapolation...")

last_hist_date = df.index.max()
extrapolation_end_date = last_hist_date + DateOffset(years=1)
full_date_range = pd.date_range(start=start_date, end=extrapolation_end_date, freq='D')

price_estimates = [get_price_estimate(str(date.date())) for date in full_date_range]

plot_df = pd.DataFrame({'Date': full_date_range, 'Estimated_Price': price_estimates})

plt.figure(figsize=(15, 8))

plt.plot(plot_df['Date'], plot_df['Estimated_Price'], 
         label='Model Estimate (Trend + Seasonality)', color='blue', alpha=0.8)

plt.scatter(df.index, df['Price'], color='red', label='Actual Monthly Data', zorder=5)

plt.axvline(x=last_hist_date, color='green', linestyle='--', 
            label=f'Extrapolation Start ({last_hist_date.date()})')

plt.title('Natural Gas Price: Actuals, Model Fit, and 1-Year Extrapolation')
plt.xlabel('Date')
plt.ylabel('Price ($/MMBtu)')
plt.legend()
plt.grid(True)
plt.savefig('gas_price_extrapolation.png')

print("Model visualization complete.")
print("\n" + "="*50 + "\n")


print("Running examples for the 'get_price_estimate' function:")

date1 = '2022-07-15'
price1 = get_price_estimate(date1)
print(f"Estimated price on {date1} (interpolation): ${price1:.2f}")

date2 = '2024-09-30'
price2 = get_price_estimate(date2)
print(f"Estimated price on {date2} (last known point): ${price2:.2f}")

date3 = '2025-01-15'
price3 = get_price_estimate(date3)
print(f"Estimated price on {date3} (extrapolation): ${price3:.2f}")

date4 = '2025-07-15'
price4 = get_price_estimate(date4)
print(f"Estimated price on {date4} (extrapolation): ${price4:.2f}")

print("\n" + "="*50 + "\n")
print("Task complete.")