import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

# Load dataset
df = pd.read_csv("sales_dataset.csv")

# Show column names
print("Columns in dataset:")
print(df.columns)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Convert Order Date column into datetime
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)

# Clean Sales column
df['Sales'] = (
    df['Sales']
    .astype(str)
    .replace('[₹,?]', '', regex=True)
    .astype(float)
)

# Group monthly sales
monthly_sales = df.groupby(
    df['Order Date'].dt.to_period('M')
)['Sales'].sum()

# Convert index to timestamp
monthly_sales = monthly_sales.to_timestamp()

# Plot Monthly Sales Trend
plt.figure(figsize=(10,5))
monthly_sales.plot()

plt.title("Monthly Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.grid(True)
plt.show()

# ARIMA Model
model = ARIMA(monthly_sales, order=(1,1,1))
model_fit = model.fit()

# Forecast next 6 months
forecast = model_fit.forecast(steps=6)

# Print forecast values
print("\nNext 6 Months Sales Forecast:\n")
print(forecast)

# Plot Forecast
plt.figure(figsize=(10,5))

monthly_sales.plot(label='Actual Sales')
forecast.plot(label='Forecast Sales')

plt.title("Sales Forecast for Next 6 Months")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.legend()
plt.grid(True)

plt.show()