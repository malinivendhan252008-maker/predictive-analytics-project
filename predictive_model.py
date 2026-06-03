import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("dataset/Sample - Superstore.csv", encoding='latin1')

# Convert Order Date to datetime
df['Order Date'] = pd.to_datetime(df['Order Date'])

# Group sales by month
monthly_sales = df.groupby(
    df['Order Date'].dt.to_period('M')
)['Sales'].sum()

monthly_sales = monthly_sales.reset_index()

# Convert period to timestamp
monthly_sales['Order Date'] = monthly_sales['Order Date'].dt.to_timestamp()

# Create numerical month column
monthly_sales['Month'] = np.arange(len(monthly_sales))

# Features and target
X = monthly_sales[['Month']]
y = monthly_sales['Sales']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# Future prediction
future_months = pd.DataFrame({
    'Month': np.arange(len(monthly_sales), len(monthly_sales) + 12)
})

future_predictions = model.predict(future_months)

print("\nFuture Predictions:")
print(future_predictions)

# Visualization
plt.figure(figsize=(10,5))

# Actual Sales
plt.plot(
    monthly_sales['Month'],
    monthly_sales['Sales'],
    label='Actual Sales'
)

# Predicted Sales
plt.plot(
    future_months['Month'],
    future_predictions,
    linestyle='dashed',
    label='Predicted Sales'
)

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Sales Forecast Prediction")
plt.legend()

plt.show()