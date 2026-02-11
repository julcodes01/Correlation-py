import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set plot style
plt.style.use('default')

print("="*70)
print("ACTIVITY 1: Correlation Between Hours Studied and CAT Marks")
print("="*70)

# Task 1: Import dataset into DataFrame
data_activity1 = {
    'Student': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Hours_Studied': [2.0, 4.5, 1.0, 6.5, 7.0, 3.5, 8.0, 5.0, 9.0, 2.5],
    'CAT_Marks': [18, 32, 10, 42, 40, 27, 46, 31, 48, 20]
}

df1 = pd.DataFrame(data_activity1)
print("\nDataset:")
print(df1)

# Task 2: Plot scatter plot
plt.figure(figsize=(8, 6))
plt.scatter(df1['Hours_Studied'], df1['CAT_Marks'], color='blue', s=100, alpha=0.6, edgecolors='black')
plt.xlabel('Hours Studied', fontsize=12)
plt.ylabel('CAT Marks', fontsize=12)
plt.title('Hours Studied vs CAT Marks', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.savefig('activity1_scatter.png', dpi=300, bbox_inches='tight')
print("\n✓ Scatter plot saved as 'activity1_scatter.png'")

# Task 3: Compute Pearson correlation coefficient
correlation, p_value = pearsonr(df1['Hours_Studied'], df1['CAT_Marks'])
print(f"\nPearson Correlation Coefficient: {correlation:.4f}")
print(f"P-value: {p_value:.4f}")

# Task 4: Comment on strength and direction
print("\n--- Interpretation ---")
if correlation > 0:
    direction = "positive"
else:
    direction = "negative"

if abs(correlation) >= 0.9:
    strength = "very strong"
elif abs(correlation) >= 0.7:
    strength = "strong"
elif abs(correlation) >= 0.5:
    strength = "moderate"
elif abs(correlation) >= 0.3:
    strength = "weak"
else:
    strength = "very weak"

print(f"Direction: {direction.capitalize()}")
print(f"Strength: {strength.capitalize()}")
print(f"Conclusion: There is a {strength} {direction} correlation between hours studied")
print(f"and CAT marks. As study hours increase, marks tend to increase.")


print("\n" + "="*70)
print("ACTIVITY 2: Server Load vs System Response Time")
print("="*70)

# Task 1: Load dataset
data_activity2 = {
    'Record': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'CPU_Load': [22, 35, 47, 55, 60, 70, 75, 82, 90, 95],
    'Response_Time': [80, 110, 140, 160, 180, 220, 240, 260, 310, 340]
}

df2 = pd.DataFrame(data_activity2)
print("\nDataset:")
print(df2)

# Task 2: Plot CPU Load vs Response Time
plt.figure(figsize=(8, 6))
plt.scatter(df2['CPU_Load'], df2['Response_Time'], color='red', s=100, alpha=0.6, edgecolors='black')
plt.xlabel('CPU Load (%)', fontsize=12)
plt.ylabel('Response Time (ms)', fontsize=12)
plt.title('CPU Load vs Response Time', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.savefig('activity2_scatter.png', dpi=300, bbox_inches='tight')
print("\n✓ Scatter plot saved as 'activity2_scatter.png'")

# Task 3: Calculate correlation
correlation2, p_value2 = pearsonr(df2['CPU_Load'], df2['Response_Time'])
print(f"\nPearson Correlation Coefficient: {correlation2:.4f}")
print(f"P-value: {p_value2:.4f}")

# Task 4: State whether server is approaching saturation
print("\n--- Server Status Analysis ---")
print(f"The correlation of {correlation2:.4f} indicates a very strong positive relationship")
print("between CPU load and response time.")
if correlation2 > 0.9:
    print("⚠️  WARNING: The server is approaching saturation!")
    print("As CPU load increases, response time increases dramatically.")
    print("Consider load balancing or upgrading server capacity.")


print("\n" + "="*70)
print("ACTIVITY 3: Simple Linear Regression – Advert Spend vs Sales")
print("="*70)

# Dataset
data_activity3 = {
    'Entry': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Advert_Spend': [1500, 3000, 4500, 5000, 6500, 7000, 8200, 9000, 9500, 10000],
    'Sales': [1200, 2500, 3500, 4000, 5200, 5600, 6300, 7100, 7500, 7900]
}

df3 = pd.DataFrame(data_activity3)
print("\nDataset:")
print(df3)

# Task 1: Fit simple linear regression model
X3 = df3[['Advert_Spend']]
y3 = df3['Sales']

model3 = LinearRegression()
model3.fit(X3, y3)

# Task 2: Determine slope and intercept
slope = model3.coef_[0]
intercept = model3.intercept_

print(f"\n--- Regression Model ---")
print(f"Slope (m): {slope:.4f}")
print(f"Intercept (c): {intercept:.4f}")
print(f"Equation: Sales = {intercept:.2f} + {slope:.4f} × Advert_Spend")

# Task 3: Plot regression line
plt.figure(figsize=(10, 6))
plt.scatter(df3['Advert_Spend'], df3['Sales'], color='green', s=100, alpha=0.6,
            edgecolors='black', label='Actual Data')
plt.plot(df3['Advert_Spend'], model3.predict(X3), color='red', linewidth=2,
         label=f'Regression Line: y = {intercept:.2f} + {slope:.4f}x')
plt.xlabel('Advert Spend (KSh)', fontsize=12)
plt.ylabel('Sales (Units)', fontsize=12)
plt.title('Linear Regression: Advert Spend vs Sales', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('activity3_regression.png', dpi=300, bbox_inches='tight')
print("\n✓ Regression plot saved as 'activity3_regression.png'")

# Task 4: Predict sales for advert spend of KSh 8,500
new_spend = np.array([[8500]])
predicted_sales = model3.predict(new_spend)[0]
print(f"\n--- Prediction ---")
print(f"For Advert Spend = KSh 8,500")
print(f"Predicted Sales = {predicted_sales:.2f} units")


print("\n" + "="*70)
print("ACTIVITY 4: Multiple Regression – Predicting House Prices")
print("="*70)

# Dataset
data_activity4 = {
    'House': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Size': [800, 1200, 1500, 1800, 2000, 2200, 2500, 2600, 2800, 3000],
    'Bedrooms': [2, 3, 3, 4, 4, 4, 5, 4, 5, 5],
    'Age': [5, 10, 12, 8, 15, 20, 5, 7, 10, 12],
    'Price': [4500000, 6200000, 7000000, 8500000, 9200000, 9800000,
              12000000, 11200000, 13000000, 14500000]
}

df4 = pd.DataFrame(data_activity4)
print("\nDataset:")
print(df4)

# Task 1: Fit multiple regression model
X4 = df4[['Size', 'Bedrooms', 'Age']]
y4 = df4['Price']

model4 = LinearRegression()
model4.fit(X4, y4)

# Task 2: Interpret model coefficients
print("\n--- Model Coefficients ---")
print(f"Intercept: KSh {model4.intercept_:,.2f}")
for i, col in enumerate(X4.columns):
    print(f"{col}: KSh {model4.coef_[i]:,.2f}")

print("\n--- Interpretation ---")
print(f"• For every 1 sq ft increase in size, price increases by KSh {model4.coef_[0]:,.2f}")
print(f"• For every additional bedroom, price increases by KSh {model4.coef_[1]:,.2f}")
print(f"• For every 1 year increase in age, price changes by KSh {model4.coef_[2]:,.2f}")

# Task 3: Compute R² accuracy score
r2_score_4 = model4.score(X4, y4)
print(f"\nR² Score: {r2_score_4:.4f}")
print(f"The model explains {r2_score_4*100:.2f}% of the variance in house prices.")

# Task 4: Predict price for Size=2100, Bedrooms=4, Age=10
new_house = np.array([[2100, 4, 10]])
predicted_price = model4.predict(new_house)[0]
print(f"\n--- Prediction ---")
print(f"House specifications: Size=2100 sq ft, Bedrooms=4, Age=10 years")
print(f"Predicted Price: KSh {predicted_price:,.2f}")


print("\n" + "="*70)
print("ACTIVITY 5: Regression Model Evaluation")
print("="*70)

# Task 1: Split dataset (80% training, 20% testing)
X5 = df4[['Size', 'Bedrooms', 'Age']]
y5 = df4['Price']

X_train, X_test, y_train, y_test = train_test_split(X5, y5, test_size=0.2, random_state=42)

print(f"\nTraining set size: {len(X_train)} samples")
print(f"Testing set size: {len(X_test)} samples")

# Task 2: Train model on training set
model5 = LinearRegression()
model5.fit(X_train, y_train)
print("\n✓ Model trained successfully")

# Make predictions
y_pred = model5.predict(X_test)

# Task 3: Compute metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n--- Evaluation Metrics ---")
print(f"MAE  (Mean Absolute Error):      KSh {mae:,.2f}")
print(f"MSE  (Mean Squared Error):       {mse:,.2f}")
print(f"RMSE (Root Mean Squared Error):  KSh {rmse:,.2f}")
print(f"R²   (R-squared):                {r2:.4f}")

# Task 4: Explain metrics
print("\n--- Metric Interpretations ---")
print(f"• MAE: On average, predictions are off by KSh {mae:,.2f}")
print(f"• MSE: Measures average squared error (penalizes large errors more)")
print(f"• RMSE: Typical prediction error is KSh {rmse:,.2f}")
print(f"• R²: The model explains {r2*100:.2f}% of variance in the test set")

if r2 > 0.9:
    print("\n✓ Excellent model performance!")
elif r2 > 0.7:
    print("\n✓ Good model performance")
else:
    print("\n⚠️  Model could be improved")


print("\n" + "="*70)
print("ACTIVITY 6: Network Latency Prediction")
print("="*70)

# Dataset
data_activity6 = {
    'Packet': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Packet_Size': [150, 280, 450, 600, 750, 900, 1100, 1300, 1400, 1500],
    'Congestion_Level': [0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.65, 0.7, 0.8, 0.9],
    'Latency': [35, 48, 60, 78, 96, 110, 135, 150, 170, 195]
}

df6 = pd.DataFrame(data_activity6)
print("\nDataset:")
print(df6)

# Task 1: Build multiple regression model
X6 = df6[['Packet_Size', 'Congestion_Level']]
y6 = df6['Latency']

model6 = LinearRegression()
model6.fit(X6, y6)

print("\n--- Model Coefficients ---")
print(f"Intercept: {model6.intercept_:.4f}")
print(f"Packet Size coefficient: {model6.coef_[0]:.4f}")
print(f"Congestion Level coefficient: {model6.coef_[1]:.4f}")

# Task 2: Identify which predictor has greatest influence
print("\n--- Predictor Influence ---")
print(f"Packet Size impact: {abs(model6.coef_[0]):.4f}")
print(f"Congestion Level impact: {abs(model6.coef_[1]):.4f}")

if abs(model6.coef_[0]) > abs(model6.coef_[1]):
    print("➜ Packet Size has the greatest influence on latency")
else:
    print("➜ Congestion Level has the greatest influence on latency")

# Task 3: Plot predicted vs actual latency
y_pred6 = model6.predict(X6)

plt.figure(figsize=(10, 6))
plt.scatter(y6, y_pred6, color='purple', s=100, alpha=0.6, edgecolors='black', label='Predictions')
plt.plot([y6.min(), y6.max()], [y6.min(), y6.max()], 'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel('Actual Latency (ms)', fontsize=12)
plt.ylabel('Predicted Latency (ms)', fontsize=12)
plt.title('Actual vs Predicted Latency', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('activity6_predictions.png', dpi=300, bbox_inches='tight')
print("\n✓ Prediction plot saved as 'activity6_predictions.png'")

# Task 4: Evaluate using R² and comment
r2_score_6 = model6.score(X6, y6)
print(f"\n--- Model Performance ---")
print(f"R² Score: {r2_score_6:.4f}")
print(f"The model explains {r2_score_6*100:.2f}% of variance in network latency.")

if r2_score_6 > 0.95:
    print("✓ Excellent model! Very reliable for predicting network latency.")
elif r2_score_6 > 0.85:
    print("✓ Good model performance. Suitable for latency prediction.")
else:
    print("⚠️  Model performance could be improved.")

print("\n" + "="*70)
print("ALL ACTIVITIES COMPLETED SUCCESSFULLY!")
print("="*70)
print("\nGenerated files:")
print("1. activity1_scatter.png")
print("2. activity2_scatter.png")
print("3. activity3_regression.png")
print("4. activity6_predictions.png")