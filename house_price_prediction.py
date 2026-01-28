# ----------------------------------------------------------
#   TASK-01 – HOUSE PRICE PREDICTION USING LINEAR REGRESSION
#   (With KaggleHub dataset auto-download)
# ----------------------------------------------------------

# Import libraries
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ----------------------------------------------------------
# 1. DOWNLOAD DATASET FROM KAGGLE
# ----------------------------------------------------------

print("Downloading dataset from Kaggle...")
path = kagglehub.dataset_download("c/house-prices-advanced-regression-techniques")
print("Dataset downloaded to:", path)

# Load the main CSV
csv_path = path + "/train.csv"
try:
    df = pd.read_csv(csv_path)
except FileNotFoundError:
    # Fallback if path structure is different, sometimes it downloads to a folder with the version
    import os
    print(f"Checking {path} for csv files...")
    for root, dirs, files in os.walk(path):
        for file in files:
            if file == "train.csv":
                csv_path = os.path.join(root, file)
                df = pd.read_csv(csv_path)
                break

print("\nPreview of data:")
print(df.head())

# ----------------------------------------------------------
# 2. SELECT IMPORTANT FEATURES
# ----------------------------------------------------------

features = ["GrLivArea", "BedroomAbvGr", "FullBath"]
X = df[features]
y = df["SalePrice"]

# Handle missing data
X = X.fillna(X.mean())
y = y.fillna(y.mean())

# ----------------------------------------------------------
# 3. TRAIN-TEST SPLIT
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------------------------
# 4. TRAIN LINEAR REGRESSION MODEL
# ----------------------------------------------------------

model = LinearRegression()
model.fit(X_train, y_train)

# ----------------------------------------------------------
# 5. PREDICTION & EVALUATION
# ----------------------------------------------------------

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R² Score: {r2:.4f}")

# ----------------------------------------------------------
# 6. VISUALIZATION – ACTUAL VS PREDICTED
# ----------------------------------------------------------

plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, color="blue", alpha=0.6)
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color="red")
plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted House Prices")
plt.grid(True)
# Save figure instead of showing it to avoid blocking execution if running in background
plt.savefig("prediction_plot.png")
print("Plot saved as prediction_plot.png")
# plt.show() # Commented out for non-blocking execution

# ----------------------------------------------------------
# 7. PRINT MODEL COEFFICIENTS
# ----------------------------------------------------------

coeffs = pd.DataFrame(
    model.coef_, features, columns=["Coefficient"]
)

print("\nModel Coefficients:")
print(coeffs)
