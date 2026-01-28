# 🏡 House Price Prediction (Prodigy Task-01)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

Welcome to the **House Price Prediction** project! This repository contains a Machine Learning model built with **Linear Regression** to predict house prices based on key features like square footage, number of bedrooms, and bathrooms.

---

## 🚀 Key Features
- **Auto-Download Dataset**: Uses `kagglehub` to fetch data directly.
- **Data Cleaning**: Handles missing values automatically.
- **Visualizations**: Generates an "Actual vs Predicted" plot.
- **Metrics**: detailed performance report (MAE, MSE, RMSE, R²).

---

## 📊 Model Performance
The Linear Regression model achieved the following results on the test set:
- **R² Score**: *~0.63* (Indicates decent correlation)
- **RMSE**: *~49,000* (Average error in price prediction)

*(Note: These values may vary slightly based on the random split)*

---

## 🛠️ Installation & Usage

1. **Clone the repo**
   ```bash
   git clone https://github.com/aryanmish96/prodigy-task-01.git
   cd prodigy-task-01
   ```

2. **Install Dependencies**
   ```bash
   pip install kagglehub pandas scikit-learn matplotlib seaborn
   ```

3. **Run the Script**
   ```bash
   python house_price_prediction.py
   ```

---

## 📈 Visuals
The script saves a plot `prediction_plot.png` showing how well the model predicts:

![Prediction Plot](prediction_plot.png)

---

## 📁 Files
- `house_price_prediction.py`: Main script.
- `prediction_plot.png`: Generated visualization.
- `README.md`: This file!

---

made with ❤️ by [Aryan Mishra](https://github.com/aryanmish96)
