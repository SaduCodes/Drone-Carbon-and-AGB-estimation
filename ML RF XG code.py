

# Data handling
import pandas as pd
import numpy as np

# Plotting
import matplotlib.pyplot as plt

# Machine learning tools
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.ensemble import RandomForestRegressor

# Regression evaluation metrics
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

# XGBoost regression model
from xgboost import XGBRegressor


# ============================================================
# STEP 1: LOAD THE FINAL DATASET
# ============================================================

# Read the CSV dataset containing:
# Height, Height_std, Point_count, Diameter
df = pd.read_csv("FINAL_ML_DATASET.csv")


# ============================================================
# STEP 2: DATASET QUALITY CHECKS
# ============================================================

# Display first few rows
print("\n===== DATASET PREVIEW =====")
print(df.head())

# Display dataset structure and variable types
print("\n===== DATASET INFO =====")
print(df.info())

# Check for missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# Summary statistics
print("\n===== SUMMARY STATISTICS =====")
print(df.describe())


# ============================================================
# STEP 3: BASIC TREE COUNTS
# ============================================================

# Count trees detected in each row
print("\n===== ROW / TREE COUNTS =====")
print(df.groupby("Row")["Tree"].count())


# ============================================================
# STEP 4: CORRELATION ANALYSIS
# ============================================================

# Calculate correlations between variables
corr = df[
    ["Height", "Height_std", "Point_count", "Diameter"]
].corr()

# Print correlation matrix
print("\n===== CORRELATION MATRIX =====")
print(corr)

# ------------------------------------------------------------
# Plot correlation matrix heatmap
# ------------------------------------------------------------

plt.figure(figsize=(6,5))

# Draw matrix as image
plt.imshow(corr, interpolation="nearest")

# Add color scale
plt.colorbar()

# X-axis labels
plt.xticks(
    range(len(corr.columns)),
    corr.columns,
    rotation=45
)

# Y-axis labels
plt.yticks(
    range(len(corr.columns)),
    corr.columns
)

# Figure title
plt.title("Feature Correlation Matrix")

# Adjust layout
plt.tight_layout()

# Show figure
plt.show()


# ============================================================
# STEP 5: IMPORTANT SCATTER PLOT
# ============================================================

# ------------------------------------------------------------
# Height vs Diameter scatterplot
# ------------------------------------------------------------

plt.figure(figsize=(6,5))

# Scatterplot
plt.scatter(
    df["Height"],
    df["Diameter"]
)

# Axis labels
plt.xlabel("Tree Height (m)")
plt.ylabel("Diameter (cm)")

# Plot title
plt.title("Height vs Diameter")

# Adjust layout
plt.tight_layout()

# Show plot
plt.show()


# ============================================================
# STEP 6: DEFINE FEATURES AND TARGET
# ============================================================

# Predictor variables
features = [
    "Height",
    "Height_std",
    "Point_count"
]

# Feature matrix
X = df[features]

# Target variable
y = df["Diameter"]


# ============================================================
# STEP 7: CROSS-VALIDATION SETUP
# ============================================================

# 5-fold cross-validation
# shuffle=True randomizes fold assignment
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# STEP 8: RANDOM FOREST REGRESSION
# ============================================================

# Create Random Forest model
rf = RandomForestRegressor(

    # Number of trees
    n_estimators=100,

    # Limit tree depth to reduce overfitting
    max_depth=3,

    # Minimum samples per leaf
    min_samples_leaf=2,

    # Reproducibility
    random_state=42
)

# Generate cross-validated predictions
rf_pred = cross_val_predict(
    rf,
    X,
    y,
    cv=kf
)

# ------------------------------------------------------------
# Calculate Random Forest performance metrics
# ------------------------------------------------------------

# R²
rf_r2 = r2_score(y, rf_pred)

# RMSE
rf_rmse = np.sqrt(
    mean_squared_error(y, rf_pred)
)

# MAE
rf_mae = mean_absolute_error(y, rf_pred)

# Print results
print("\n===== RANDOM FOREST RESULTS =====")

print("R2:", rf_r2)
print("RMSE:", rf_rmse)
print("MAE:", rf_mae)

# ------------------------------------------------------------
# Train final RF model on full dataset
# ------------------------------------------------------------

rf.fit(X, y)

# ------------------------------------------------------------
# Feature importance
# ------------------------------------------------------------

rf_importance = pd.DataFrame({

    "Feature": features,

    "Importance": rf.feature_importances_

}).sort_values(
    by="Importance",
    ascending=False
)

# Print feature importance
print("\n===== RANDOM FOREST FEATURE IMPORTANCE =====")
print(rf_importance)

# ------------------------------------------------------------
# Plot RF feature importance
# ------------------------------------------------------------

plt.figure(figsize=(6,5))

plt.bar(
    rf_importance["Feature"],
    rf_importance["Importance"]
)

plt.xlabel("Feature")
plt.ylabel("Importance")

plt.title("Random Forest Feature Importance")

plt.tight_layout()

plt.show()


# ============================================================
# STEP 9: XGBOOST REGRESSION
# ============================================================

# Create XGBoost model
xgb_model = XGBRegressor(

    # Number of boosting trees
    n_estimators=50,

    # Tree depth
    max_depth=2,

    # Learning rate
    learning_rate=0.05,

    # Fraction of samples used
    subsample=0.8,

    # Fraction of features used
    colsample_bytree=0.8,

    # Regression objective
    objective="reg:squarederror",

    # Reproducibility
    random_state=42
)

# Generate cross-validated predictions
xgb_pred = cross_val_predict(
    xgb_model,
    X,
    y,
    cv=kf
)

# ------------------------------------------------------------
# Calculate XGBoost performance metrics
# ------------------------------------------------------------

# R²
xgb_r2 = r2_score(y, xgb_pred)

# RMSE
xgb_rmse = np.sqrt(
    mean_squared_error(y, xgb_pred)
)

# MAE
xgb_mae = mean_absolute_error(y, xgb_pred)

# Print results
print("\n===== XGBOOST RESULTS =====")

print("R2:", xgb_r2)
print("RMSE:", xgb_rmse)
print("MAE:", xgb_mae)

# ------------------------------------------------------------
# Train XGBoost on full dataset
# ------------------------------------------------------------

xgb_model.fit(X, y)

# ------------------------------------------------------------
# Feature importance
# ------------------------------------------------------------

xgb_importance = pd.DataFrame({

    "Feature": features,

    "Importance": xgb_model.feature_importances_

}).sort_values(
    by="Importance",
    ascending=False
)

# Print feature importance
print("\n===== XGBOOST FEATURE IMPORTANCE =====")
print(xgb_importance)

# ------------------------------------------------------------
# Plot XGBoost feature importance
# ------------------------------------------------------------

plt.figure(figsize=(6,5))

plt.bar(
    xgb_importance["Feature"],
    xgb_importance["Importance"]
)

plt.xlabel("Feature")
plt.ylabel("Importance")

plt.title("XGBoost Feature Importance")

plt.tight_layout()

plt.show()


# ============================================================
# STEP 10: MODEL COMPARISON TABLE
# ============================================================

# Create summary table
results = pd.DataFrame({

    "Model": [
        "Random Forest",
        "XGBoost"
    ],

    "R2": [
        rf_r2,
        xgb_r2
    ],

    "RMSE": [
        rf_rmse,
        xgb_rmse
    ],

    "MAE": [
        rf_mae,
        xgb_mae
    ]
})

# Print table
print("\n===== MODEL COMPARISON =====")
print(results)

# Save comparison table
results.to_csv(
    "MODEL_COMPARISON_RESULTS.csv",
    index=False
)


# ============================================================
# STEP 11: ACTUAL VS PREDICTED PLOTS
# ============================================================

# ------------------------------------------------------------
# Random Forest Actual vs Predicted
# ------------------------------------------------------------

plt.figure(figsize=(6,5))

plt.scatter(y, rf_pred)

plt.xlabel("Actual Diameter (cm)")
plt.ylabel("Predicted Diameter (cm)")

plt.title("Random Forest: Actual vs Predicted")

# 1:1 reference line
plt.plot(
    [y.min(), y.max()],
    [y.min(), y.max()]
)

plt.tight_layout()

plt.show()

# ------------------------------------------------------------
# XGBoost Actual vs Predicted
# ------------------------------------------------------------

plt.figure(figsize=(6,5))

plt.scatter(y, xgb_pred)

plt.xlabel("Actual Diameter (cm)")
plt.ylabel("Predicted Diameter (cm)")

plt.title("XGBoost: Actual vs Predicted")

# 1:1 reference line
plt.plot(
    [y.min(), y.max()],
    [y.min(), y.max()]
)

plt.tight_layout()

plt.show()


# ============================================================
# STEP 12: SAVE PREDICTIONS
# ============================================================

# Create copy of dataset
df_predictions = df.copy()

# Save RF predictions
df_predictions["RF_Predicted_Diameter"] = rf_pred

# Save XGB predictions
df_predictions["XGB_Predicted_Diameter"] = xgb_pred


# ============================================================
# STEP 13: ABOVEGROUND BIOMASS (AGB)
# ============================================================

# ------------------------------------------------------------
# Chave Equation
#
# AGB = 0.0673 × (ρD²H)^0.976
#
# ρ = wood density
# D = diameter
# H = tree height
# ------------------------------------------------------------

# Wood density for Eucalyptus salmonophloia
WOOD_DENSITY = 0.870

# ------------------------------------------------------------
# Measured AGB
# ------------------------------------------------------------

df_predictions["Measured_AGB_kg"] = (

    0.0673 *

    (
        WOOD_DENSITY *

        (df_predictions["Diameter"] ** 2) *

        df_predictions["Height"]

    ) ** 0.976
)

# ------------------------------------------------------------
# RF Predicted AGB
# ------------------------------------------------------------

df_predictions["RF_AGB_kg"] = (

    0.0673 *

    (
        WOOD_DENSITY *

        (df_predictions["RF_Predicted_Diameter"] ** 2) *

        df_predictions["Height"]

    ) ** 0.976
)

# ------------------------------------------------------------
# XGB Predicted AGB
# ------------------------------------------------------------

df_predictions["XGB_AGB_kg"] = (

    0.0673 *

    (
        WOOD_DENSITY *

        (df_predictions["XGB_Predicted_Diameter"] ** 2) *

        df_predictions["Height"]

    ) ** 0.976
)


# ============================================================
# STEP 14: ABOVEGROUND CARBON ESTIMATION
# ============================================================

# ------------------------------------------------------------
# Carbon = 47% of biomass
# Based on IPCC default carbon fraction
# ------------------------------------------------------------

df_predictions["Measured_Carbon_kg"] = (
    df_predictions["Measured_AGB_kg"] * 0.47
)

df_predictions["RF_Carbon_kg"] = (
    df_predictions["RF_AGB_kg"] * 0.47
)

df_predictions["XGB_Carbon_kg"] = (
    df_predictions["XGB_AGB_kg"] * 0.47
)


# ============================================================
# STEP 15: SAVE FINAL RESULTS
# ============================================================

# Save complete prediction dataset
df_predictions.to_csv(
    "FINAL_AGB_AND_CARBON_RESULTS.csv",
    index=False
)

print("\n===== SAVED OUTPUT FILES =====")

print("MODEL_COMPARISON_RESULTS.csv")

print("FINAL_AGB_AND_CARBON_RESULTS.csv")


# ============================================================
# STEP 16: AGB SUMMARY
# ============================================================

print("\n===== AGB SUMMARY =====")

print(
    df_predictions[
        [
            "Measured_AGB_kg",
            "RF_AGB_kg",
            "XGB_AGB_kg"
        ]
    ].describe()
)


# ============================================================
# STEP 17: CARBON SUMMARY
# ============================================================

print("\n===== CARBON SUMMARY =====")

print(
    df_predictions[
        [
            "Measured_Carbon_kg",
            "RF_Carbon_kg",
            "XGB_Carbon_kg"
        ]
    ].describe()
)

print("\n===== DONE =====")