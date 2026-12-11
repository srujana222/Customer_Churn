# Generated from: Untitled.ipynb
# Converted at: 2026-12-11T12:05:18.675Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

#Step 0: Install required libraries
#!pip install pandas numpy matplotlib seaborn scikit-learn

#Task 1: Data Preparation
#1. Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

import warnings
warnings.filterwarnings("ignore")

#2. Load the dataset
df = pd.read_csv("Telco_Customer_Churn_Dataset.csv")

print("Dataset Loaded Successfully")

print(df.head())

#3. Understand the dataset
# Display number of rows and columns
print("Dataset Shape:", df.shape)
# Display column names
print("\nColumn Names:")
print(df.columns)
# Display dataset information
df.info()
# Statistical summary
print(df.describe())

#4. Check missing values
print("Missing Values:")
print(df.isnull().sum())
# Check duplicate records
print("Duplicate Records:", df.duplicated().sum())

#5. Handle missing values
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)
# Check missing values again
print(df.isnull().sum())

#6. Remove unnecessary columns
df.drop("customerID", axis=1, inplace=True)
print(df.head())

#7. Handle missing values
# Fill missing numerical values with median
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)
print("Missing Values After Cleaning:")
print(df.isnull().sum())

#8. Convert target variable
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})
print(df["Churn"].value_counts())

#9. Identify numerical and categorical columns
numeric_features = df.drop(
    "Churn", axis=1
).select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = df.drop(
    "Churn", axis=1
).select_dtypes(include=["object"]).columns.tolist()
print("Numerical Features:")
print(numeric_features)
print("\nCategorical Features:")
print(categorical_features)

#10. Split the dataset
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

#Task 2: Exploratory Data Analysis (EDA)
#1. Calculate overall churn rate

churn_rate = df["Churn"].mean() * 100
print("Overall Churn Rate:", round(churn_rate, 2), "%")

#2. Visualize churn distribution
plt.figure(figsize=(6, 4))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")

plt.show()

#3. Customer distribution by gender
plt.figure(figsize=(6, 4))

sns.countplot(data=df, x="gender", hue="Churn")

plt.title("Churn Distribution by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")

plt.show()

#4. Analyze partner status
plt.figure(figsize=(6, 4))

sns.countplot(data=df, x="Partner", hue="Churn")

plt.title("Churn by Partner Status")
plt.show()

#5. Analyze dependent status
plt.figure(figsize=(6, 4))

sns.countplot(data=df, x="Dependents", hue="Churn")

plt.title("Churn by Dependents")
plt.show()

#6. Analyze tenure distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    kde=True,
    bins=30
)
plt.title("Tenure Distribution by Churn")
plt.xlabel("Tenure (Months)")
plt.show()

#7. Analyze contract types
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Contract",
    hue="Churn"
)

plt.title("Churn by Contract Type")
plt.xticks(rotation=15)

plt.show()

#8. Analyze payment methods
plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="PaymentMethod",
    hue="Churn"
)

plt.title("Churn by Payment Method")
plt.xticks(rotation=25)

plt.show()

#9. Calculate churn rate by contract
contract_churn = df.groupby("Contract")["Churn"].mean() * 100

print(contract_churn)

contract_churn.plot(
    kind="bar",
    figsize=(7, 4),
    title="Churn Rate by Contract Type"
)

plt.ylabel("Churn Rate (%)")
plt.show()

#10. Analyze monthly charges
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Customer Churn")

plt.show()

#Task 3: Customer Segmentation
#1. Prepare segmentation data

segment_data = df[
    ["tenure", "MonthlyCharges", "Contract"]
].copy()

print(segment_data.head())

#2. Encode contract type and scale features
segment_preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            ["tenure", "MonthlyCharges"]
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            ["Contract"]
        )
    ]
)

segment_preprocessor

from sklearn.cluster import KMeans

segment_pipeline = Pipeline([
    ("preprocessor", segment_preprocessor),
    ("kmeans", KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    ))
])

df["Customer_Segment"] = segment_pipeline.fit_predict(
    segment_data
)

print(df[[
    "tenure",
    "MonthlyCharges",
    "Contract",
    "Customer_Segment",
    "Churn"
]].head())

segment_analysis = df.groupby(
    "Customer_Segment"
).agg(
    Total_Customers=("Churn", "count"),
    Average_Tenure=("tenure", "mean"),
    Average_Monthly_Charges=("MonthlyCharges", "mean"),
    Churn_Rate=("Churn", "mean")
)

segment_analysis["Churn_Rate"] *= 100

print(segment_analysis)

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="tenure",
    y="MonthlyCharges",
    hue="Customer_Segment",
    palette="viridis"
)

plt.title("Customer Segmentation")
plt.xlabel("Tenure")
plt.ylabel("Monthly Charges")

plt.show()

high_risk_customers = df[
    (df["Churn"] == 1) &
    (df["MonthlyCharges"] >= df["MonthlyCharges"].median())
]

print("High-Risk Customers:")
print(high_risk_customers.head())

print(
    "Total High-Risk Customers:",
    len(high_risk_customers)
)

#Task 4: Churn Prediction Model
#1. Data preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        )
    ]
)

preprocessor

#2. Train Logistic Regression
logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_test)

print("Logistic Regression Accuracy:",
      accuracy_score(y_test, logistic_predictions))

#3. Train Decision Tree
decision_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ))
])

decision_model.fit(X_train, y_train)

decision_predictions = decision_model.predict(X_test)

print("Decision Tree Accuracy:",
      accuracy_score(y_test, decision_predictions))

#4. Train Random Forest
random_forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

random_forest_model.fit(X_train, y_train)

rf_predictions = random_forest_model.predict(X_test)

print("Random Forest Accuracy:",
      accuracy_score(y_test, rf_predictions))

#5. Compare all models
models = {
    "Logistic Regression": logistic_model,
    "Decision Tree": decision_model,
    "Random Forest": random_forest_model
}

results = []

for name, model in models.items():

    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1 Score": f1_score(y_test, predictions)
    })

results_df = pd.DataFrame(results)

print(results_df.sort_values(
    by="F1 Score",
    ascending=False
))

#6. Hyperparameter tuning
param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None],
    "model__min_samples_split": [2, 5],
    "model__min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(
    random_forest_model,
    param_grid,
    cv=3,
    scoring="f1",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Best Parameters:")
print(grid_search.best_params_)

print("Best Cross Validation F1 Score:")
print(grid_search.best_score_)

#7. Select the best model
best_model = grid_search.best_estimator_

best_predictions = best_model.predict(X_test)

print("Best Model Evaluation")

print("Accuracy:",
      accuracy_score(y_test, best_predictions))

print("Precision:",
      precision_score(y_test, best_predictions))

print("Recall:",
      recall_score(y_test, best_predictions))

print("F1 Score:",
      f1_score(y_test, best_predictions))

#Task 5: Model Evaluation and Interpretation
#1. Classification report

print("Classification Report:")

print(
    classification_report(
        y_test,
        best_predictions
    )
)

#2. Confusion matrix
cm = confusion_matrix(
    y_test,
    best_predictions
)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")

plt.show()

#3. Feature importance
feature_names = (
    best_model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importance = best_model.named_steps[
    "model"
].feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.head(15))


#4. Visualize feature importance
plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance.head(15),
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Important Features")

plt.show()

#5. ROC Curve
y_probability = best_model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_probability
)

auc_score = roc_auc_score(
    y_test,
    y_probability
)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"ROC Curve (AUC = {auc_score:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve - Customer Churn Prediction")

plt.legend()
plt.show()

print("AUC Score:", auc_score)

#6. Predict new customer churn
# Select one customer from testing data

new_customer = X_test.iloc[[0]]

prediction = best_model.predict(new_customer)

probability = best_model.predict_proba(
    new_customer
)[0][1]

if prediction[0] == 1:
    print("Customer is likely to churn")
else:
    print("Customer is likely to stay")

print("Churn Probability:", round(probability * 100, 2), "%")

#7. Identify customers at risk of churn
# Predict churn probabilities for testing customers

test_results = X_test.copy()

test_results["Actual_Churn"] = y_test.values

test_results["Predicted_Churn"] = best_model.predict(X_test)

test_results["Churn_Probability"] = (
    best_model.predict_proba(X_test)[:, 1]
)

# Identify customers with high predicted churn probability

at_risk_customers = test_results[
    (test_results["Predicted_Churn"] == 1) &
    (test_results["Churn_Probability"] >= 0.70)
]

print("Customers at High Risk of Churn:")

print(at_risk_customers.head(10))

print("Total At-Risk Customers:", len(at_risk_customers))

# Analyze churn rate by important business factors

business_factors = [
    "Contract",
    "PaymentMethod",
    "InternetService",
    "TechSupport",
    "OnlineSecurity"
]

for column in business_factors:

    print("\nChurn Rate by", column)

    churn_analysis = (
        df.groupby(column)["Churn"]
        .mean() * 100
    )

    print(churn_analysis.sort_values(ascending=False))

# Select customers who have not churned
active_customers = df[df["Churn"] == 0].copy()

# Prepare features for prediction
active_features = active_customers.reindex(
    columns=X_train.columns
)

# Predict churn probability
active_customers["Churn_Probability"] = (
    best_model.predict_proba(active_features)[:, 1]
)

# Identify high-risk customers
at_risk_customers = active_customers[
    active_customers["Churn_Probability"] >= 0.70
].copy()

print("Total Active Customers:", len(active_customers))

print("High-Risk Customers:", len(at_risk_customers))

print(at_risk_customers[
    ["tenure", "Contract", "MonthlyCharges",
     "Churn_Probability"]
].head(10))

# Step 1: Define business assumptions

retention_success_rate = 0.20  # 20% campaign success rate

# Step 2: Calculate active customers

total_active_customers = len(active_customers)

# Step 3: Calculate expected retained customers

expected_customers_retained = (
    at_risk_customers["Churn_Probability"].sum()
    * retention_success_rate
)

# Step 4: Calculate predicted churn rate

current_predicted_churn_rate = (
    active_customers["Churn_Probability"].sum()
    / total_active_customers
) * 100

# Step 5: Calculate churn reduction

estimated_churn_reduction = (
    expected_customers_retained /
    total_active_customers
) * 100

# Step 6: Calculate new estimated churn rate

new_estimated_churn_rate = (
    current_predicted_churn_rate -
    estimated_churn_reduction
)

# Step 7: Display results

print("Total Active Customers:", total_active_customers)

print("Expected Customers Retained:",
      round(expected_customers_retained, 2))

print("Current Predicted Churn Rate:",
      round(current_predicted_churn_rate, 2), "%")

print("Estimated Churn Reduction:",
      round(estimated_churn_reduction, 2), "%")

print("New Estimated Churn Rate:",
      round(new_estimated_churn_rate, 2), "%")
total_active_customers = len(active_customers)

expected_customers_retained = (
    len(at_risk_customers) *
    retention_success_rate
)

current_predicted_churn_rate = (
    active_customers["Churn_Probability"].sum()
    / total_active_customers
) * 100

estimated_churn_reduction = (
    expected_customers_retained /
    total_active_customers
) * 100

new_estimated_churn_rate = (
    current_predicted_churn_rate -
    estimated_churn_reduction
)

print("Predicted Churn Rate:",
      round(current_predicted_churn_rate, 2), "%")

print("Expected Customers Retained:",
      round(expected_customers_retained, 2))

print("Estimated Churn Rate Reduction:",
      round(estimated_churn_reduction, 2), "percentage points")

print("Estimated New Churn Rate:",
      round(new_estimated_churn_rate, 2), "%")

# Step 1: Define business assumptions

retention_success_rate = 0.20
discount_rate = 0.10
discount_months = 3
revenue_period = 12

# Step 2: Calculate monthly revenue at risk

monthly_revenue_at_risk = (
    at_risk_customers["MonthlyCharges"] *
    at_risk_customers["Churn_Probability"]
).sum()

# Step 3: Calculate expected monthly revenue retained

expected_monthly_revenue_saved = (
    monthly_revenue_at_risk *
    retention_success_rate
)

# Step 4: Calculate annual revenue retained

annual_revenue_saved = (
    expected_monthly_revenue_saved *
    revenue_period
)

# Step 5: Calculate discount cost

discount_cost = (
    expected_monthly_revenue_saved *
    discount_rate *
    discount_months
)

# Step 6: Calculate net revenue benefit

net_revenue_benefit = (
    annual_revenue_saved - discount_cost
)

# Step 7: Create DataFrame

revenue_data = pd.DataFrame({
    "Category": [
        "Annual Revenue Retained",
        "Discount Cost",
        "Net Revenue Benefit"
    ],
    "Amount": [
        annual_revenue_saved,
        discount_cost,
        net_revenue_benefit
    ]
})

# Step 8: Visualize results

plt.figure(figsize=(9, 5))

sns.barplot(
    data=revenue_data,
    x="Category",
    y="Amount"
)

plt.title("Estimated Business Revenue Impact")
plt.xlabel("Business Category")
plt.ylabel("Estimated Revenue")
plt.xticks(rotation=15)

plt.show()

# Step 9: Display values

print(revenue_data)
revenue_data = pd.DataFrame({
    "Category": [
        "Annual Revenue Retained",
        "Discount Cost",
        "Net Revenue Benefit"
    ],
    "Amount": [
        annual_revenue_saved,
        discount_cost,
        net_revenue_benefit
    ]
})

plt.figure(figsize=(9, 5))

sns.barplot(
    data=revenue_data,
    x="Category",
    y="Amount"
)

plt.title("Estimated Business Revenue Impact")
plt.ylabel("Revenue")
plt.xticks(rotation=15)

plt.show()

at_risk_customers.to_csv(
    "High_Risk_Customers.csv",
    index=False
)

print("High-risk customer report exported successfully!")

expected_customers_retained = (
    at_risk_customers["Churn_Probability"].sum()
    * retention_success_rate
)

estimated_churn_reduction = (
    expected_customers_retained /
    total_active_customers
) * 100

new_estimated_churn_rate = (
    current_predicted_churn_rate -
    estimated_churn_reduction
)