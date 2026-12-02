import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load hospital dataset
df = pd.read_csv("Dataset/hospital_data.csv")

# Features used for prediction
features = [
    "Age",
    "Gender",
    "Department",
    "Disease",
    "BP",
    "Sugar_Level",
    "Stay_Days"
]

X = df[features]
y = df["Risk_Level"]

# Categorical and numerical columns
categorical_columns = [
    "Gender",
    "Department",
    "Disease"
]

numerical_columns = [
    "Age",
    "BP",
    "Sugar_Level",
    "Stay_Days"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ],
    remainder="passthrough"
)

# Machine Learning model
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        )
    ]
)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("================================")
print("AI HOSPITAL RISK MODEL")
print("================================")
print("Model Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Save model
joblib.dump(
    model,
    "Python_Code/hospital_risk_model.pkl"
)

# Generate predictions for Power BI
df["Predicted_Risk_Level"] = model.predict(X)

probabilities = model.predict_proba(X)

df["Risk_Confidence"] = probabilities.max(axis=1).round(2)

# Save final dataset
df.to_csv(
    "Dataset/hospital_predictions.csv",
    index=False
)

print("Model saved successfully!")
print("Power BI dataset created successfully!")