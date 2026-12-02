import pandas as pd
import numpy as np

# Same data every time
np.random.seed(42)

# Number of patients
n = 1000

# Generate hospital data
data = {
    "Patient_ID": range(1001, 1001 + n),

    "Age": np.random.randint(18, 85, n),

    "Gender": np.random.choice(
        ["Male", "Female"], n
    ),

    "Department": np.random.choice(
        ["Cardiology", "Neurology", "Orthopedics",
         "General", "Pediatrics"], n
    ),

    "Disease": np.random.choice(
        ["Diabetes", "Heart Disease", "Fever",
         "Fracture", "Hypertension"], n
    ),

    "BP": np.random.randint(90, 180, n),

    "Sugar_Level": np.random.randint(70, 250, n),

    "Stay_Days": np.random.randint(1, 20, n),

    "Treatment_Cost": np.random.randint(2000, 50000, n),

    "Status": np.random.choice(
        ["Discharged", "Under Treatment"], n
    )
}

# Create DataFrame
df = pd.DataFrame(data)

# Create patient risk level
df["Risk_Score"] = (
    (df["Age"] > 60).astype(int)
    + (df["BP"] > 140).astype(int)
    + (df["Sugar_Level"] > 180).astype(int)
    + (df["Stay_Days"] > 10).astype(int)
)

df["Risk_Level"] = pd.cut(
    df["Risk_Score"],
    bins=[-1, 1, 2, 4],
    labels=["Low", "Medium", "High"]
)

# Save CSV in Dataset folder
df.to_csv("Dataset/hospital_data.csv", index=False)

print("Hospital Dataset Created Successfully!")
print("Total Patients:", len(df))
print("\nFirst 5 Records:")
print(df.head())