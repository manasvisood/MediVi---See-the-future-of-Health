import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from joblib import dump
from tqdm import tqdm

# --------------------------
# 1. Load data
# --------------------------
df = pd.read_csv(r"C:\Users\Dell\Downloads\MediVi - See the future of health\datasets\full_dataset.csv")  #path of dataset

# Target variable
target = "fu5yr_total_annual_cost"

# Candidate predictors
num_features = [
    "age_at_index", "baseline_bmi", "baseline_income",
    "bl1yr_glucose_fasting_mg_dl_mean", "bl1yr_medication_count"
]
cat_features = ["gender", "race_ethnicity", "insurance_type", "condition", "state"]
comorbidity_cols = [c for c in df.columns if "comorb" in c.lower() or "disease" in c.lower()]
all_features = num_features + cat_features + comorbidity_cols

X = df[all_features]
y = df[target]

# --------------------------
# 2. Preprocess
# --------------------------
numeric_transformer = Pipeline([('scaler', StandardScaler())])
categorical_transformer = Pipeline([('encoder', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, num_features + comorbidity_cols),
    ('cat', categorical_transformer, cat_features)
])

# --------------------------
# 3. Gradient Boosting with Progress Bar
# --------------------------
class TQDMGradientBoosting(GradientBoostingRegressor):
    def fit(self, X, y, **fit_params):
        n_estimators = self.n_estimators
        for i in tqdm(range(1, n_estimators + 1), desc="Training Progress"):
            super().set_params(n_estimators=i)
            super().fit(X, y)
        return self

model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', TQDMGradientBoosting(
        n_estimators=200, learning_rate=0.05,
        max_depth=5, random_state=42
    ))
])

# --------------------------
# 4. Train/Test Split + Fit
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training started...")
model.fit(X_train, y_train)
print("Training completed.")

dump(model, "cost_model_pipeline.joblib")

# --------------------------
# 5. Projection (20 years) per patient with % growth and progress bar
# --------------------------
def project_costs_per_patient(df, model, years=20):
    records = []
    prev_preds = None
    print("Starting 20-year per-patient projection...")
    for year in tqdm(range(1, years + 1), desc="Projection Progress"):
        df_copy = df.copy()
        df_copy["age_at_index"] += year
        preds = model.predict(df_copy[all_features])
        df_copy["year"] = year
        df_copy["predicted_cost"] = preds

        # Year-over-year percentage growth
        if prev_preds is None:
            df_copy["pct_growth"] = np.nan
        else:
            df_copy["pct_growth"] = ((preds - prev_preds) / prev_preds) * 100

        prev_preds = preds.copy()
        records.append(df_copy[["patient_id", "age_at_index", "gender",
                                "race_ethnicity", "condition", "year",
                                "predicted_cost", "pct_growth"]])
    return pd.concat(records, axis=0)

projections = project_costs_per_patient(df, model)

# --------------------------
# 6. Save per-patient projections
# --------------------------
projections.to_csv("projection_per_patient_20yr.csv", index=False)
print("Per-patient 20-year projection saved with % growth: projection_per_patient_20yr.csv")
