import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import SGDClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import classification_report
import joblib
from tqdm import tqdm  # progress bar

# ========== Step 1: Load Dataset ==========
def load_data(path):
    df = pd.read_csv(path)
    print("Dataset Shape:", df.shape)
    return df

# ========== Step 2: Preprocessing ==========
def preprocess_data(df, target_columns):
    drop_cols = [
        "index_date", "bl1yr_medications",
        "fu1yr_medications", "fu2yr_medications",
        "fu3yr_medications", "fu4yr_medications", "fu5yr_medications"
    ]
    # Keep patient_id
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    # Encode categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])

    # Fill missing values
    df = df.fillna(df.median(numeric_only=True))
    return df

# ========== Step 3: Train Multi-Output Model ==========
def train_multioutput(df, target_columns):
    scaler = StandardScaler()

    # Keep patient IDs separately
    patient_ids = df["patient_id"].copy() if "patient_id" in df.columns else None

    # === Create classification targets ===
    high_cost_flags = {}
    for col in target_columns:
        threshold = df[col].quantile(0.9)  # Top 10% high-cost
        print(f"High-cost threshold for {col}: {threshold:.2f}")
        high_cost_flags[f"{col}_high"] = (df[col] >= threshold).astype(int)

    df = pd.concat([df, pd.DataFrame(high_cost_flags, index=df.index)], axis=1)
    target_flags = [f"{c}_high" for c in target_columns]

    # Features
    X = df.drop(columns=target_columns + target_flags)
    y = df[target_flags]

    # Scale numeric features (exclude patient_id)
    if "patient_id" in X.columns:
        X_scaled = scaler.fit_transform(X.drop(columns=["patient_id"]))
    else:
        X_scaled = scaler.fit_transform(X)

    # Train/test split including patient_id
    X_train, X_test, y_train, y_test, pid_train, pid_test = train_test_split(
        X_scaled, y, patient_ids, test_size=0.2, random_state=42
    )

    # === Train each target with progress bar ===
    print("\n🚀 Training models for each target...")
    fitted_estimators = []
    for i in tqdm(range(len(target_flags)), desc="Training targets", unit="target"):
        est = SGDClassifier(loss="log_loss", max_iter=1000, random_state=42)
        est.fit(X_train, y_train.iloc[:, i])
        fitted_estimators.append(est)

    # Combine predictions
    preds = np.column_stack([est.predict(X_test) for est in fitted_estimators])

    # === Evaluation ===
    for i, col in enumerate(target_flags):
        print(f"\n=== {col} ===")
        print(classification_report(y_test.iloc[:, i], preds[:, i]))

    # === Predictions for Power BI (with patient_id and true_index) ===
    pred_df = pd.DataFrame(preds, columns=[f"pred_{c}" for c in target_flags])
    pred_df["true_index"] = y_test.index
    pred_df = pred_df.join(y_test.reset_index(drop=True))

    if patient_ids is not None:
        pred_df["patient_id"] = pid_test.values

    # Reorder columns: patient_id first, then true_index, then others
    cols = ["patient_id", "true_index"] + [c for c in pred_df.columns if c not in ["patient_id", "true_index"]]
    pred_df = pred_df[cols]

    pred_df.to_csv("multioutput_predictions_for_powerbi.csv", index=False)
    print("Predictions exported to multioutput_predictions_for_powerbi.csv")

    # === Simulation Coefficients Export (patient_id NOT included) ===
    coef_data = {}
    for i, col in enumerate(target_flags):
        coef_data[col] = fitted_estimators[i].coef_[0]  # weights

    coef_df = pd.DataFrame(coef_data, index=X.drop(columns=["patient_id"], errors="ignore").columns)
    coef_df.to_csv("simulation_feature_coefficients.csv", index=True)
    print("Feature coefficients exported to simulation_feature_coefficients.csv")

    return fitted_estimators, scaler

# ========== Step 4: Save Model ==========
def save_model(model, scaler, model_path="multioutput_model.joblib", scaler_path="multioutput_scaler.joblib"):
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"Model saved at {model_path}, Scaler saved at {scaler_path}")

# ========== MAIN ==========
def main():
    dataset_path = r"C:\Users\Ashutosh Verma\Desktop\novonordisk\full_dataset.csv"

    # Only main categories (no out-of-pocket)
    target_columns = [
        "fu1yr_inpatient_total_cost",
        "fu1yr_outpatient_total_cost",
        "fu1yr_emergency_total_cost",
        "fu1yr_pharmacy_total_cost"
    ]

    df = load_data(dataset_path)
    df = preprocess_data(df, target_columns)

    model, scaler = train_multioutput(df, target_columns)
    save_model(model, scaler)

if __name__ == "__main__":
    main()
