import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def load_data():
    df = pd.read_csv("data/ai4i2020.csv")
    column_mapping = {
        "Air temperature [K]": "air_temp_k",
        "Process temperature [K]": "process_temp_k",
        "Rotational speed [rpm]": "rotational_speed_rpm",
        "Torque [Nm]": "torque_nm",
        "Tool wear [min]": "tool_wear_min",
    }
    df = df.rename(columns=column_mapping)
    features = [
        "air_temp_k",
        "process_temp_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
    ]
    X = df[features]
    y = df["Machine failure"]
    return X, y


def train_model(X_train, y_train):
    # Best configuration from 1c: rf-exp-3 (n_estimators=50, max_depth=10, random_state=42)
    clf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
    clf.fit(X_train, y_train)
    return clf


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = train_model(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    joblib.dump(model, "model.joblib")
    with open("metrics.json", "w") as f:
        json.dump({"accuracy": acc, "f1_score": f1}, f, indent=2)

    print(f"Saved model.joblib & metrics.json | Accuracy: {acc:.4f} | F1: {f1:.4f}")
