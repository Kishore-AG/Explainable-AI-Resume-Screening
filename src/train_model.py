import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def main():
    # Load labeled data
    df = pd.read_csv("data/labeled_features.csv")

    # Encode target
    df["fit_label"] = df["fit_label"].map({"Fit": 1, "Not Fit": 0})

    # Select features
    X = df[["skill_match_pct", "experience_years", "education_relevant"]]
    y = df["fit_label"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train model
    model = LogisticRegression(class_weight="balanced")
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Evaluation
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    import joblib
    joblib.dump(model, "models/resume_model.pkl")

if __name__ == "__main__":
    main()

