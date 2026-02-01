import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def main():
    # Load data
    df = pd.read_csv("data/labeled_features.csv")
    df["fit_label"] = df["fit_label"].map({"Fit": 1, "Not Fit": 0})

    X = df[["skill_match_pct", "experience_years", "education_relevant"]]
    y = df["fit_label"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train model
    model = LogisticRegression(class_weight="balanced")
    model.fit(X_train, y_train)

    # SHAP setup
    shap.initjs()
    explainer = shap.LinearExplainer(model, X_train)
    shap_values = explainer.shap_values(X_test)

    # -----------------------------
    # GLOBAL EXPLANATION
    # -----------------------------
    shap.summary_plot(
        shap_values,
        X_test,
        feature_names=X.columns
    )

    # -----------------------------
    # LOCAL EXPLANATION (ONE RESUME)
    # -----------------------------
    sample_index = 0

    print("Resume feature values:")
    print(X_test.iloc[sample_index])

    # LOCAL SHAP BAR PLOT (SAFE)
    shap.summary_plot(
    shap_values[sample_index:sample_index+1],
    X_test.iloc[sample_index:sample_index+1],
    plot_type="bar"
)


    # Optional: force plot
    shap.force_plot(
        explainer.expected_value,
        shap_values[sample_index],
        X_test.iloc[sample_index],
        matplotlib=True
    )

if __name__ == "__main__":
    main()
