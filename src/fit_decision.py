import pandas as pd

# ---------------------------
# Decision rules
# ---------------------------
MIN_SKILL_PCT = 60
MIN_EXPERIENCE = 2

def decide_fit(row):
    reasons = []

    if row["skill_match_pct"] < MIN_SKILL_PCT:
        reasons.append(
            f"Only {row['skill_match_pct']}% required skills matched"
        )

    if row["experience_years"] < MIN_EXPERIENCE:
        reasons.append(
            f"Experience is {row['experience_years']} years, below requirement"
        )

    if row["education_relevant"] == 0:
        reasons.append("Relevant education not found")

    if len(reasons) == 0:
        return "Fit", "Meets skill, experience, and education requirements"
    else:
        return "Not Fit", "; ".join(reasons)


def main():
    df = pd.read_csv("data/features.csv")

    decisions = df.apply(decide_fit, axis=1, result_type="expand")
    df["fit_label"] = decisions[0]
    df["decision_reason"] = decisions[1]

    df.to_csv("data/labeled_features.csv", index=False)

    print("✅ Fit / Not Fit decisions generated (labeled_features.csv created)")


if __name__ == "__main__":
    main()
