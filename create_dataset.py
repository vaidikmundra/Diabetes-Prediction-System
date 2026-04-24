from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    pregnancies = rng.integers(0, 13, rows)
    glucose = rng.normal(125, 35, rows).clip(70, 260)
    blood_pressure = rng.normal(75, 12, rows).clip(45, 130)
    skin_thickness = rng.normal(24, 10, rows).clip(5, 80)
    insulin = rng.normal(90, 60, rows).clip(15, 400)
    bmi = rng.normal(31, 7, rows).clip(16, 55)
    diabetes_pedigree = rng.normal(0.55, 0.25, rows).clip(0.05, 2.5)
    age = rng.integers(21, 82, rows)
    cholesterol = rng.normal(205, 42, rows).clip(110, 360)
    hba1c = rng.normal(6.2, 1.2, rows).clip(4.2, 13.5)

    score = (
        0.03 * (glucose - 110)
        + 0.02 * (cholesterol - 180)
        + 0.12 * (hba1c - 5.5)
        + 0.04 * (bmi - 25)
        + 0.01 * (age - 35)
        + 0.03 * pregnancies
        + 0.9 * diabetes_pedigree
        - 0.01 * (blood_pressure - 75)
        - 0.003 * (insulin - 80)
        + rng.normal(0, 1.0, rows)
    )
    probability = 1 / (1 + np.exp(-score))
    outcome = (probability > 0.52).astype(int)

    return pd.DataFrame(
        {
            "Pregnancies": pregnancies,
            "Glucose": np.round(glucose, 1),
            "BloodPressure": np.round(blood_pressure, 1),
            "SkinThickness": np.round(skin_thickness, 1),
            "Insulin": np.round(insulin, 1),
            "BMI": np.round(bmi, 1),
            "DiabetesPedigreeFunction": np.round(diabetes_pedigree, 3),
            "Age": age,
            "Cholesterol": np.round(cholesterol, 1),
            "HbA1c": np.round(hba1c, 1),
            "Outcome": outcome,
        }
    )


def main() -> None:
    output = Path("data/diabetes_dataset.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_dataset()
    frame.to_csv(output, index=False)
    print(f"Dataset generated: {output} ({len(frame)} rows)")


if __name__ == "__main__":
    main()
