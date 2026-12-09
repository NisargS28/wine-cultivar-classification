"""Predict a wine cultivar from 13 measurements in load_wine() column order."""

import argparse
import json
from math import isfinite
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().with_name("model.joblib")
FEATURE_ORDER = (
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280/od315_of_diluted_wines",
    "proline",
)


def finite_float(value):
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{value!r} is not a numeric measurement") from error
    if not isfinite(number):
        raise argparse.ArgumentTypeError(f"{value!r} must be finite")
    return number


def load_pipeline(path=MODEL_PATH):
    """Load the saved model and verify its input schema."""
    if not path.is_file():
        raise FileNotFoundError(f"model file {path} was not found. Run python train.py first")
    model = joblib.load(path)
    if tuple(getattr(model, "feature_names_in_", ())) != FEATURE_ORDER:
        raise ValueError("the model does not use the expected Wine feature order")
    return model


def predict_cultivar(model, measurements):
    """Run the saved pipeline on one row of validated measurements."""
    row = pd.DataFrame([measurements], columns=FEATURE_ORDER)
    cultivar_id = int(model.predict(row)[0])
    probabilities = model.predict_proba(row)[0]
    return {
        "cultivar_id": cultivar_id,
        "probabilities": {
            str(class_id): float(probability)
            for class_id, probability in zip(model.classes_, probabilities)
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Feature order: " + ", ".join(FEATURE_ORDER),
    )
    parser.add_argument(
        "measurements", type=finite_float, nargs=len(FEATURE_ORDER), metavar="VALUE"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help="path to a trusted model.joblib file (default: beside predict.py)",
    )
    args = parser.parse_args()
    try:
        model = load_pipeline(args.model)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    result = predict_cultivar(model, args.measurements)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
