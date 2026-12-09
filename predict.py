"""Predict a wine cultivar from 13 measurements in load_wine() column order."""

import argparse
import json
from math import isfinite
from pathlib import Path

import joblib
import pandas as pd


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
        default=Path(__file__).resolve().with_name("model.joblib"),
        help="path to a trusted model.joblib file (default: beside predict.py)",
    )
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"model file {args.model} was not found. Run python train.py first")
    model = joblib.load(args.model)
    if tuple(getattr(model, "feature_names_in_", ())) != FEATURE_ORDER:
        parser.error("the model does not use the expected Wine feature order")

    measurements = pd.DataFrame([args.measurements], columns=FEATURE_ORDER)
    cultivar_id = int(model.predict(measurements)[0])
    probabilities = model.predict_proba(measurements)[0]
    result = {
        "cultivar_id": cultivar_id,
        "probabilities": {
            str(class_id): float(probability)
            for class_id, probability in zip(model.classes_, probabilities)
        },
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
