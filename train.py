"""Train and evaluate classifiers for scikit-learn's Wine dataset."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
NEIGHBOR_COUNTS = (3, 5, 7, 9, 11)
PLOT_FEATURES = {
    "flavanoids": "Flavanoids",
    "color_intensity": "Color intensity",
    "proline": "Proline",
}


def plot_distributions(X_train, y_train, class_names):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), layout="constrained")
    fig.suptitle(f"Chemical measurements by cultivar (training n = {len(y_train)})")
    colors = ("#235cc4", "#00785e", "#a34619")
    for ax, (feature, label) in zip(axes, PLOT_FEATURES.items()):
        bins = np.histogram_bin_edges(X_train[feature], bins=12)
        for cultivar_id, (name, color) in enumerate(zip(class_names, colors)):
            ax.hist(
                X_train.loc[y_train == cultivar_id, feature],
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                color=color,
                label=f"{name} (n={int((y_train == cultivar_id).sum())})",
            )
        ax.set_xlabel(label)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Density within cultivar")
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(ARTIFACT_DIR / "feature_distributions.png", dpi=160)
    plt.close(fig)


def plot_correlations(X_train):
    correlations = X_train.corr(method="pearson")
    labels = [
        feature.replace("od280/od315_of_diluted_wines", "OD280/OD315 ratio").replace("_", " ")
        for feature in X_train.columns
    ]
    fig, ax = plt.subplots(figsize=(10.5, 9), layout="constrained")
    heatmap = ax.imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=50, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title(f"Pearson correlations among training predictors (n = {len(X_train)})")
    for (row, col), value in np.ndenumerate(correlations.to_numpy()):
        color = "white" if abs(value) > 0.58 else "#1e2430"
        ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(heatmap, ax=ax, label="Pearson r", shrink=0.8)
    fig.savefig(ARTIFACT_DIR / "correlation_heatmap.png", dpi=160)
    plt.close(fig)


def evaluate_on_test(model, X_test, y_test, class_names):
    labels = list(range(len(class_names)))
    predictions = model.predict(X_test)
    predicted_probabilities = model.predict_proba(X_test)
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    correct = int(np.trace(matrix))
    interval = binomtest(correct, len(y_test)).proportion_ci(method="wilson")
    errors = [
        {
            "dataset_row": int(row),
            "actual": class_names[actual],
            "predicted": class_names[predicted],
            "probabilities": dict(zip(class_names, probabilities.tolist())),
        }
        for row, actual, predicted, probabilities in zip(
            X_test.index, y_test, predictions, predicted_probabilities
        )
        if actual != predicted
    ]
    return {
        "accuracy": report["accuracy"],
        "correct": correct,
        "total": len(y_test),
        "accuracy_wilson_95_ci": [interval.low, interval.high],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {name: report[name] for name in class_names},
        "confusion_matrix_labels": class_names,
        "confusion_matrix": matrix.tolist(),
        "misclassifications": errors,
    }


def main():
    ARTIFACT_DIR.mkdir(exist_ok=True)
    wine = load_wine(as_frame=True)
    X, y = wine.data, wine.target
    class_names = wine.target_names.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )

    full_counts = y.value_counts().sort_index().tolist()
    train_counts = y_train.value_counts().sort_index().tolist()
    test_counts = y_test.value_counts().sort_index().tolist()
    dataset_summary = {
        "n_samples": len(X),
        "n_features": X.shape[1],
        "feature_order": X.columns.tolist(),
        "target_names": class_names,
        "missing_by_column": wine.frame.isna().sum().to_dict(),
        "duplicate_rows": int(wine.frame.duplicated().sum()),
        "duplicate_predictor_rows": int(X.duplicated().sum()),
        "class_counts": dict(zip(class_names, full_counts)),
        "train_class_counts": dict(zip(class_names, train_counts)),
        "test_class_counts": dict(zip(class_names, test_counts)),
    }
    preview = wine.frame.head(10).assign(cultivar=y.head(10).map(dict(enumerate(class_names))))
    preview_text = preview.to_string()
    (ARTIFACT_DIR / "first_10_rows.txt").write_text(preview_text + "\n", encoding="utf-8")
    print(f"Dataset shape: {X.shape}. Target names: {', '.join(class_names)}")
    print(f"Missing values: {sum(dataset_summary['missing_by_column'].values())}")
    print(f"Duplicate rows: {dataset_summary['duplicate_rows']}")
    print(f"Class counts: {dataset_summary['class_counts']}")
    print(preview_text)
    plot_distributions(X_train, y_train, class_names)
    plot_correlations(X_train)

    models = {
        "most_frequent": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "unscaled_knn_5": make_pipeline(KNeighborsClassifier(n_neighbors=5)),
    }
    knn_names = []
    for neighbors in NEIGHBOR_COUNTS:
        name = f"scaled_knn_{neighbors}"
        models[name] = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=neighbors))
        knn_names.append(name)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    cv_results = {}
    print("\nTraining cross-validation (mean +/- sample SD)")
    for name, model in models.items():
        scores = cross_validate(
            model, X_train, y_train, cv=cv, scoring=("accuracy", "f1_macro"), error_score="raise"
        )
        cv_results[name] = {}
        for metric in ("accuracy", "f1_macro"):
            fold_scores = scores[f"test_{metric}"]
            cv_results[name][metric] = {
                "mean": float(fold_scores.mean()),
                "std": float(fold_scores.std(ddof=1)),
                "fold_scores": fold_scores.tolist(),
            }
        accuracy = cv_results[name]["accuracy"]
        macro_f1 = cv_results[name]["f1_macro"]
        print(
            f"{name:22} accuracy {accuracy['mean']:.4f} +/- {accuracy['std']:.4f}"
            f"  macro F1 {macro_f1['mean']:.4f} +/- {macro_f1['std']:.4f}"
        )

    def cv_rank(name):
        result = cv_results[name]
        return result["f1_macro"]["mean"], result["accuracy"]["mean"]

    best_knn = max(knn_names, key=cv_rank)
    finalists = ["most_frequent", "logistic_regression", best_knn]
    # Freeze the choice before reviewing any holdout scores.
    selected = max(finalists, key=cv_rank)
    test_results = {}
    print(f"\nFinal holdout ({len(y_test)} wines). CV-selected model: {selected}")
    for name in finalists:
        model = models[name].fit(X_train, y_train)
        result = evaluate_on_test(model, X_test, y_test, class_names)
        test_results[name] = result
        print(
            f"{name:22} accuracy {result['accuracy']:.4f}"
            f"  macro F1 {result['macro_f1']:.4f} ({result['correct']}/{result['total']})"
        )

    selected_result = test_results[selected]
    fig, ax = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
    ConfusionMatrixDisplay(
        np.array(selected_result["confusion_matrix"]), display_labels=class_names
    ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Held-out confusion matrix (n = {len(y_test)})")
    fig.savefig(ARTIFACT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    metrics = {
        "dataset": dataset_summary,
        "split": {"test_size": TEST_SIZE, "stratified": True, "random_state": SEED},
        "cv": {"n_splits": CV_FOLDS, "stratified": True, "shuffle": True, "random_state": SEED},
        "cross_validation": cv_results,
        "selected_knn": best_knn,
        "selected_model": selected,
        "held_out": test_results,
    }
    (ARTIFACT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    joblib.dump(models[selected], PROJECT_DIR / "model.joblib")
    print(f"Saved model.joblib and metrics/figures in {ARTIFACT_DIR.name}/")


if __name__ == "__main__":
    main()
