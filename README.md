# Wine cultivar classification

This project predicts one of three wine cultivars from 13 chemical measurements. It uses the Wine dataset bundled with scikit-learn, so training needs no separate dataset download. [Dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html)

## Run locally

Use Python 3.10–3.13 and pip on a standard CPU. The included artifacts were generated with Python 3.12 on Windows. From the extracted project folder, run the following in PowerShell. The first two commands create a virtual environment and install the pinned dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe predict.py 14.23 1.71 2.43 15.6 127 2.8 3.06 0.28 2.29 5.64 1.04 3.92 1065
```

On macOS or Linux, create the environment with `python3 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python` in the remaining commands.

Training regenerates `model.joblib` and the files in `artifacts/`. The archive already includes the fitted pipeline, so you can run prediction after installing the dependencies. The example above is also in [example_input.txt](example_input.txt) and comes from the first dataset record. It is a smoke test for the CLI.

Supply raw values in the units used by the Wine dataset. The CLI requires exactly 13 finite numeric values and prints the numeric `cultivar_id` and a class-ID-to-probability mapping as JSON. IDs 0, 1 and 2 correspond to `class_0`, `class_1` and `class_2`. Use `python predict.py --help` to see the input order.

| Position | Feature | Position | Feature |
| ---: | --- | ---: | --- |
| 1 | `alcohol` | 8 | `nonflavanoid_phenols` |
| 2 | `malic_acid` | 9 | `proanthocyanins` |
| 3 | `ash` | 10 | `color_intensity` |
| 4 | `alcalinity_of_ash` | 11 | `hue` |
| 5 | `magnesium` | 12 | `od280/od315_of_diluted_wines` |
| 6 | `total_phenols` | 13 | `proline` |
| 7 | `flavanoids` | | |

Only load trusted joblib files and use the dependency versions listed in `requirements.txt` with the included artifact. [Model persistence documentation](https://scikit-learn.org/stable/model_persistence.html)

## FastAPI bonus

After installing the requirements, start the local API from the project folder. It loads `model.joblib` at startup.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

On macOS or Linux, use `./.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. Open [interactive API docs](http://127.0.0.1:8000/docs) or send the following request from a second PowerShell window.

```powershell
$body = '{"measurements":[14.23,1.71,2.43,15.6,127,2.8,3.06,0.28,2.29,5.64,1.04,3.92,1065]}'
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/predict' -ContentType 'application/json' -Body $body | ConvertTo-Json -Depth 3
```

`POST /predict` accepts 13 finite JSON numbers in the feature order above. The example returns HTTP 200 with `cultivar_id` equal to `0` and probabilities keyed by `"0"`, `"1"` and `"2"`. Invalid requests return HTTP 422. The API and CLI share the same prediction code. [FastAPI request body documentation](https://fastapi.tiangolo.com/tutorial/body/)

## Exploration

[The first 10 rows](artifacts/first_10_rows.txt) show all 13 measurements and the target for dataset rows 0–9. All ten belong to `class_0`, so this preview illustrates the dataset's ordering. The full dataset contains 178 rows and has zero missing values, duplicate rows or duplicate predictor vectors.

| Cultivar | Full dataset | Training | Held-out test |
| --- | ---: | ---: | ---: |
| `0 / class_0` | 59 | 47 | 12 |
| `1 / class_1` | 71 | 57 | 14 |
| `2 / class_2` | 48 | 38 | 10 |
| **Total** | **178** | **142** | **36** |

[Feature distributions](artifacts/feature_distributions.png) show flavanoids, color intensity and proline by cultivar. [Correlation heatmap](artifacts/correlation_heatmap.png) shows Pearson correlations among all 13 predictors. Both figures use the training data.

1. Flavanoid medians were 2.940, 2.010 and 0.675 for classes 0, 1 and 2, respectively. Color intensity was lowest for class 1 (median 2.90) and highest for class 2 (7.40). The separation along both measurements makes them plausible predictors, with overlap visible in their distributions.
2. Class 0 had a median proline value of 1,080, compared with 495 for class 1 and 622.5 for class 2. High proline helps distinguish class 0. The heatmap also shows that flavanoids and total phenols were strongly correlated (`r = 0.86`), so those two measurements convey partly overlapping information.

## Preprocessing and model comparison

The split is stratified with `test_size=0.20` and `random_state=42`. All models use the same training-only validation folds from `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. For KNN and logistic regression, the standardizer is fitted inside each pipeline on the fitting fold and reused for that fold's validation rows. Finalist pipelines learn their scaling parameters from the 142 training wines before the held-out predictions are made. [StandardScaler documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)

KNN with Euclidean distance ranks points using the sum of squared feature differences. A large-unit feature such as proline can account for much of that sum. Standardization subtracts the training mean and divides by the training standard deviation for each feature. A difference of one training standard deviation then contributes equally to the squared distance for any one predictor. [KNeighborsClassifier documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)

The assignment names KNN and leaves the baseline and second classifier unspecified. The baseline is `DummyClassifier(strategy="most_frequent")`. The second classifier is a regularized multinomial logistic regression, which provides a linear comparison to KNN. An unscaled KNN with five neighbors measures the effect of scaling against the same five-neighbor model with scaling. The scaled KNN runs vary `n_neighbors` across 3, 5, 7, 9 and 11 with uniform voting.

| Model | CV accuracy | CV macro F1 |
| --- | ---: | ---: |
| Most-frequent baseline | 0.4012 ± 0.0115 | 0.1909 ± 0.0039 |
| **Scaled logistic regression** | **0.9791 ± 0.0310** | **0.9796 ± 0.0305** |
| Unscaled KNN, k=5 | 0.7047 ± 0.0432 | 0.6850 ± 0.0384 |
| Scaled KNN, k=3 | 0.9369 ± 0.0284 | 0.9387 ± 0.0299 |
| Scaled KNN, k=5 | 0.9507 ± 0.0394 | 0.9512 ± 0.0408 |
| Scaled KNN, k=7 | 0.9579 ± 0.0453 | 0.9579 ± 0.0463 |
| Scaled KNN, k=9 | 0.9507 ± 0.0394 | 0.9512 ± 0.0408 |
| Scaled KNN, k=11 | 0.9579 ± 0.0453 | 0.9579 ± 0.0463 |

Scores are five-fold means ± sample standard deviation across folds. With five neighbors, scaling raised mean macro F1 from 0.6850 to 0.9512. Training CV ranked configurations by mean macro F1, then by mean accuracy. The seven- and eleven-neighbor configurations tied on both metrics, so the first tested of the tied configurations (seven neighbors) advanced to final evaluation.

## Held-out evaluation and model choice

| Finalist | Correct | Accuracy | Macro F1 | 95% Wilson interval for accuracy |
| --- | ---: | ---: | ---: | ---: |
| Most-frequent baseline | 14 / 36 | 0.3889 | 0.1867 | 0.2478–0.5514 |
| **Scaled logistic regression** | **35 / 36** | **0.9722** | **0.9710** | **0.8583–0.9951** |
| Scaled KNN, k=7 | 36 / 36 | 1.0000 | 1.0000 | 0.9036–1.0000 |

Accuracy is the fraction of correctly classified wines. Macro F1 takes the harmonic mean of precision and recall for each cultivar and averages those three F1 values, giving each cultivar equal weight regardless of support. The baseline gets 38.9% accuracy by always predicting class 1. Its macro F1 is 0.1867 because it misses every class 0 and class 2 wine.

**Selected pipeline.** Logistic regression led training CV in mean macro F1 (0.9796 versus 0.9579 for the best KNN) and had lower fold-to-fold variation. Seven-neighbor KNN led the held-out comparison by one wine. That is a difference of 2.8 percentage points on this split, so the final artifact keeps the CV-selected logistic regression and uses the holdout to report its performance. The scaler and classifier are stored together in `model.joblib`.

| Actual cultivar | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `class_0` | 1.0000 | 1.0000 | 1.0000 | 12 |
| `class_1` | 0.9333 | 1.0000 | 0.9655 | 14 |
| `class_2` | 1.0000 | 0.9000 | 0.9474 | 10 |

| Actual ↓ / Predicted → | `class_0` | `class_1` | `class_2` |
| --- | ---: | ---: | ---: |
| `class_0` | 12 | 0 | 0 |
| `class_1` | 0 | 14 | 0 |
| `class_2` | 0 | 1 | 9 |

The [confusion matrix figure](artifacts/confusion_matrix.png) shows the selected model's single error. The wine at zero-based dataset row 134 belonged to class 2 and was predicted as class 1 with probability 0.540, compared with 0.453 for class 2. Its flavanoids value of 0.58 is close to the class 2 training median of 0.675, while its color intensity of 5.45 falls between the class 1 and class 2 medians. This illustrates that a wine can have a strong signal for one cultivar on one feature and a less decisive signal on another. The error lowers class 2 recall to 9 of 10 and class 1 precision to 14 of 15.

With 36 test wines and only 10–14 per class, both aggregate accuracy and per-class recall can shift substantially with a few observations. The Wilson intervals describe sampling uncertainty for accuracy on similar wines. They leave room for considerably lower accuracy even after a perfect result on this split. The CV standard deviations describe variation across the five folds. Generalization to new regions, cultivars or measurement protocols and probability calibration were unevaluated.

[Full metrics](artifacts/metrics.json) include all fold scores, class-level results, labeled confusion matrices and row-level errors for each held-out finalist.

## Special reasoning question

If color intensity were recorded on a much larger numerical scale, unscaled KNN could choose neighbors mainly by color intensity. A tenfold increase in that feature's difference contributes 100 times as much to squared Euclidean distance. A wine could then be assigned the cultivar whose wines are closest in color intensity, even when the other measurements favor another class.

With standardization, a consistent positive unit conversion applied to both training and future inputs cancels out when the scaler is fitted in the new units. If a caller supplies only a new sample in different units, the saved scaler still uses the original training mean and standard deviation. Its transformed value can become extreme and change the prediction, so convert incoming color intensity to the training units before calling the saved pipeline.

For the example input, the saved logistic regression predicts cultivar 0. Changing only color intensity from 5.64 to 56.4 makes it predict cultivar 2. This experiment uses a training record as a demonstration of a unit mismatch.

## AI Assistance Disclosure

AI-assisted tools were used during the development process for conceptual clarification, debugging support, code review, and documentation refinement. These tools served as supplementary development resources.

The implementation, model selection, evaluation methodology, and interpretation of results were reviewed and validated by me. 
