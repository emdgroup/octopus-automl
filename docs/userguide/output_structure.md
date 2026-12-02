# Understanding the Output

After `study.fit()` completes, Octopus writes all results to a timestamped
directory. This page explains the directory layout, what each file contains,
and how to load results programmatically.

## Output directory

The root output directory is created inside `studies_directory` (default:
`./studies/`) with the pattern:

```
{studies_directory}/{study_name}-{YYYYMMDD_HHMMSS}/
```

You can access the path after fitting via `study.output_path`.

## Directory tree

A typical study with 5 outer splits and a two-task workflow (e.g., ROC → Tako)
produces the following structure:

```
my_study-20260409_143000/
├── study_config.json
├── study_meta.json
├── data_raw.parquet
├── data_prepared.parquet
├── health_check_report.csv
├── study.log
│
├── outersplit0/
│   ├── split_row_ids.json
│   ├── task0/                      # ROC
│   │   ├── config/
│   │   │   ├── task_config.json
│   │   │   ├── feature_cols.json
│   │   │   └── feature_groups.json
│   │   └── results/
│   │       └── best/
│   │           └── selected_features.json
│   └── task1/                      # Tako
│       ├── config/
│       │   └── ...
│       └── results/
│           ├── best/
│           │   ├── selected_features.json
│           │   ├── scores.parquet
│           │   ├── predictions.parquet
│           │   ├── feature_importances.parquet
│           │   └── model/
│           │       ├── model.joblib
│           │       └── predictor.json
│           ├── ensemble_selection/
│           │   └── ...
│           └── optuna_results.parquet
├── outersplit1/
│   └── ...
└── outersplit4/
    └── ...
```

## Study-level files

| File | Description |
|------|-------------|
| `study_config.json` | Complete study configuration (study parameters, workflow definition, feature columns, target column, plus the `prepared` section written during data preparation). Useful for reproducibility. |
| `study_meta.json` | Metadata: package name, Octopus version, Python version, and creation timestamp. |
| `data_raw.parquet` | The original input DataFrame as passed to `fit()`. |
| `data_prepared.parquet` | Prepared DataFrame with the internal columns `row_id` and `datasplit_group` added. |
| `health_check_report.csv` | Data quality report with one row per issue found. See [Data Health Check](health_check.md). |
| `study.log` | Full execution log. |

## Outer split level

Each `outersplitN/` directory corresponds to one iteration of the
[outer cross-validation loop](../concepts/nested_cv.md#outer-loop-performance-estimation).

**`split_row_ids.json`** contains the train+dev and test row IDs for this split:

```json
{
  "row_id_col": "row_id",
  "traindev_row_ids": [0, 1, 3, 5, ...],
  "test_row_ids": [2, 4, 7, ...]
}
```

## Task level

Each `taskN/` directory holds the configuration and results for one
[workflow task](../concepts/workflow/index.md).

### config/

| File | Description |
|------|-------------|
| `task_config.json` | Task configuration: `task_id`, `depends_on`, `description` and all module parameters. The module type itself is recorded in the `workflow` section of `study_config.json`. |
| `feature_cols.json` | Input feature columns received by this task. |
| `feature_groups.json` | Correlation-based groups of input features (`{"group0": [...], ...}`), used for group permutation importance. |

### results/

Results are organized by result type:

- **`best/`** — the best single-trial result (always present for
  [Tako](../concepts/workflow/tako.md) tasks).
- **`ensemble_selection/`** — the ensemble result when
  `ensemble_selection=True` is set on the Tako task.

Each result directory contains `selected_features.json`. The parquet files are
only written when the module produced non-empty data for them, and `model/` only
when the module returns a fitted model. Feature-selection modules such as ROC
and MRMR typically write only `selected_features.json`, Boruta adds scores and
feature importances, and Tako and AutoGluon usually write all files. A file can
still be missing; for example, AutoGluon writes no `feature_importances.parquet`
when none of its trained models qualifies for feature importance.

| File | Description |
|------|-------------|
| `selected_features.json` | Features selected by this task (JSON list), passed on to dependent tasks. |
| `scores.parquet` | Performance metrics in long format. Columns: `metric`, `partition` (`train`, `dev`, `test`), `aggregation` (`per_split`, `avg`, `ensemble`), `split` (inner split, empty for aggregated rows), `value`. |
| `predictions.parquet` | Predictions per row for each inner split and the ensemble. Columns: `row_id`, `prediction`, `outer_split_id`, `inner_split_id` (inner split number or `ensemble`), `partition`, `task_id`, the target column, and for classification one probability column per class label (e.g. `0`, `1`). |
| `feature_importances.parquet` | Feature importances in long format. Columns: `feature`, `importance`, `fi_method` (e.g. `internal`, `permutation`), `fi_dataset` (partition the importance was computed on), `training_id` (one inner-split model, or an aggregate such as `mean` or `count`). |
| `model/model.joblib` | Serialized fitted model. For Tako this combines the models of all inner splits (see [Bag](../concepts/terminology.md#bag)). |
| `model/predictor.json` | Predictor metadata (`selected_features`). |

All three parquet files also have a `module` and a `result_type` column.

**`optuna_results.parquet`** (Tako tasks only) sits directly under `results/`
and contains all Optuna trial results in long format, one row per trial and
hyperparameter. Columns: `outer_split_id`, `task_id`, `trial`, `value`
(objective value), `model_type`, `hyper_param`, `param_value`.

## Loading results programmatically

### StudyDiagnostics

The simplest way to access results across all outer splits:

```python
from octopus.diagnostics import StudyDiagnostics

diag = StudyDiagnostics("studies/my_study-20260409_143000")

# Aggregated DataFrames across all outer splits and tasks
diag.predictions       # all predictions
diag.fi                # all feature importances
diag.optuna_trials     # all Optuna trial results
diag.scores            # all performance scores
```


### OctoTestEvaluator

To evaluate a specific task on the held-out outer test data:

```python
from octopus.poststudy import OctoTestEvaluator, load_study_information

study_info = load_study_information("studies/my_study-20260409_143000")
evaluator = OctoTestEvaluator(study_info=study_info, task_id=1)

evaluator.performance()   # test scores per outer split
evaluator.predict()       # test predictions per outer split
```

To score new data, use `OctoPredictor` instead (see
[Predictions on New Data](../predictions/predict_new_data.md)).

See the [API Reference](../reference/poststudy.md) for full details.
