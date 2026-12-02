# Feature Importance

Octopus computes feature importances at two points:

1. **During the study** — Tako and AutoGluon compute importances on dev
   (out-of-fold) data, and Boruta reports the internal importances of its
   model. ROC and MRMR compute none. Tako's importances drive its feature
   selection and are passed on to downstream tasks (e.g.
   [MRMR](workflow/mrmr.md)).
2. **After the study** — the post-study API (`OctoTestEvaluator` and
   `OctoPredictor`) recomputes importances from the saved models on the
   held-out outer test data or on new data.

## Methods

| Method | Identifier | Works with | Notes |
| --- | --- | --- | --- |
| Internal | `internal` | Tree-based and linear models | Uses the model's `feature_importances_` or coefficient magnitudes. Fast, but computed on training data. |
| Permutation | `permutation` | Any model | Shuffles one feature at a time and measures the drop in the target metric. |
| Group permutation | `group_permutation` | Any model | Permutation importance for individual features **and** correlated feature groups. Tako includes groups when computing `permutation`; the post-study API uses the `group_permutation` identifier. |
| SHAP | `shap` | Any model | Model-agnostic Shapley values (kernel, permutation or exact explainer). |
| LOFO | `lofo` | Any model | Leave-one-feature-out. |
| Constant | `constant` | Any model | Assigns equal importance to all features (fallback). |

The identifiers are available as enums: `octopus.types.FIComputeMethod`
(used when configuring workflow tasks) and `octopus.types.FIType` (used in the
post-study API).

## During the study

### Tako

Each [Tako](workflow/tako.md) task computes importances for its best model on
the dev partitions of the inner splits. Choose the methods with
`fi_methods` (default: permutation):

```python
from octopus.modules import Tako
from octopus.types import FIComputeMethod, ModelName

Tako(
    task_id=0,
    depends_on=None,
    models=[ModelName.ExtraTreesClassifier],
    fi_methods=[FIComputeMethod.PERMUTATION, FIComputeMethod.SHAP],
)
```

Supported values for `fi_methods` are `permutation`, `shap` and `constant`.

Tako selects features with non-zero individual importance, using permutation,
SHAP or constant importance in that priority order. A correlated group can
contribute multiple features, or none if all individual importances are zero.
These selected features are what Tako hands on to the next task.

The results are stored per outer split in `feature_importances.parquet`, see
[Understanding the Output](../userguide/output_structure.md).

### MRMR

[MRMR](workflow/mrmr.md) reuses the importances of the task it depends on as
relevance scores. Select which importance method to read with
`feature_importance_method` and how to aggregate across inner splits with
`feature_importance_type`:

```python
from octopus.modules import Mrmr

Mrmr(
    task_id=1,
    depends_on=0,
    n_features=15,
    feature_importance_method="permutation",  # or "shap"
    feature_importance_type="mean",
)
```

The chosen method must have been computed by the upstream task (e.g. include it
in the upstream Tako's `fi_methods`). MRMR also accepts `lofo`, but Tako's
`fi_methods` only allows `permutation`, `shap` and `constant`, so a Tako
upstream task cannot provide LOFO importances.

### Boruta and ROC

[Boruta](workflow/boruta.md) uses the internal importances of a tree-based
model against shadow features to decide which features to keep.
[ROC](workflow/roc.md) removes correlated features and does not compute
importances itself.

## After the study

Use `OctoTestEvaluator` to compute importances on each outer split's held-out
test data:

```python
from octopus.poststudy import OctoTestEvaluator, load_study_information
from octopus.poststudy.analysis.plots import fi_plot
from octopus.poststudy.analysis.tables import fi_ensemble_table

study_info = load_study_information("studies/my_study-20260409_143000")
evaluator = OctoTestEvaluator(study_info=study_info, task_id=0)

# Permutation importance per feature and per feature group
fi_perm = evaluator.calculate_fi(fi_type="group_permutation", n_repeats=10)
fi_plot(fi_perm).show()

# SHAP importance
fi_shap = evaluator.calculate_fi(fi_type="shap", shap_type="kernel")
fi_ensemble_table(fi_shap).head(10)
```

`OctoPredictor` offers the same method for new data, which must contain the
feature and target columns:

```python
from octopus.poststudy import OctoPredictor

predictor = OctoPredictor(study_info=study_info, task_id=0)
fi_new = predictor.calculate_fi(new_df, fi_type="permutation", n_repeats=10)
```

Both return a DataFrame with per-split and ensemble rows, including p-values
and confidence intervals for permutation importance.

See the [classification analysis](../post_study_analysis/analysis_classification.md)
and [prediction](../predictions/predict_new_data.md) examples for complete
walkthroughs, and the [API reference](../reference/poststudy.md) for all
parameters.

## Choosing a method

- **Permutation** is the safest default: model-agnostic and measured on data
  the model has not been trained on.
- **Group permutation** is preferable when features are strongly correlated —
  permuting a single correlated feature underestimates its importance because
  the model can fall back on its correlated partners.
- **SHAP** captures how much each feature contributes to individual
  predictions, but it is slower. Octopus reports only the mean absolute SHAP
  value per feature, so its output cannot be used to explain individual
  predictions.
- **Internal** importances are cheap but are computed on training data and can
  be biased towards high-cardinality features.
