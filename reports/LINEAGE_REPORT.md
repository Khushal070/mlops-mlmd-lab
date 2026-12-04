# Lineage report

Generated 2026-12-04 00:31 UTC from the run's metadata store, committed as `reports/metadata.sqlite`.

## Data

| Batch | Rows | Months | Purchase rate |
|---|---|---|---|
| train (Feb-Sep) | 7056 | Feb, Mar, May, Jun, Jul, Aug, Sep | 0.116 |
| new batch (Oct-Dec) | 5274 | Oct, Nov, Dec | 0.207 |

## Lineage graph

```mermaid
flowchart LR
  a1(["Examples 1"])
  a2(["ExampleStatistics 2"])
  a3(["Schema 3"])
  a4(["Examples 4"])
  a5(["ExampleStatistics 5"])
  a6(["ServingAnomalies 6"])
  a7(["Schema 7"])
  a8(["ExampleAnomalies 8"])
  a9(["ServingAnomalies 9"])
  a10(["Model 10"])
  a11(["ModelRun 11"])
  a12(["ModelEvaluation 12"])
  a13(["ModelBlessing 13"])
  e1["CsvExampleGen 1"]
  e2["StatisticsGen 2"]
  e3["SchemaGen 3"]
  e4["NewBatchExampleGen 4"]
  e5["NewBatchStatisticsGen 5"]
  e6["ServingValidation 6"]
  e7["ImportSchemaGen 7"]
  e8["SchemaCuration 8"]
  e9["ExampleValidator 9"]
  e10["ServingValidation 10"]
  e11["Trainer 11"]
  e12["Evaluator 12"]
  a1 -->|examples| e11
  a1 -->|examples| e12
  a1 -->|examples| e2
  a10 -->|model| e12
  a2 -->|previous_statistics| e10
  a2 -->|statistics| e3
  a2 -->|statistics| e9
  a3 -->|schema| e6
  a3 -->|inferred_schema| e8
  a4 -->|examples| e5
  a5 -->|statistics| e10
  a5 -->|statistics| e6
  a7 -->|schema| e10
  a7 -->|schema| e11
  a7 -->|schema| e9
  e1 -->|examples| a1
  e10 -->|anomalies| a9
  e11 -->|model| a10
  e11 -->|model_run| a11
  e12 -->|evaluation| a12
  e12 -->|blessing| a13
  e2 -->|statistics| a2
  e3 -->|schema| a3
  e4 -->|examples| a4
  e5 -->|statistics| a5
  e6 -->|anomalies| a6
  e7 -->|schema| a7
  e8 -->|curated_schema| a7
  e9 -->|anomalies| a8
  classDef artifact fill:#dbe8f2,stroke:#2c6e9b,color:#1f2a30
  classDef tfx fill:#f1e6cf,stroke:#7a5c1e,color:#1f2a30
  classDef lab fill:#d6eedf,stroke:#2f7d57,color:#1f2a30
  class a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13 artifact
  class e1,e2,e3,e4,e5,e7,e9,e11,e12 tfx
  class e6,e8,e10 lab
  style a10 stroke-width:3px
```

## Schema iterations

| Iteration | Schema | Environment | Anomalies | What was flagged |
|---|---|---|---|---|
| Iteration 1: inferred schema | v1 inferred (artifact 3) | none | 2 | Month: Unexpected string values, Revenue: Column dropped |
| Iteration 2: curated schema | v2 curated (artifact 7) | SERVING | 2 | PageValues: High approximate Jensen-Shannon divergence between current and previous, ProductRelated_Duration: High approximate Jensen-Shannon divergence between current and previous |

## Schema v1 to v2 change log

| Feature | Change | Before | After | Reason |
|---|---|---|---|---|
| BounceRates | bounds | none | [0, 1] | A rate is a share of page views, so it has to sit in [0, 1]. |
| ExitRates | bounds | none | [0, 1] | A rate is a share of page views, so it has to sit in [0, 1]. |
| SpecialDay | bounds | none | [0, 1] | UCI defines SpecialDay as closeness to a special day, scaled from 0 to 1. |
| Administrative_Duration | bounds | none | [0, inf] | Time on a page type cannot be negative. No upper bound: long sessions are rare but real. |
| Informational_Duration | bounds | none | [0, inf] | Time on a page type cannot be negative. No upper bound: long sessions are rare but real. |
| ProductRelated_Duration | bounds | none | [0, inf] | Time on a page type cannot be negative. No upper bound: long sessions are rare but real. |
| PageValues | bounds | none | [0, inf] | Page value is an average of past transaction values, so it cannot be negative. |
| Administrative | bounds | none | [0, inf] | Page counts cannot be negative. |
| Informational | bounds | none | [0, inf] | Page counts cannot be negative. |
| ProductRelated | bounds | none | [0, inf] | Page counts cannot be negative. |
| Weekend | bounds | none | [0, 1] | Weekend is a 0/1 flag after prepare_data.py. |
| Revenue | bounds | none | [0, 1] | Revenue is a 0/1 label after prepare_data.py. |
| Month | domain | 7 values | 12 values | Months are a closed set. The inferred schema only knew the months in the training batch, so later months looked like bad data. Added: Jan, Apr, Oct, Nov, Dec. |
| VisitorType | domain | 3 values | 3 values | Pinned to the three values UCI documents, so a new value is still flagged. Added: none. |
| Revenue | environment | required everywhere | not in SERVING | Serving data never has the label. TRAINING and SERVING environments were declared and the label excluded from SERVING, so its absence is not an anomaly there. |
| VisitorType | drift check | none | L-infinity <= 0.1 | A shift in the visitor mix changes who the model is scoring. |
| PageValues | drift check | none | JS divergence <= 0.1 | Engagement signal for a purchase; a shifted distribution means a different kind of session. |
| ProductRelated_Duration | drift check | none | JS divergence <= 0.1 | Engagement signal for a purchase; a shifted distribution means a different kind of session. |
| Month | drift check (left out) | none | none | Batches are cut by month, so Month always shifts completely between batches. A drift check on it would fire on every batch and carry no information. |
| OperatingSystems | left as inferred | none | none | Opaque ID codes. A new code in a later month is not an error by itself. |
| Browser | left as inferred | none | none | Opaque ID codes. A new code in a later month is not an error by itself. |
| Region | left as inferred | none | none | Opaque ID codes. A new code in a later month is not an error by itself. |
| TrafficType | left as inferred | none | none | Opaque ID codes. A new code in a later month is not an error by itself. |

## Drift measured in iteration 2 (new batch vs training batch)

| Feature | Measure | Value | Threshold | Flagged |
|---|---|---|---|---|
| PageValues | JENSEN_SHANNON_DIVERGENCE | 0.121 | 0.100 | yes |
| ProductRelated_Duration | JENSEN_SHANNON_DIVERGENCE | 0.267 | 0.100 | yes |
| VisitorType | L_INFTY | 0.062 | 0.100 | no |

## ExampleValidator on the training splits against schema v2

| Split | Anomalies | Features |
|---|---|---|
| train | 0 | none |
| eval | 0 | none |

## Model metrics by slice

| Slice | Examples | AUC | Accuracy | Precision | Recall |
|---|---|---|---|---|---|
| Overall | 2,288 | 0.963 | 0.929 | 0.703 | 0.646 |
| VisitorType = New_Visitor | 241 | 0.975 | 0.950 | 0.855 | 0.967 |
| VisitorType = Returning_Visitor | 2,047 | 0.957 | 0.926 | 0.641 | 0.548 |
| Weekend = 0 | 1,781 | 0.964 | 0.931 | 0.672 | 0.643 |
| Weekend = 1 | 507 | 0.959 | 0.919 | 0.785 | 0.654 |

## Questions answered from the metadata store

**Which dataset did the model train on?**

Examples artifact 1 (/work/pipeline/CsvExampleGen/examples/1), produced by execution 1 reading /lab/data/train.

**Which schema did it train on?**

Schema artifact 7 (curated v2), derived from inferred schema 3 by SchemaCuration execution 8.

**What were the hyperparameters?**

custom_config = {"batch_size": 64, "categorical_features": ["Month", "VisitorType"], "dropout": 0.2, "epochs": 10, "hidden_units": [32, 16], "label": "Revenue", "learning_rate": 0.001, "log_features": ["Administrative", "Informational", "ProductRelated", "Administrative_Duration", "Informational_Duration", "ProductRelated_Duration", "PageValues"], "seed": 42, "unit_features": ["BounceRates", "ExitRates", "SpecialDay", "Weekend"]}; train_args = {
  "num_steps": 800
}; eval_args = {
  "num_steps": 30
}.

**Which pipeline run created the model?**

Contexts of the Trainer execution: pipeline 'shoppers_mlmd_lab'; SchemaIteration 'iteration-2'; run 'shoppers_mlmd_lab.2026-12-04T00:31:02.384118'; component_run 'shoppers_mlmd_lab.2026-12-04T00:31:02.384118.Trainer'.

**Which training run led to this model?**

Trainer execution 11, completed 2026-12-04 00:31:28 UTC.

**Which version of TensorFlow created this model?**

TensorFlow 2.15.1 (custom property on the model artifact), TFX 1.15.0.

**When was the failed model pushed?**

Not applicable: this pipeline has no Pusher. The model's last downstream step is Evaluator execution 12.

## Store inventory

| Kind | Type | Count |
|---|---|---|
| artifact | ExampleAnomalies | 1 |
| artifact | ExampleStatistics | 2 |
| artifact | Examples | 2 |
| artifact | Model | 1 |
| artifact | ModelBlessing | 1 |
| artifact | ModelEvaluation | 1 |
| artifact | ModelRun | 1 |
| artifact | Schema | 2 |
| artifact | ServingAnomalies | 2 |
| execution | CsvExampleGen | 2 |
| execution | Evaluator | 1 |
| execution | ExampleValidator | 1 |
| execution | ImportSchemaGen | 1 |
| execution | SchemaCuration | 1 |
| execution | SchemaGen | 1 |
| execution | ServingValidation | 2 |
| execution | StatisticsGen | 2 |
| execution | Trainer | 1 |

## Versions

| Package | Version |
|---|---|
| tfx | 1.15.0 |
| tensorflow | 2.15.1 |
| tensorflow-data-validation | 1.15.1 |
| tensorflow-model-analysis | 0.46.0 |
| ml-metadata | 1.15.0 |
| tensorflow-metadata | 1.15.0 |
