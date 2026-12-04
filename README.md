# Iterative Schema Curation and Lineage with TFX and ML Metadata

![ci](https://github.com/Khushal070/mlops-mlmd-lab/actions/workflows/ci.yml/badge.svg?branch=main&event=push)

Author: Khushal Trivedi ([@Khushal070](https://github.com/Khushal070)).

This repo validates a new batch of e-commerce sessions against two versions of a TFX schema, trains and evaluates a model on the curated one, and reads the whole run back out of ML Metadata. It answers lineage questions from the store and renders a lineage dashboard from it.

It is based on the course lab [`Labs/MLMD_Labs/Lab2`](https://github.com/raminmohammadi/MLOps/tree/main/Labs/MLMD_Labs/Lab2) (`C2_W3_Lab_2_IterativeSchema.ipynb`). That notebook curates one feature of the Census Income schema, imports it, runs ExampleValidator, and traces the anomalies artifact one step back to its inputs.

## What changed vs the course lab

| | Course lab | This repo |
|---|---|---|
| Dataset | Census Income (Adult); the data file is not in the lab folder | UCI Online Shoppers Purchasing Intention, 12,330 sessions, downloaded by `prepare_data.py`. Split by month: Feb-Sep is the training batch, Oct-Dec (label removed) is a new batch standing in for serving data |
| Model | None | TFX Trainer with a Keras classifier whose input layer is built from the curated schema (dtypes from feature types, one-hot vocabularies from string domains), plus a TFX Evaluator with metrics sliced by VisitorType and Weekend |
| Dashboard | `context.show()` widgets in the notebook | Lineage dashboard generated from the metadata store (`reports/lineage_dashboard.html`), a Markdown report GitHub renders (`reports/LINEAGE_REPORT.md`), and a results block in this README with the full lineage graph as Mermaid |
| Schema curation | One edit: `age` in [17, 90] | Iteration 2 makes every edit with a logged reason: bounds on rates, durations, counts and page value, a full 12-month domain, pinned visitor types, TRAINING/SERVING environments, drift comparators, and notes on what was left alone and why |
| Iterations | One curated schema | Two: the new batch against the inferred schema, then against the curated schema. Both are tagged in MLMD with a custom `SchemaIteration` context |
| Schema environments | Declared but never exercised, since there is no serving data | The new batch has no label and is validated with `environment="SERVING"`, so the label exclusion is tested |
| Drift | Not covered | The new batch is compared with the training batch (L-infinity for VisitorType, Jensen-Shannon for PageValues and ProductRelated_Duration) |
| MLMD writes | None; TFX writes everything | Raw API, following the MLMD README's example flow: custom `ServingAnomalies` artifact type, `ServingValidation` and `SchemaCuration` execution types, events with roles, contexts, attributions and associations |
| Curated schema lineage | `ImportSchemaGen` has no inputs, so the store cannot tell which schema the curated one came from | A `SchemaCuration` execution links inferred schema to curated schema and stores the change log |
| MLMD reads | One hop from anomalies to inputs | Full upstream lineage of the model, downstream lineage of the training examples, declarative `filter_query` queries by property and by context, and the MLMD README's lineage questions answered for the trained model |
| Environment | Coursera image | Dockerfile, TFX stack pinned to TFX's compatibility table for 1.15.0, `requirements-lock.txt`, `check_env.py`. The finished metadata store is committed as `reports/metadata.sqlite` |
| Testing | None | Unit tests on an in-memory MLMD store and on the curation logic, run in GitHub Actions, plus a CI check that the committed notebook executed with no errors |

### Fixes to the course notebook

- The schema was read through the private `schema_gen.outputs['schema']._artifacts[0]`. This repo uses the public `Channel.get()`.
- `!mkdir -p` only works in a Unix shell. This repo uses `Path.mkdir`.
- `get_artifacts_by_type('ExampleAnomalies')[0]` and `get_events_by_artifact_ids(...)[0]` depend on the order the store returns rows. This repo picks the latest artifact by id and finds the producer from the event type.
- Re-running the environments cell appended `TRAINING` and `SERVING` again. The curation here checks before adding, and a unit test runs it twice.
- The metadata store location was implicit. It is set explicitly (`metadata.sqlite` under the pipeline root), and a copy of the finished store is committed in `reports/`.

## Pipeline

```
data/train (Feb-Sep)    -> CsvExampleGen -> StatisticsGen -> SchemaGen -> schema v1 (inferred)
data/new_batch (Oct-Dec) -> CsvExampleGen -> StatisticsGen (split "serving")

iteration 1: new-batch stats vs schema v1                -> ServingValidation -> ServingAnomalies
curation:    schema v1 -> SchemaCuration -> schema.pbtxt -> ImportSchemaGen -> schema v2 (curated)
             training stats vs schema v2                 -> ExampleValidator
iteration 2: new-batch stats vs schema v2, SERVING env,
             drift vs training stats                     -> ServingValidation -> ServingAnomalies
model:       training examples + schema v2 -> Trainer -> Model -> Evaluator (sliced)
report:      metadata.sqlite -> lineage queries -> summary.json -> dashboard, report, README block
             (copy of the store: reports/metadata.sqlite)
```

`ServingValidation` and `SchemaCuration` are recorded with the raw MLMD API because TFX has no component for them: `ExampleValidator` takes no environment argument, and `ImportSchemaGen` records no input.

## Results

<!-- RESULTS:START -->
_Generated by the last notebook cell from the metadata store of the committed run._

### Lineage of the run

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

Blue: artifacts. Brown: TFX component runs. Green: executions this lab records with the raw MLMD API. Thick outline: the trained model.

### Schema iterations on the new batch (Oct-Dec)

| Iteration | Schema | Environment | Anomalies | What was flagged |
|---|---|---|---|---|
| Iteration 1: inferred schema | v1 inferred (artifact 3) | none | 2 | Month: Unexpected string values, Revenue: Column dropped |
| Iteration 2: curated schema | v2 curated (artifact 7) | SERVING | 2 | PageValues: High approximate Jensen-Shannon divergence between current and previous, ProductRelated_Duration: High approximate Jensen-Shannon divergence between current and previous |

Schema edits in iteration 2: 17. The full log with reasons is in [reports/LINEAGE_REPORT.md](reports/LINEAGE_REPORT.md).

### Model, evaluated on the held-out Feb-Sep split

| Slice | Examples | AUC | Accuracy | Precision | Recall |
|---|---|---|---|---|---|
| Overall | 2,288 | 0.963 | 0.929 | 0.703 | 0.646 |
| VisitorType = New_Visitor | 241 | 0.975 | 0.950 | 0.855 | 0.967 |
| VisitorType = Returning_Visitor | 2,047 | 0.957 | 0.926 | 0.641 | 0.548 |
| Weekend = 0 | 1,781 | 0.964 | 0.931 | 0.672 | 0.643 |
| Weekend = 1 | 507 | 0.959 | 0.919 | 0.785 | 0.654 |

Lineage check passed: the Trainer read schema artifact 7 (the curated schema is 7), and the model's upstream graph reaches the inferred schema 3 through the SchemaCuration execution.
<!-- RESULTS:END -->

## Discussion

**Iteration 1 raised two false alarms.** Validated against the schema TFX inferred from Feb-Sep, the Oct-Dec batch fails on `Month` (Oct, Nov and Dec are not in the domain, and they make up the entire batch) and on `Revenue` (the column is missing). Neither is a data problem. The inferred schema can only describe the batch it was built from, so it treats new months as invalid and expects a label that serving data never has. A team acting on this report would chase errors that do not exist.

**Iteration 2 left only real changes.** The full month domain and the SERVING environment remove both false alarms. What remains is drift: `ProductRelated_Duration` (Jensen-Shannon divergence about 0.27) and `PageValues` (about 0.12) are above the 0.1 threshold, while `VisitorType` (L-infinity about 0.06) is not. The labels kept for the report agree that Oct-Dec is different: 20.7% of those sessions end in a purchase, against 11.6% in Feb-Sep, and November alone is 2,998 of the 5,274 sessions. These two anomalies stay flagged. Raising the thresholds until they passed would make the report quiet and wrong.

**What the curation did not touch.** `Month` has no drift check, because batches are cut by month and it would fire on every batch. The four ID columns keep no bounds, because a new browser or traffic-source code is not an error by itself. Every edit and non-edit has its reason in the change log, which is also stored with the `SchemaCuration` execution in MLMD.

**The model is strong on the period it knows, and that is all it shows.** On the held-out Feb-Sep split, AUC is about 0.96, with precision about 0.70 and recall about 0.65 at the default 0.5 threshold. The slices matter more than the total: recall is about 0.97 for new visitors but about 0.55 for returning visitors, who are 2,047 of the 2,288 eval sessions. So the model misses close to half the purchases in the group it sees most. TFMA reports no slice for the `Other` visitor type. Oct-Dec is not evaluated, because the new batch has no labels by design. Given the drift on the two engagement features and the shift in purchase rate, the Feb-Sep numbers should not be assumed to hold there.

**Lineage.** The Trainer read the curated schema (artifact 7), and walking upstream from the model reaches the inferred schema (artifact 3) through the `SchemaCuration` execution. Without that execution the chain stops at `ImportSchemaGen`, which records no inputs. One MLMD detail matters for anyone annotating TFX artifacts: a custom property written on the model artifact before the Evaluator ran does not survive it, most likely because TFX writes its own copy of input artifacts back to the store when it registers an execution. The notebook therefore annotates the model after the last TFX component.

## Dashboard

`reports/lineage_dashboard.html` is generated from the metadata store by the last notebook cell (download it and open it in a browser; GitHub shows HTML as source). Screenshots from the committed run:

![Lineage graph of the run](docs/dashboard_lineage.png)

![The new batch validated against both schemas](docs/dashboard_iterations.png)

![Schema change log, part 1](docs/dashboard_changes_1.png)

![Schema change log, part 2](docs/dashboard_changes_2.png)

![Drift in the new batch and model metrics by slice](docs/dashboard_drift_model.png)

![Lineage questions answered from the store, and the data batches](docs/dashboard_questions.png)

## How to run

Requires Docker Desktop. TFX and ml-metadata do not publish Windows wheels, and TFX 1.15 needs Python 3.9-3.10, so everything runs in the image. Commands are PowerShell; the repo folder is mounted at `/lab`.

```powershell
docker build -t mlmd-lab .
docker run --rm -v "${PWD}:/lab" mlmd-lab python check_env.py
docker run --rm -v "${PWD}:/lab" mlmd-lab pytest -q
docker run --rm -v "${PWD}:/lab" mlmd-lab jupyter nbconvert --to notebook --execute --inplace mlmd_iterative_schema_shoppers.ipynb --ExecutePreprocessor.timeout=3600
```

To work in Jupyter instead: `docker run --rm -p 127.0.0.1:8888:8888 -v "${PWD}:/lab" mlmd-lab`, then open http://localhost:8888.

The notebook downloads the data on first run, starts from an empty pipeline root (`FRESH_RUN = True`), runs every component, and writes `reports/` and the results block above. Inside the container the pipeline root is `/work/pipeline`, not the mounted repo folder, because SQLite locking is unreliable on a Windows folder mounted into Docker; the last cell copies the store to `reports/metadata.sqlite`.

## Repo layout

```
mlmd_iterative_schema_shoppers.ipynb   the lab, committed with outputs
prepare_data.py                        download, clean, split by month
check_env.py                           versions + the APIs the lab depends on
src/config.py                          paths, feature groups, curation and trainer settings
src/schema_curation.py                 iteration-2 schema edits with reasons (Schema proto only)
src/mlmd_lineage.py                    raw-API recording, lineage walks, filter queries, Mermaid
src/tfx_io.py                          reads TFX outputs, records serving validation
src/report.py                          summary.json -> dashboard HTML, Markdown report, README block
trainer/shoppers_trainer.py            TFX Trainer module (Keras, inputs built from the schema)
tests/                                 unit tests run in CI
reports/                               dashboard, report, summary and metadata store of the committed run
docs/                                  dashboard screenshots
```

## Notes and limitations

- The split is by month, so the new batch contains months the training batch never had. That is deliberate: it is what makes the inferred schema too narrow, and it is a realistic reason to curate.
- The model exists to show schema-driven training and model lineage. It is evaluated on the held-out part of Feb-Sep. It is not tuned, and it does not use the four ID columns (OperatingSystems, Browser, Region, TrafficType), which are codes, not quantities.
- Drift thresholds (0.1) are starting values; the report shows the measured values so the thresholds can be judged against them.
- Runs are seeded, but TensorFlow on CPU is not bit-exact across machines, so expect small differences in metrics.
