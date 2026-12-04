"""Environment check: versions, plus the specific APIs this lab relies on.
Run inside the container: python check_env.py"""
from importlib.metadata import version

PACKAGES = ["tfx", "tensorflow", "tensorflow-data-validation", "tensorflow-model-analysis",
            "ml-metadata", "tensorflow-metadata", "tensorflow-transform", "tfx-bsl", "apache-beam"]
for pkg in PACKAGES:
    try:
        print(f"{pkg:28s} {version(pkg)}")
    except Exception as exc:
        print(f"{pkg:28s} MISSING ({exc})")

checks = {}


def check(name, fn):
    try:
        checks[name] = bool(fn())
    except Exception as exc:
        checks[name] = f"error: {exc!r}"


import ml_metadata as mlmd
import tensorflow as tf
from ml_metadata.proto import metadata_store_pb2 as pb
from tensorflow_metadata.proto.v0 import anomalies_pb2, schema_pb2
from tfx import v1 as tfx

check("keras is 2.x (not Keras 3)", lambda: version("keras").startswith("2."))
check("mlmd.ListOptions", lambda: hasattr(mlmd, "ListOptions"))
check("InteractiveContext import", lambda: __import__(
    "tfx.orchestration.experimental.interactive.interactive_context", fromlist=["x"]).InteractiveContext)
check("ImportSchemaGen", lambda: tfx.components.ImportSchemaGen)
check("sqlite_metadata_connection_config", lambda: tfx.orchestration.metadata.sqlite_metadata_connection_config)
check("tfx.proto.SplitConfig.Split", lambda: tfx.proto.SplitConfig.Split)
check("Jensen-Shannon drift comparator", lambda: "jensen_shannon_divergence"
      in schema_pb2.FeatureComparator.DESCRIPTOR.fields_by_name)
check("Anomalies.drift_skew_info", lambda: "drift_skew_info" in anomalies_pb2.Anomalies.DESCRIPTOR.fields_by_name)
check("schema_utils (tensorflow_transform)", lambda: __import__(
    "tensorflow_transform.tf_metadata.schema_utils", fromlist=["x"]))
check("tfxio.TensorFlowDatasetOptions", lambda: __import__(
    "tfx_bsl.public.tfxio", fromlist=["x"]).TensorFlowDatasetOptions)


def _filter_query():
    cfg = pb.ConnectionConfig()
    cfg.fake_database.SetInParent()
    store = mlmd.MetadataStore(cfg)
    t = pb.ArtifactType(name="T")
    tid = store.put_artifact_type(t)
    store.put_artifacts([pb.Artifact(type_id=tid, uri="/x")])
    return len(store.get_artifacts(list_options=mlmd.ListOptions(filter_query='type = "T"'))) == 1


check("MLMD filter_query on SQLite", _filter_query)

print()
for name, ok in checks.items():
    print(f"{'OK  ' if ok is True else 'FAIL'} {name}{'' if ok is True else f'  ({ok})'}")
print("\nall checks passed" if all(v is True for v in checks.values()) else "\nsome checks failed")
