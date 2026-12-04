"""Readers for TFX artifact files, and the serving-validation step.

Used by the notebook only. TFDV and TFMA are imported inside the functions that need them.
"""
from pathlib import Path
from typing import Dict, List, Optional

from google.protobuf import text_format
from ml_metadata.proto import metadata_store_pb2 as pb
from tensorflow_metadata.proto.v0 import anomalies_pb2, statistics_pb2

from src import mlmd_lineage as ml


def _split_dir(artifact, split: str) -> Path:
    path = Path(artifact.uri) / f"Split-{split}"
    if not path.is_dir():
        found = sorted(p.name for p in Path(artifact.uri).iterdir())
        raise FileNotFoundError(f"{path} not found; artifact folder has {found}")
    return path


def split_stats(stats_artifact, split: str) -> statistics_pb2.DatasetFeatureStatisticsList:
    """StatisticsGen output for one split. TFX 1.x writes FeatureStats.pb; older versions
    wrote a stats_tfrecord file, which TFDV can still load."""
    folder = _split_dir(stats_artifact, split)
    binary = folder / "FeatureStats.pb"
    if binary.exists():
        stats = statistics_pb2.DatasetFeatureStatisticsList()
        stats.ParseFromString(binary.read_bytes())
        return stats
    import tensorflow_data_validation as tfdv
    return tfdv.load_statistics(str(next(folder.iterdir())))


def split_anomalies(anomalies_artifact, split: str) -> anomalies_pb2.Anomalies:
    """ExampleValidator output for one split (SchemaDiff.pb in TFX 1.x)."""
    folder = _split_dir(anomalies_artifact, split)
    files = sorted(folder.glob("*.pb")) or sorted(folder.iterdir())
    anomalies = anomalies_pb2.Anomalies()
    anomalies.ParseFromString(files[0].read_bytes())
    return anomalies


def anomaly_rows(anomalies: anomalies_pb2.Anomalies) -> List[Dict[str, str]]:
    rows = []
    for name, info in sorted(anomalies.anomaly_info.items()):
        rows.append({
            "feature": name,
            "severity": anomalies_pb2.AnomalyInfo.Severity.Name(info.severity),
            "short": info.short_description,
            "description": info.description,
        })
    if anomalies.HasField("dataset_anomaly_info"):
        info = anomalies.dataset_anomaly_info
        rows.append({"feature": "(dataset)",
                     "severity": anomalies_pb2.AnomalyInfo.Severity.Name(info.severity),
                     "short": info.short_description, "description": info.description})
    return rows


def drift_rows(anomalies: anomalies_pb2.Anomalies) -> List[Dict[str, object]]:
    """Measured drift values for every feature with a comparator, flagged or not.
    Empty if this TFDV version does not fill drift_skew_info."""
    if "drift_skew_info" not in anomalies_pb2.Anomalies.DESCRIPTOR.fields_by_name:
        return []
    rows = []
    for info in anomalies.drift_skew_info:
        feature = ".".join(info.path.step)
        for m in info.drift_measurements:
            rows.append({"feature": feature, "measure": type(m).Type.Name(m.type),
                         "value": round(float(m.value), 4), "threshold": float(m.threshold),
                         "flagged": bool(m.value > m.threshold)})
    return rows


def record_serving_validation(store, *, anomalies: anomalies_pb2.Anomalies, iteration: int,
                              schema_version: str, environment: str, statistics_id: int,
                              schema_id: int, context_id: int, out_dir: Path,
                              previous_statistics_id: Optional[int] = None) -> Dict[str, int]:
    """TFX's ExampleValidator has no environment argument, so the new batch is validated
    with TFDV directly. This writes the result to disk and records the step in ML Metadata
    with the raw API: a ServingValidation execution that reads the statistics and schema
    and produces a ServingAnomalies artifact, all attached to the iteration's context."""
    folder = Path(out_dir) / f"iteration-{iteration}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "anomalies.pbtxt").write_text(text_format.MessageToString(anomalies))

    artifact = pb.Artifact()
    artifact.type_id = store.get_artifact_type("ServingAnomalies").id
    artifact.uri = str(folder)
    for key, v in {"iteration": iteration, "environment": environment,
                   "schema_version": schema_version,
                   "num_anomalies": len(anomalies.anomaly_info)}.items():
        ml.set_value(artifact.properties[key], v)

    inputs = {"statistics": statistics_id, "schema": schema_id}
    if previous_statistics_id is not None:
        inputs["previous_statistics"] = previous_statistics_id
    execution_id, outputs = ml.record_execution(
        store, "ServingValidation", inputs=inputs, outputs={"anomalies": artifact},
        properties={"iteration": iteration, "environment": environment,
                    "schema_version": schema_version},
        context_ids=[context_id])
    return {"execution_id": execution_id, "anomalies_id": outputs["anomalies"]}


def _slice_name(slice_key) -> str:
    if not slice_key:
        return "Overall"
    parts = []
    for col, val in slice_key:
        if isinstance(val, bytes):
            val = val.decode()
        parts.append(f"{col} = {val}")
    return ", ".join(parts)


def _flatten_metrics(node) -> Dict[str, float]:
    out: Dict[str, float] = {}

    def walk(d):
        for key, v in d.items():
            if not isinstance(v, dict):
                continue
            if "doubleValue" in v:
                out[key] = float(v["doubleValue"])
            elif "boundedValue" in v and "value" in v["boundedValue"]:
                out[key] = float(v["boundedValue"]["value"])
            else:
                walk(v)
    walk(node)
    return out


def tfma_slice_rows(evaluation_uri: str) -> List[Dict[str, object]]:
    import tensorflow_model_analysis as tfma
    result = tfma.load_eval_result(evaluation_uri)
    rows = [{"slice": _slice_name(key), "metrics": _flatten_metrics(metrics)}
            for key, metrics in result.slicing_metrics]
    rows.sort(key=lambda r: (r["slice"] != "Overall", r["slice"]))
    return rows
