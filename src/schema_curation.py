"""Iteration-2 schema curation, written against the Schema proto only (no TFDV import).

Every edit is logged with the reason for it. The log goes into ML Metadata as a property
of the SchemaCuration execution and into the dashboard, so a reader of the metadata store
can see why the curated schema differs from the inferred one.
"""
from typing import Dict, List, Tuple

from tensorflow_metadata.proto.v0 import schema_pb2

TRAINING, SERVING = "TRAINING", "SERVING"


# ---- small readers ---------------------------------------------------------
def get_feature(schema: schema_pb2.Schema, name: str) -> schema_pb2.Feature:
    for feature in schema.feature:
        if feature.name == name:
            return feature
    raise KeyError(f"feature {name!r} is not in the schema")


def _string_domain(schema: schema_pb2.Schema, feature: schema_pb2.Feature, create: bool = False):
    kind = feature.WhichOneof("domain_info")
    if kind == "domain":  # SchemaGen puts string domains at schema level and references them by name
        for dom in schema.string_domain:
            if dom.name == feature.domain:
                return dom
        raise KeyError(f"global domain {feature.domain!r} referenced by {feature.name!r} not found")
    if kind == "string_domain":
        return feature.string_domain
    if create:
        feature.string_domain.name = feature.name
        return feature.string_domain
    return None


def string_values(schema: schema_pb2.Schema, name: str) -> List[str]:
    dom = _string_domain(schema, get_feature(schema, name))
    return list(dom.value) if dom is not None else []


def _fmt(x) -> str:
    return f"{x:g}" if isinstance(x, float) else str(x)


def describe_domain(schema: schema_pb2.Schema, name: str) -> str:
    feature = get_feature(schema, name)
    kind = feature.WhichOneof("domain_info")
    if kind in ("int_domain", "float_domain"):
        dom = getattr(feature, kind)
        lo = _fmt(dom.min) if dom.HasField("min") else "-inf"
        hi = _fmt(dom.max) if dom.HasField("max") else "inf"
        return f"[{lo}, {hi}]"
    if kind in ("domain", "string_domain"):
        return f"{len(string_values(schema, name))} values"
    return "none"


def _type_name(feature: schema_pb2.Feature) -> str:
    return schema_pb2.FeatureType.Name(feature.type)


# ---- edits -----------------------------------------------------------------
def set_bounds(schema: schema_pb2.Schema, name: str, lo=None, hi=None) -> None:
    """Bound a numeric feature, choosing int_domain or float_domain from the feature's type."""
    feature = get_feature(schema, name)
    if feature.type == schema_pb2.INT:
        dom = feature.int_domain
        cast = int
    elif feature.type == schema_pb2.FLOAT:
        dom = feature.float_domain
        cast = float
    else:
        raise TypeError(f"{name} is {_type_name(feature)}, cannot set numeric bounds")
    dom.name = name
    if lo is not None:
        dom.min = cast(lo)
    if hi is not None:
        dom.max = cast(hi)


def ensure_string_values(schema: schema_pb2.Schema, name: str, values: List[str]) -> List[str]:
    """Add any of `values` missing from the feature's string domain; return the ones added."""
    dom = _string_domain(schema, get_feature(schema, name), create=True)
    added = [v for v in values if v not in dom.value]
    dom.value.extend(added)
    return added


def add_serving_environment(schema: schema_pb2.Schema, label: str) -> None:
    for env in (TRAINING, SERVING):
        if env not in schema.default_environment:
            schema.default_environment.append(env)
    label_feature = get_feature(schema, label)
    if SERVING not in label_feature.not_in_environment:
        label_feature.not_in_environment.append(SERVING)


def supports_jsd() -> bool:
    return "jensen_shannon_divergence" in schema_pb2.FeatureComparator.DESCRIPTOR.fields_by_name


# ---- the curation itself ---------------------------------------------------
def curate(schema_v1: schema_pb2.Schema, cfg) -> Tuple[schema_pb2.Schema, List[Dict[str, str]]]:
    """Return (schema_v2, change log). schema_v1 is not modified. `cfg` is src.config."""
    v2 = schema_pb2.Schema()
    v2.CopyFrom(schema_v1)
    log: List[Dict[str, str]] = []

    def record(feature, change, before, after, reason):
        log.append({"feature": feature, "change": change, "before": before,
                    "after": after, "reason": reason})

    def bound(names, lo, hi, reason):
        for name in names:
            before = describe_domain(v2, name)
            set_bounds(v2, name, lo, hi)
            record(name, "bounds", before, describe_domain(v2, name), reason)

    bound(cfg.RATE_FEATURES, 0, 1,
          "A rate is a share of page views, so it has to sit in [0, 1].")
    bound([cfg.SPECIAL_DAY], 0, 1,
          "UCI defines SpecialDay as closeness to a special day, scaled from 0 to 1.")
    bound(cfg.DURATION_FEATURES, 0, None,
          "Time on a page type cannot be negative. No upper bound: long sessions are rare but real.")
    bound(cfg.VALUE_FEATURES, 0, None,
          "Page value is an average of past transaction values, so it cannot be negative.")
    bound(cfg.COUNT_FEATURES, 0, None, "Page counts cannot be negative.")
    bound(cfg.BINARY_FEATURES, 0, 1, "Weekend is a 0/1 flag after prepare_data.py.")
    bound([cfg.LABEL], 0, 1, "Revenue is a 0/1 label after prepare_data.py.")

    before = describe_domain(v2, "Month")
    added = ensure_string_values(v2, "Month", cfg.ALL_MONTHS)
    record("Month", "domain", before, describe_domain(v2, "Month"),
           "Months are a closed set. The inferred schema only knew the months in the training "
           f"batch, so later months looked like bad data. Added: {', '.join(added) or 'none'}.")

    before = describe_domain(v2, "VisitorType")
    added = ensure_string_values(v2, "VisitorType", cfg.VISITOR_TYPES)
    record("VisitorType", "domain", before, describe_domain(v2, "VisitorType"),
           "Pinned to the three values UCI documents, so a new value is still flagged. "
           f"Added: {', '.join(added) or 'none'}.")

    add_serving_environment(v2, cfg.LABEL)
    record(cfg.LABEL, "environment", "required everywhere", "not in SERVING",
           "Serving data never has the label. TRAINING and SERVING environments were declared "
           "and the label excluded from SERVING, so its absence is not an anomaly there.")

    for name, threshold in cfg.DRIFT_L_INFINITY.items():
        get_feature(v2, name).drift_comparator.infinity_norm.threshold = threshold
        record(name, "drift check", "none", f"L-infinity <= {threshold:g}",
               "A shift in the visitor mix changes who the model is scoring.")
    for name, threshold in cfg.DRIFT_JSD.items():
        if supports_jsd():
            get_feature(v2, name).drift_comparator.jensen_shannon_divergence.threshold = threshold
            record(name, "drift check", "none", f"JS divergence <= {threshold:g}",
                   "Engagement signal for a purchase; a shifted distribution means a different "
                   "kind of session.")
        else:
            record(name, "drift check (skipped)", "none", "none",
                   "This tensorflow-metadata version has no Jensen-Shannon comparator.")

    record("Month", "drift check (left out)", "none", "none",
           "Batches are cut by month, so Month always shifts completely between batches. "
           "A drift check on it would fire on every batch and carry no information.")
    for name in cfg.ID_FEATURES:
        record(name, "left as inferred", describe_domain(v2, name), describe_domain(v2, name),
               "Opaque ID codes. A new code in a later month is not an error by itself.")
    return v2, log
