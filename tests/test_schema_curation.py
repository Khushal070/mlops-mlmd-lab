"""Curation on a small schema shaped like SchemaGen's output (global string domains)."""
from tensorflow_metadata.proto.v0 import schema_pb2

from src import config
from src import schema_curation as sc


def _inferred_schema():
    s = schema_pb2.Schema()
    types = {**{c: schema_pb2.INT for c in config.INT_COLUMNS},
             **{c: schema_pb2.FLOAT for c in config.FLOAT_COLUMNS},
             **{c: schema_pb2.BYTES for c in config.STRING_COLUMNS}}
    for name in config.ALL_COLUMNS:
        f = s.feature.add()
        f.name = name
        f.type = types[name]
        if name in config.STRING_COLUMNS:
            f.domain = name
    month = s.string_domain.add()
    month.name = "Month"
    month.value.extend(["Feb", "Mar", "May", "Jun", "Jul", "Aug", "Sep"])
    visitor = s.string_domain.add()
    visitor.name = "VisitorType"
    visitor.value.extend(["New_Visitor", "Returning_Visitor"])
    return s


def test_curate_does_not_touch_v1():
    v1 = _inferred_schema()
    before = v1.SerializeToString()
    sc.curate(v1, config)
    assert v1.SerializeToString() == before


def test_bounds_follow_feature_type():
    v2, _ = sc.curate(_inferred_schema(), config)
    rate = sc.get_feature(v2, "BounceRates")
    assert rate.WhichOneof("domain_info") == "float_domain"
    assert (rate.float_domain.min, rate.float_domain.max) == (0.0, 1.0)
    count = sc.get_feature(v2, "ProductRelated")
    assert count.WhichOneof("domain_info") == "int_domain"
    assert count.int_domain.min == 0 and not count.int_domain.HasField("max")
    assert sc.describe_domain(v2, "PageValues") == "[0, inf]"
    assert sc.describe_domain(v2, "Region") == "none"


def test_month_and_visitor_domains():
    v2, log = sc.curate(_inferred_schema(), config)
    assert sc.string_values(v2, "Month")[:7] == ["Feb", "Mar", "May", "Jun", "Jul", "Aug", "Sep"]
    assert sorted(sc.string_values(v2, "Month")) == sorted(config.ALL_MONTHS)
    assert sorted(sc.string_values(v2, "VisitorType")) == sorted(config.VISITOR_TYPES)
    month_entry = next(c for c in log if c["feature"] == "Month" and c["change"] == "domain")
    assert (month_entry["before"], month_entry["after"]) == ("7 values", "12 values")
    assert "Oct" in month_entry["reason"]


def test_environments_and_label():
    v2, _ = sc.curate(_inferred_schema(), config)
    assert list(v2.default_environment) == ["TRAINING", "SERVING"]
    assert list(sc.get_feature(v2, config.LABEL).not_in_environment) == ["SERVING"]
    v3, _ = sc.curate(v2, config)  # curating twice must not duplicate anything
    assert list(v3.default_environment) == ["TRAINING", "SERVING"]
    assert list(sc.get_feature(v3, config.LABEL).not_in_environment) == ["SERVING"]
    assert sc.string_values(v3, "Month") == sc.string_values(v2, "Month")


def test_drift_comparators():
    v2, log = sc.curate(_inferred_schema(), config)
    assert sc.get_feature(v2, "VisitorType").drift_comparator.infinity_norm.threshold == 0.10
    if sc.supports_jsd():
        assert sc.get_feature(v2, "PageValues").drift_comparator.jensen_shannon_divergence.threshold == 0.10
    assert not sc.get_feature(v2, "Month").HasField("drift_comparator")
    assert all(set(c) == {"feature", "change", "before", "after", "reason"} for c in log)
