"""Lineage helpers on an in-memory MLMD store, built with the raw API the way the course
README's example flow does (types, executions, events, contexts)."""
import ml_metadata as mlmd
import pytest
from ml_metadata.proto import metadata_store_pb2 as pb

from src import mlmd_lineage as ml


@pytest.fixture
def store():
    cfg = pb.ConnectionConfig()
    cfg.fake_database.SetInParent()
    return mlmd.MetadataStore(cfg)


def _art_type(store, name):
    t = pb.ArtifactType()
    t.name = name
    return store.put_artifact_type(t)


def _exe_type(store, name):
    t = pb.ExecutionType()
    t.name = name
    return store.put_execution_type(t)


def _artifact(store, type_id, uri):
    a = pb.Artifact()
    a.type_id = type_id
    a.uri = uri
    return store.put_artifacts([a])[0]


def _run(store, type_id, inputs, outputs):
    e = pb.Execution()
    e.type_id = type_id
    [eid] = store.put_executions([e])
    events = []
    for role, aid in inputs.items():
        ev = pb.Event(artifact_id=aid, execution_id=eid, type=pb.Event.INPUT)
        ev.path.steps.add().key = role
        events.append(ev)
    for role, aid in outputs.items():
        ev = pb.Event(artifact_id=aid, execution_id=eid, type=pb.Event.OUTPUT)
        ev.path.steps.add().key = role
        events.append(ev)
    store.put_events(events)
    return eid


@pytest.fixture
def pipeline(store):
    """examples -> StatisticsGen -> stats -> SchemaGen -> v1 -> (SchemaCuration) -> v2 ;
    examples + v2 -> Trainer -> model ; ImportSchemaGen also outputs v2."""
    ml.register_lab_types(store)
    t_examples, t_stats = _art_type(store, "Examples"), _art_type(store, "ExampleStatistics")
    t_schema, t_model = _art_type(store, "Schema"), _art_type(store, "Model")
    examples = _artifact(store, t_examples, "/x/examples")
    stats = _artifact(store, t_stats, "/x/stats")
    v1 = _artifact(store, t_schema, "/x/schema_v1")
    v2 = _artifact(store, t_schema, "/x/schema_v2")
    model = _artifact(store, t_model, "/x/model")
    _run(store, _exe_type(store, "tfx.components.StatisticsGen"), {"examples": examples}, {"statistics": stats})
    _run(store, _exe_type(store, "tfx.components.SchemaGen"), {"statistics": stats}, {"schema": v1})
    _run(store, _exe_type(store, "tfx.components.ImportSchemaGen"), {}, {"schema": v2})
    ctx = ml.get_or_create_context(store, "SchemaIteration", "iteration-2",
                                   {"iteration": 2, "schema_version": "v2", "note": "test"})
    curation, _ = ml.record_execution(store, "SchemaCuration", {"inferred_schema": v1},
                                      {"curated_schema": v2},
                                      {"num_changes": 3, "changelog": "[]"}, [ctx])
    trainer = _run(store, _exe_type(store, "tfx.components.Trainer"),
                   {"examples": examples, "schema": v2}, {"model": model})
    return dict(store=store, examples=examples, stats=stats, v1=v1, v2=v2, model=model,
                curation=curation, trainer=trainer, ctx=ctx)


def test_record_execution_follows_readme_flow(pipeline):
    store = pipeline["store"]
    [execution] = store.get_executions_by_id([pipeline["curation"]])
    assert execution.last_known_state == pb.Execution.COMPLETE
    assert ml.props_to_dict(execution)["num_changes"] == 3
    assert ml.execution_inputs(store, pipeline["curation"]) == {"inferred_schema": [pipeline["v1"]]}
    assert pipeline["curation"] in ml.producing_executions(store, pipeline["v2"])


def test_record_execution_creates_new_output_artifacts(store):
    ml.register_lab_types(store)
    t = _art_type(store, "Schema")
    schema = _artifact(store, t, "/s")
    art = pb.Artifact()
    art.type_id = store.get_artifact_type("ServingAnomalies").id
    art.uri = "/a"
    ml.set_value(art.properties["num_anomalies"], 2)
    eid, outs = ml.record_execution(store, "ServingValidation", {"schema": schema},
                                    {"anomalies": art}, {"iteration": 1})
    [stored] = store.get_artifacts_by_id([outs["anomalies"]])
    assert stored.uri == "/a" and ml.props_to_dict(stored)["num_anomalies"] == 2
    assert ml.producing_executions(store, outs["anomalies"]) == [eid]


def test_upstream_reaches_inferred_schema_through_curation(pipeline):
    store = pipeline["store"]
    graph = ml.upstream(store, pipeline["model"])
    assert {pipeline["examples"], pipeline["stats"], pipeline["v1"], pipeline["v2"]} <= graph.artifacts
    assert pipeline["curation"] in graph.executions
    assert ml.artifact_ids_of_type(store, graph, "Schema") == sorted([pipeline["v1"], pipeline["v2"]])
    assert ml.execution_input_ids_of_type(store, pipeline["trainer"], "Schema") == [pipeline["v2"]]


def test_downstream_of_examples_reaches_model(pipeline):
    graph = ml.downstream(pipeline["store"], pipeline["examples"])
    assert {pipeline["stats"], pipeline["v1"], pipeline["v2"], pipeline["model"]} <= graph.artifacts


def test_context_is_reused_and_attributes_artifacts(pipeline):
    store = pipeline["store"]
    again = ml.get_or_create_context(store, "SchemaIteration", "iteration-2", {"iteration": 2})
    assert again == pipeline["ctx"]
    in_ctx = {a.id for a in store.get_artifacts_by_context(pipeline["ctx"])}
    assert in_ctx == {pipeline["v1"], pipeline["v2"]}
    assert [e.id for e in store.get_executions_by_context(pipeline["ctx"])] == [pipeline["curation"]]


def test_filter_queries(pipeline):
    store = pipeline["store"]
    in_ctx = ml.artifacts_in_context(store, "SchemaIteration", "iteration-2")
    assert {a.id for a in in_ctx} == {pipeline["v1"], pipeline["v2"]}
    schemas = ml.query_artifacts(store, 'type = "Schema"')
    assert {a.id for a in schemas} == {pipeline["v1"], pipeline["v2"]}
    exes = ml.query_executions(store, 'contexts_a.name = "iteration-2"')
    assert [e.id for e in exes] == [pipeline["curation"]]


def test_mermaid_graph(pipeline):
    store = pipeline["store"]
    text = ml.graph_to_mermaid(store, ml.full_graph(store), ml.LAB_EXECUTION_TYPES,
                               highlight=[pipeline["model"]])
    assert text.startswith("flowchart LR")
    assert f'a{pipeline["model"]}(["Model {pipeline["model"]}"])' in text
    assert f'e{pipeline["curation"]}["SchemaCuration {pipeline["curation"]}"]' in text
    assert f'a{pipeline["v1"]} -->|inferred_schema| e{pipeline["curation"]}' in text
    assert f"class e{pipeline['curation']} lab" in text
    assert f"style a{pipeline['model']} stroke-width:3px" in text


def test_inventory_and_latest(pipeline):
    store = pipeline["store"]
    inv = ml.inventory(store)
    assert inv["artifacts"]["Schema"] == 2
    assert inv["executions"]["SchemaCuration"] == 1
    assert ml.latest_artifact(store, "Schema").id == pipeline["v2"]
    assert ml.latest_artifact(store, "ServingAnomalies") is None
