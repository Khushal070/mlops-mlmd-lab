"""ML Metadata helpers: register the lab's own types, record executions with the raw API,
walk lineage in both directions, and draw the store as a Mermaid graph.

Only ml-metadata is imported here, so the unit tests can run it on an in-memory store
without TFX or TensorFlow.
"""
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Set, Tuple, Union

import ml_metadata as mlmd
from ml_metadata.proto import metadata_store_pb2 as pb

INT, DOUBLE, STRING = pb.INT, pb.DOUBLE, pb.STRING

# Event types that mean "this execution read the artifact" / "produced the artifact".
# TFX writes INPUT/OUTPUT; the course README's raw-API example writes DECLARED_*.
INPUT_EVENTS = {pb.Event.INPUT, pb.Event.DECLARED_INPUT}
OUTPUT_EVENTS = {pb.Event.OUTPUT, pb.Event.DECLARED_OUTPUT}
for _name in ("INTERNAL_INPUT",):
    if hasattr(pb.Event, _name):
        INPUT_EVENTS.add(getattr(pb.Event, _name))
for _name in ("INTERNAL_OUTPUT", "PENDING_OUTPUT"):
    if hasattr(pb.Event, _name):
        OUTPUT_EVENTS.add(getattr(pb.Event, _name))

# Types this lab adds next to the ones TFX registers.
LAB_ARTIFACT_TYPES = {
    "ServingAnomalies": {"iteration": INT, "environment": STRING,
                         "schema_version": STRING, "num_anomalies": INT},
}
LAB_EXECUTION_TYPES = {
    "ServingValidation": {"iteration": INT, "environment": STRING, "schema_version": STRING},
    "SchemaCuration": {"num_changes": INT, "changelog": STRING},
}
LAB_CONTEXT_TYPES = {
    "SchemaIteration": {"iteration": INT, "schema_version": STRING, "note": STRING},
}


# ---- values ------------------------------------------------------------------
def set_value(value: pb.Value, v) -> None:
    if isinstance(v, bool):
        value.int_value = int(v)
    elif isinstance(v, int):
        value.int_value = v
    elif isinstance(v, float):
        value.double_value = v
    else:
        value.string_value = str(v)


def value_to_py(value: pb.Value):
    kind = value.WhichOneof("value")
    return getattr(value, kind) if kind else None


def props_to_dict(node) -> Dict[str, object]:
    out = {k: value_to_py(v) for k, v in node.properties.items()}
    out.update({k: value_to_py(v) for k, v in node.custom_properties.items()})
    return out


def ms_to_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def short_name(type_name: str) -> str:
    """TFX execution types are dotted paths; keep the last part."""
    return type_name.rsplit(".", 1)[-1]


# ---- types and contexts --------------------------------------------------------
def _put_type(store, kind: str, name: str, properties: Dict[str, int]) -> int:
    proto = {"artifact": pb.ArtifactType, "execution": pb.ExecutionType,
             "context": pb.ContextType}[kind]()
    proto.name = name
    for key, ptype in properties.items():
        proto.properties[key] = ptype
    put = getattr(store, f"put_{kind}_type")
    return put(proto, can_add_fields=True)


def register_lab_types(store) -> Dict[str, int]:
    ids = {}
    for name, props in LAB_ARTIFACT_TYPES.items():
        ids[name] = _put_type(store, "artifact", name, props)
    for name, props in LAB_EXECUTION_TYPES.items():
        ids[name] = _put_type(store, "execution", name, props)
    for name, props in LAB_CONTEXT_TYPES.items():
        ids[name] = _put_type(store, "context", name, props)
    return ids


def get_or_create_context(store, type_name: str, name: str, properties: Dict[str, object]) -> int:
    existing = store.get_context_by_type_and_name(type_name, name)
    if existing is not None:
        return existing.id
    ctx = pb.Context()
    ctx.type_id = store.get_context_type(type_name).id
    ctx.name = name
    for key, v in properties.items():
        set_value(ctx.properties[key], v)
    [ctx_id] = store.put_contexts([ctx])
    return ctx_id


def attribute(store, context_id: int, artifact_ids: Iterable[int] = (),
              execution_ids: Iterable[int] = ()) -> None:
    attributions = [pb.Attribution(artifact_id=a, context_id=context_id) for a in artifact_ids]
    associations = [pb.Association(execution_id=e, context_id=context_id) for e in execution_ids]
    if attributions or associations:
        store.put_attributions_and_associations(attributions, associations)


# ---- recording an execution with the raw API -------------------------------------
def _event(artifact_id: int, execution_id: int, event_type, role: str) -> pb.Event:
    ev = pb.Event(artifact_id=artifact_id, execution_id=execution_id, type=event_type)
    ev.path.steps.add().key = role
    return ev


def record_execution(store, type_name: str, inputs: Dict[str, int],
                     outputs: Dict[str, Union[int, pb.Artifact]],
                     properties: Optional[Dict[str, object]] = None,
                     context_ids: Iterable[int] = ()) -> Tuple[int, Dict[str, int]]:
    """Follow the course README's flow: create the execution as RUNNING, record input
    events, write output artifacts and output events, mark it COMPLETE, then attach it
    and its artifacts to contexts. `outputs` values are new Artifact protos or ids of
    artifacts that already exist. Returns (execution_id, {role: artifact_id})."""
    execution = pb.Execution()
    execution.type_id = store.get_execution_type(type_name).id
    execution.last_known_state = pb.Execution.RUNNING
    for key, v in (properties or {}).items():
        set_value(execution.properties[key], v)
    [execution_id] = store.put_executions([execution])

    input_events = [_event(a, execution_id, pb.Event.INPUT, role) for role, a in inputs.items()]
    if input_events:
        store.put_events(input_events)

    output_ids: Dict[str, int] = {}
    new = {role: art for role, art in outputs.items() if not isinstance(art, int)}
    if new:
        for role, art_id in zip(new, store.put_artifacts(list(new.values()))):
            output_ids[role] = art_id
    output_ids.update({role: art for role, art in outputs.items() if isinstance(art, int)})
    output_events = [_event(a, execution_id, pb.Event.OUTPUT, role) for role, a in output_ids.items()]
    if output_events:
        store.put_events(output_events)

    execution.id = execution_id
    execution.last_known_state = pb.Execution.COMPLETE
    store.put_executions([execution])

    for ctx in context_ids:
        attribute(store, ctx, artifact_ids=list(inputs.values()) + list(output_ids.values()),
                  execution_ids=[execution_id])
    return execution_id, output_ids


# ---- queries ------------------------------------------------------------------------
def query_artifacts(store, filter_query: str) -> List[pb.Artifact]:
    return store.get_artifacts(list_options=mlmd.ListOptions(filter_query=filter_query))


def query_executions(store, filter_query: str) -> List[pb.Execution]:
    return store.get_executions(list_options=mlmd.ListOptions(filter_query=filter_query))


def artifacts_in_context(store, context_type: str, context_name: str) -> List[pb.Artifact]:
    return query_artifacts(
        store, f'contexts_a.type = "{context_type}" AND contexts_a.name = "{context_name}"')


def latest_artifact(store, type_name: str) -> Optional[pb.Artifact]:
    arts = store.get_artifacts_by_type(type_name)
    return max(arts, key=lambda a: a.id) if arts else None


def _role(event: pb.Event) -> str:
    for step in event.path.steps:
        if step.WhichOneof("value") == "key":
            return step.key
    return ""


def producing_executions(store, artifact_id: int) -> List[int]:
    return sorted({ev.execution_id for ev in store.get_events_by_artifact_ids([artifact_id])
                   if ev.type in OUTPUT_EVENTS})


def execution_inputs(store, execution_id: int) -> Dict[str, List[int]]:
    """{role: [artifact ids]} that an execution read."""
    out: Dict[str, List[int]] = {}
    for ev in store.get_events_by_execution_ids([execution_id]):
        if ev.type in INPUT_EVENTS:
            out.setdefault(_role(ev), []).append(ev.artifact_id)
    return out


def execution_input_ids_of_type(store, execution_id: int, type_name: str) -> List[int]:
    """Ids of the artifacts of one type an execution read. Uses artifact types rather than
    event roles, so it does not depend on how a component names its inputs."""
    ids = sorted({ev.artifact_id for ev in store.get_events_by_execution_ids([execution_id])
                  if ev.type in INPUT_EVENTS})
    if not ids:
        return []
    type_id = store.get_artifact_type(type_name).id
    return [a.id for a in store.get_artifacts_by_id(ids) if a.type_id == type_id]


# ---- lineage graphs ---------------------------------------------------------------
@dataclass
class Graph:
    artifacts: Set[int] = field(default_factory=set)
    executions: Set[int] = field(default_factory=set)
    edges: Set[Tuple[str, str, str]] = field(default_factory=set)  # (src, dst, role)

    def add_input(self, artifact_id, execution_id, role):
        self.artifacts.add(artifact_id)
        self.executions.add(execution_id)
        self.edges.add((f"a{artifact_id}", f"e{execution_id}", role))

    def add_output(self, execution_id, artifact_id, role):
        self.artifacts.add(artifact_id)
        self.executions.add(execution_id)
        self.edges.add((f"e{execution_id}", f"a{artifact_id}", role))


def upstream(store, artifact_id: int) -> Graph:
    """Everything that went into an artifact: walk OUTPUT events back to the producing
    execution, then its INPUT events back to those artifacts, and repeat."""
    graph = Graph(artifacts={artifact_id})
    queue, seen_exec = deque([artifact_id]), set()
    while queue:
        art = queue.popleft()
        for ev in store.get_events_by_artifact_ids([art]):
            if ev.type not in OUTPUT_EVENTS:
                continue
            graph.add_output(ev.execution_id, art, _role(ev))
            if ev.execution_id in seen_exec:
                continue
            seen_exec.add(ev.execution_id)
            for ev_in in store.get_events_by_execution_ids([ev.execution_id]):
                if ev_in.type in INPUT_EVENTS:
                    graph.add_input(ev_in.artifact_id, ev.execution_id, _role(ev_in))
                    queue.append(ev_in.artifact_id)
    return graph


def downstream(store, artifact_id: int) -> Graph:
    """Everything built from an artifact: executions that read it, what they produced, and on."""
    graph = Graph(artifacts={artifact_id})
    queue, seen_exec = deque([artifact_id]), set()
    while queue:
        art = queue.popleft()
        for ev in store.get_events_by_artifact_ids([art]):
            if ev.type not in INPUT_EVENTS:
                continue
            graph.add_input(art, ev.execution_id, _role(ev))
            if ev.execution_id in seen_exec:
                continue
            seen_exec.add(ev.execution_id)
            for ev_out in store.get_events_by_execution_ids([ev.execution_id]):
                if ev_out.type in OUTPUT_EVENTS:
                    graph.add_output(ev.execution_id, ev_out.artifact_id, _role(ev_out))
                    queue.append(ev_out.artifact_id)
    return graph


def full_graph(store) -> Graph:
    graph = Graph()
    execution_ids = [e.id for e in store.get_executions()]
    if not execution_ids:
        return graph
    for ev in store.get_events_by_execution_ids(execution_ids):
        if ev.type in INPUT_EVENTS:
            graph.add_input(ev.artifact_id, ev.execution_id, _role(ev))
        elif ev.type in OUTPUT_EVENTS:
            graph.add_output(ev.execution_id, ev.artifact_id, _role(ev))
    return graph


def artifact_ids_of_type(store, graph: Graph, type_name: str) -> List[int]:
    if not graph.artifacts:
        return []
    type_id = store.get_artifact_type(type_name).id
    return sorted(a.id for a in store.get_artifacts_by_id(sorted(graph.artifacts))
                  if a.type_id == type_id)


def graph_to_mermaid(store, graph: Graph, lab_execution_types: Iterable[str] = (),
                     highlight: Iterable[int] = ()) -> str:
    """Left-to-right flowchart: rounded nodes are artifacts, boxes are executions (labelled
    with the TFX component id when TFX recorded one), edge labels are the event roles.
    Executions of the lab's own types get their own colour; artifact ids in `highlight`
    get a thicker outline."""
    lab_types = set(lab_execution_types)
    highlight = set(highlight)
    art_types = {t.id: t.name for t in store.get_artifact_types()}
    exe_types = {t.id: t.name for t in store.get_execution_types()}
    lines = ["flowchart LR"]
    arts = store.get_artifacts_by_id(sorted(graph.artifacts)) if graph.artifacts else []
    exes = store.get_executions_by_id(sorted(graph.executions)) if graph.executions else []
    tfx_nodes, lab_nodes = [], []
    for a in sorted(arts, key=lambda x: x.id):
        lines.append(f'  a{a.id}(["{short_name(art_types[a.type_id])} {a.id}"])')
    for e in sorted(exes, key=lambda x: x.id):
        props = props_to_dict(e)
        name = props.get("component_id") or short_name(exe_types[e.type_id])
        lines.append(f'  e{e.id}["{name} {e.id}"]')
        (lab_nodes if exe_types[e.type_id] in lab_types else tfx_nodes).append(f"e{e.id}")
    for src, dst, role in sorted(graph.edges):
        label = f"|{role}|" if role else ""
        lines.append(f"  {src} -->{label} {dst}")
    lines += [
        "  classDef artifact fill:#dbe8f2,stroke:#2c6e9b,color:#1f2a30",
        "  classDef tfx fill:#f1e6cf,stroke:#7a5c1e,color:#1f2a30",
        "  classDef lab fill:#d6eedf,stroke:#2f7d57,color:#1f2a30",
    ]
    if arts:
        lines.append("  class " + ",".join(f"a{a.id}" for a in sorted(arts, key=lambda x: x.id)) + " artifact")
    if tfx_nodes:
        lines.append("  class " + ",".join(tfx_nodes) + " tfx")
    if lab_nodes:
        lines.append("  class " + ",".join(lab_nodes) + " lab")
    for a in sorted(highlight & graph.artifacts):
        lines.append(f"  style a{a} stroke-width:3px")
    return "\n".join(lines)


def inventory(store) -> Dict[str, Dict[str, int]]:
    art_types = {t.id: short_name(t.name) for t in store.get_artifact_types()}
    exe_types = {t.id: short_name(t.name) for t in store.get_execution_types()}
    arts: Dict[str, int] = {}
    for a in store.get_artifacts():
        arts[art_types[a.type_id]] = arts.get(art_types[a.type_id], 0) + 1
    exes: Dict[str, int] = {}
    for e in store.get_executions():
        exes[exe_types[e.type_id]] = exes.get(exe_types[e.type_id], 0) + 1
    return {"artifacts": dict(sorted(arts.items())), "executions": dict(sorted(exes.items())),
            "contexts": len(store.get_contexts())}
