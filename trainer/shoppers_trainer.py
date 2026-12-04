"""TFX Trainer module: a Keras purchase classifier built from the curated schema.

The model reads its category vocabularies (Month, VisitorType) straight from the schema's
string domains, and its input dtypes from the schema's feature types. So the schema the
Trainer is given decides the model's input layer, and ML Metadata records which schema that
was. Feature lists and hyperparameters arrive through custom_config (set in src/config.py),
which TFX stores with the Trainer execution.

This file is packaged by TFX on its own, so it imports nothing from src/.
"""
import json
import os

import tensorflow as tf
from tensorflow_metadata.proto.v0 import schema_pb2
from tensorflow_transform.tf_metadata import schema_utils
from tfx import v1 as tfx
from tfx_bsl.public import tfxio

_DTYPES = {schema_pb2.INT: tf.int64, schema_pb2.FLOAT: tf.float32, schema_pb2.BYTES: tf.string}


def _feature(schema, name):
    for feature in schema.feature:
        if feature.name == name:
            return feature
    raise KeyError(f"{name} not in schema")


def _vocabulary(schema, name):
    feature = _feature(schema, name)
    kind = feature.WhichOneof("domain_info")
    if kind == "domain":
        domain = next(d for d in schema.string_domain if d.name == feature.domain)
    elif kind == "string_domain":
        domain = feature.string_domain
    else:
        raise ValueError(f"{name} has no string domain in the schema")
    return list(domain.value)


def _input_fn(file_pattern, data_accessor, schema, label, feature_names, batch_size):
    dataset = data_accessor.tf_dataset_factory(
        file_pattern,
        tfxio.TensorFlowDatasetOptions(batch_size=batch_size, label_key=label),
        schema=schema)
    # keep only the model's inputs; the ID columns stay in the data but not in the model
    return dataset.map(lambda feats, y: ({k: feats[k] for k in feature_names}, y)).repeat()


def _build_model(schema, cfg):
    inputs, parts = {}, []
    for name in cfg["log_features"]:  # counts, durations, page value: long tails
        inp = tf.keras.Input(shape=(1,), name=name, dtype=_DTYPES[_feature(schema, name).type])
        inputs[name] = inp
        parts.append(tf.math.log1p(tf.maximum(tf.cast(inp, tf.float32), 0.0)))
    for name in cfg["unit_features"]:  # already in [0, 1]
        inp = tf.keras.Input(shape=(1,), name=name, dtype=_DTYPES[_feature(schema, name).type])
        inputs[name] = inp
        parts.append(tf.cast(inp, tf.float32))
    for name in cfg["categorical_features"]:
        inp = tf.keras.Input(shape=(1,), name=name, dtype=tf.string)
        inputs[name] = inp
        lookup = tf.keras.layers.StringLookup(vocabulary=_vocabulary(schema, name),
                                              output_mode="one_hot", name=f"{name}_lookup")
        parts.append(lookup(inp))

    x = tf.keras.layers.concatenate(parts)
    x = tf.keras.layers.BatchNormalization()(x)
    for units in cfg["hidden_units"]:
        x = tf.keras.layers.Dense(units, activation="relu")(x)
        x = tf.keras.layers.Dropout(cfg["dropout"])(x)
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="purchase_probability")(x)

    model = tf.keras.Model(inputs=inputs, outputs=output)
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg["learning_rate"]),
                  loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc"),
                           tf.keras.metrics.BinaryAccuracy(name="accuracy")])
    return model


def run_fn(fn_args: tfx.components.FnArgs):
    cfg = fn_args.custom_config
    tf.keras.utils.set_random_seed(cfg["seed"])
    schema = tfx.utils.parse_pbtxt_file(fn_args.schema_path, schema_pb2.Schema())
    features = cfg["log_features"] + cfg["unit_features"] + cfg["categorical_features"]

    train_ds = _input_fn(fn_args.train_files, fn_args.data_accessor, schema, cfg["label"],
                         features, cfg["batch_size"])
    eval_ds = _input_fn(fn_args.eval_files, fn_args.data_accessor, schema, cfg["label"],
                        features, cfg["batch_size"])

    model = _build_model(schema, cfg)
    model.summary(print_fn=print)
    epochs = cfg["epochs"]
    history = model.fit(train_ds, epochs=epochs,
                        steps_per_epoch=max(1, fn_args.train_steps // epochs),
                        validation_data=eval_ds, validation_steps=fn_args.eval_steps,
                        verbose=2)

    # Serving signature: serialized tf.Examples in, purchase probability out.
    # The feature spec comes from the same schema, minus the label.
    feature_spec = schema_utils.schema_as_feature_spec(schema).feature_spec
    serving_spec = {k: feature_spec[k] for k in features}

    @tf.function(input_signature=[tf.TensorSpec(shape=[None], dtype=tf.string, name="examples")])
    def serve(serialized):
        parsed = tf.io.parse_example(serialized, serving_spec)
        return {"probability": model(parsed, training=False)}

    model.save(fn_args.serving_model_dir, save_format="tf",
               signatures={"serving_default": serve})

    os.makedirs(fn_args.model_run_dir, exist_ok=True)
    with open(os.path.join(fn_args.model_run_dir, "history.json"), "w") as fh:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, fh)
