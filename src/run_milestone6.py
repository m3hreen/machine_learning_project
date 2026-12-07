"""Regenerate the held-out comparison table and figure with frozen PM5 settings."""
import hashlib
import json
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix

from run_age_sensitivity import BUILDERS
from run_milestone5_validation import (
    LANGUAGES, PROCESSED, REPORTS, SEED, VECTOR_SETTINGS, TfidfVectorizer,
    bootstrap_macro_f1, scores,
)

MODELS = {"majority": "Majority baseline", "logistic_regression": "Logistic regression",
          "linear_svm": "Linear SVM"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(language, selected, inputs):
    path = PROCESSED / f"{language}_clean.csv"
    manifest = PROCESSED / f"{language}_split_manifest.csv"
    for filename, key in [(path, "data_sha256"), (manifest, "manifest_sha256")]:
        if digest(filename) != inputs[key]:
            raise ValueError(f"{filename.name} differs from the validation run.")
    frame = pd.read_csv(path, keep_default_na=False).merge(
        pd.read_csv(manifest), on="text_id", validate="one_to_one", how="outer", indicator=True
    )
    if not frame["_merge"].eq("both").all():
        raise ValueError(f"Invalid split manifest: {language}")
    training = frame.loc[frame["split"].eq("train")]
    test = frame.loc[frame["split"].eq("test")]
    vectorizer = TfidfVectorizer(**VECTOR_SETTINGS)
    train_vectors = vectorizer.fit_transform(training["text"])
    test_vectors = vectorizer.transform(test["text"])
    labels = test["label"].to_numpy()
    predictions = {"majority": (None, np.full(len(labels), training["label"].mode().iloc[0]))}
    for name, build in BUILDERS.items():
        c = float(selected.loc[(language, name), "c"])
        model = build(c).fit(train_vectors, training["label"])
        if np.max(model.n_iter_) >= model.max_iter:
            raise RuntimeError(f"{language} {name} reached the iteration limit.")
        predictions[name] = (c, model.predict(test_vectors))

    rows = []
    for name, (c, pred) in predictions.items():
        tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
        low, high = bootstrap_macro_f1(labels, pred)
        rows.append(dict(language=language, model=name, c=c, train_n=len(training),
                         test_n=len(test), **scores(labels, pred), ci_low=low, ci_high=high,
                         tn=tn, fp=fp, fn=fn, tp=tp))
    return rows


def write_figure(results, path):
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    positions = np.arange(len(LANGUAGES))
    for offset, (model, label), color in zip(
        (-0.23, 0, 0.23), MODELS.items(), ("#555555", "#006C86", "#B6451C")
    ):
        rows = results.loc[results["model"].eq(model)].set_index("language").loc[list(LANGUAGES)]
        ax.hlines(positions + offset, rows["ci_low"], rows["ci_high"], color=color)
        ax.scatter(rows["macro_f1"], positions + offset, label=label, color=color, s=26)
    ax.set(yticks=positions, yticklabels=[name.title() for name in LANGUAGES],
           xlabel="Held-out macro-F1 (95% row-bootstrap interval)", xlim=(0, 1.02))
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    source = REPORTS / "milestone5"
    selection = source / "validation_results.csv"
    provenance = source / "experiment_log.json"
    selected = pd.read_csv(selection).set_index(["language", "model"], verify_integrity=True)
    inputs = json.loads(provenance.read_text())["inputs"]
    rows = []
    for language in LANGUAGES:
        rows.extend(evaluate(language, selected, inputs[language]))
        print(f"{language}: {rows[-1]['test_n']:,} held-out records evaluated", flush=True)

    destination = REPORTS / "milestone6"
    destination.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(destination / "held_out_results.csv", index=False)
    write_figure(results, destination / "held_out_macro_f1.png")
    log = dict(partition="test", fit_partition="train", tuning_on_test=False, seed=SEED,
               bootstrap_draws=2000, selection_sha256=digest(selection),
               validation_log_sha256=digest(provenance), inputs=inputs, vectorizer=VECTOR_SETTINGS,
               svm_dual="auto", python=platform.python_version(), platform=platform.platform(),
               numpy=np.__version__, pandas=pd.__version__, scikit_learn=sklearn.__version__,
               matplotlib=matplotlib.__version__)
    (destination / "held_out_experiment_log.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    main()
