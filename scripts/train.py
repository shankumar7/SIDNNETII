"""Evaluate the sign-to-text models and train the one the app uses.

    python scripts/train.py                     # compare all models, train the final one
    python scripts/train.py --models geometric  # cross-validate only some models
    python scripts/train.py --skip-cv           # only train the final model

Models compared:
    baseline         the original prototype (1x1 CNN + attention + LSTM)
    transformer      transformer encoder over the 21 joints
    transformer+aug  the same, with rotation/scale/noise augmentation
    signnet+aug      transformer plus a joint-distance branch, augmented
    geometric        SVM on coordinates + joint distances, hand shape only
    body             the same plus body position and second hand (shipped)

The neural models and "geometric" see only the signing hand's 42 coordinates;
"body" also sees the body-context features from signnet/body.py.

The dataset contains up to three augmented copies of each source photo, so
cross-validation groups copies of the same photo together: a photo is never in
the training and test folds at the same time.

Writes models/sign_to_text.joblib, reports/metrics.json and
docs/images/confusion_matrix.png.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signnet.classifier import build_classifier  # noqa: E402
from signnet.landmarks import FEATURES  # noqa: E402
from signnet.vocabulary import LABELS, ROOT  # noqa: E402

SEED = 42
EPOCHS = 120


def source_groups(paths: np.ndarray, y: np.ndarray) -> np.ndarray:
    names = [re.sub(r"\.rf\.[0-9a-f]+", "", Path(p).name) for p in paths]
    keys = {k: i for i, k in enumerate(sorted(set(zip(y.tolist(), names, strict=False))))}
    return np.array([keys[(c, n)] for c, n in zip(y.tolist(), names, strict=False)])


def fit_predict(kind: str, x_tr, y_tr, x_te, seed: int) -> np.ndarray:
    if kind in ("geometric", "body"):
        if kind == "geometric":
            x_tr, x_te = x_tr[:, :FEATURES], x_te[:, :FEATURES]
        # Same decision rule as the app: the SVM's own prediction, not argmax of probabilities.
        pred = build_classifier(seed).fit(x_tr, y_tr).predict(x_te)
        return np.eye(len(LABELS))[pred]

    x_tr, x_te = x_tr[:, :FEATURES], x_te[:, :FEATURES]

    import keras

    from signnet.model import augment, build_baseline, build_transformer

    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    if kind == "baseline":
        scaler = StandardScaler().fit(x_tr)
        model = build_baseline(len(LABELS))
        model.fit(scaler.transform(x_tr), y_tr, epochs=EPOCHS, batch_size=32, verbose=0)
        return model.predict(scaler.transform(x_te), verbose=0)

    if kind.endswith("+aug"):
        x_tr, y_tr = np.concatenate([x_tr, augment(x_tr, rng)]), np.concatenate([y_tr] * 9)
    model = build_transformer(len(LABELS), geometric=kind.startswith("signnet"))
    model.fit(x_tr, y_tr, epochs=EPOCHS, batch_size=64, verbose=0, shuffle=True)
    return model.predict(x_te, verbose=0)


def cross_validate(x, y, groups, kinds) -> dict:
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(x, y, groups))
    results = {}
    for kind in kinds:
        accs, f1s, oof = [], [], np.zeros(len(y), dtype=int)
        for i, (tr, te) in enumerate(folds):
            pred = fit_predict(kind, x[tr], y[tr], x[te], SEED + i).argmax(1)
            oof[te] = pred
            accs.append(accuracy_score(y[te], pred))
            f1s.append(f1_score(y[te], pred, average="macro"))
            print(f"  {kind:<16} fold {i + 1}: accuracy {accs[-1]:.3f}")
        results[kind] = {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "macro_f1_mean": float(np.mean(f1s)),
            "out_of_fold_predictions": oof.tolist(),
        }
        print(f"{kind:<16} accuracy {np.mean(accs):.3f} ± {np.std(accs):.3f}, macro-F1 {np.mean(f1s):.3f}\n")
    return results


def plot_confusion(y_true, y_pred, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=range(len(LABELS)), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7), dpi=150)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(LABELS)), LABELS, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            if cm[i, j] >= 0.1:
                ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "#1f2937")
    ax.set_title("Sign-to-text confusion matrix (grouped 5-fold CV)", fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--models", nargs="+",
                        default=["baseline", "transformer", "transformer+aug", "signnet+aug", "geometric", "body"],
                        help="configurations to cross-validate")
    args = parser.parse_args()

    data = np.load(ROOT / "data" / "landmarks.npz")
    x, y = data["X"], data["y"]
    groups = source_groups(data["paths"], y)
    print(f"{len(y)} samples from {len(set(groups))} distinct photos, {len(LABELS)} signs\n")

    metrics = {"samples": int(len(y)), "distinct_photos": int(len(set(groups))), "classes": len(LABELS)}
    if not args.skip_cv:
        cv = cross_validate(x, y, groups, args.models)
        if "body" in cv:
            plot_confusion(y, cv["body"]["out_of_fold_predictions"],
                           ROOT / "docs" / "images" / "confusion_matrix.png")
        for v in cv.values():
            v.pop("out_of_fold_predictions")
        report = ROOT / "reports" / "metrics.json"
        old = json.loads(report.read_text()) if report.exists() else {}
        same_data = old.get("samples") == metrics["samples"]
        metrics["cross_validation"] = (old.get("cross_validation", {}) if same_data else {}) | cv

    print("Training the final model on all samples...")
    model = build_classifier(SEED).fit(x, y)
    out = ROOT / "models" / "sign_to_text.joblib"
    out.parent.mkdir(exist_ok=True)
    joblib.dump(model, out, compress=3)
    print(f"Saved {out.relative_to(ROOT)}")

    report = ROOT / "reports" / "metrics.json"
    report.parent.mkdir(exist_ok=True)
    if args.skip_cv and report.exists():
        metrics = json.loads(report.read_text())
    metrics["shipped_model"] = "body"
    metrics.pop("parameters", None)
    report.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
