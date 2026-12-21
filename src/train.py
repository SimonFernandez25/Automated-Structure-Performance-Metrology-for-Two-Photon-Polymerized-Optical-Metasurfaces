"""Train and evaluate the supervised site classifier.

1. Held-out evaluation: each natural array is predicted by a model trained on the intentional
   arrays and the other natural arrays. The 10, 11, and 12 um arrays were imaged together and
   are withheld together.
2. Final model: trained on every graded site and saved to model/supervised_extratrees.joblib.

    python src/train.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from evaluate import CLASSES, score
from site_features import site_features
from tiles import DATA

ROOT = Path(__file__).resolve().parents[1]
DEFECT_THRESHOLD = 0.20
IMAGED_TOGETHER = {"height_10um": "height_10-12um", "height_11um": "height_10-12um", "height_12um": "height_10-12um"}


def new_model():
    return ExtraTreesClassifier(n_estimators=180, min_samples_leaf=2, max_features="sqrt", random_state=42)


def decide(model, features):
    """Most probable defect class if total defect probability >= threshold, else Good."""
    p = pd.DataFrame(model.predict_proba(features), columns=model.classes_)
    defect = p.drop(columns="Good").idxmax(axis=1)
    return defect.where(1 - p.Good >= DEFECT_THRESHOLD, "Good").to_numpy()


def main():
    sites = pd.read_csv(DATA / "labels.csv")
    with threadpool_limits(limits=1):
        print("extracting site features ...", flush=True)
        features = site_features(sites)
        graded = sites.label.isin(CLASSES).to_numpy()
        natural = sites.cohort.eq("natural").to_numpy()
        group = sites.array.map(lambda a: IMAGED_TOGETHER.get(a, a)).to_numpy()

        sites["heldout_prediction"] = ""
        for held_out in pd.unique(group[natural]):
            test = natural & (group == held_out)
            train = graded & ~test
            model = new_model().fit(features[train], sites.label[train])
            sites.loc[test, "heldout_prediction"] = decide(model, features[test])
            print("held out", held_out, flush=True)

        final = new_model().fit(features[graded], sites.label[graded])
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "model").mkdir(exist_ok=True)
    sites.to_csv(ROOT / "outputs/supervised_heldout_predictions.csv", index=False)
    joblib.dump({"model": final, "defect_threshold": DEFECT_THRESHOLD}, ROOT / "model/supervised_extratrees.joblib", compress=3)
    evaluated = sites[graded & natural]
    score(evaluated.label, evaluated.heldout_prediction, "Supervised classifier, natural arrays, each array held out")
    print("\nsaved model/supervised_extratrees.joblib")


if __name__ == "__main__":
    main()
