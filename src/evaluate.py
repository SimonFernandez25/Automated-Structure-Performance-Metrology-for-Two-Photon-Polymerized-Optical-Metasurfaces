"""Score site decisions against the human visual grades."""

import numpy as np
import pandas as pd

CLASSES = ["Good", "Missing", "Fallen", "Irregular"]


def score(truth, predicted, title):
    matrix = pd.crosstab(pd.Series(truth, name="visual grade"), pd.Series(predicted, name="prediction"))
    matrix = matrix.reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    counts = matrix.to_numpy()
    reference, called, correct = counts.sum(1), counts.sum(0), np.diag(counts)
    with np.errstate(divide="ignore", invalid="ignore"):
        table = pd.DataFrame({"reference": reference, "predicted": called, "correct": correct,
                              "precision": correct / called, "recall": correct / reference,
                              "f1": 2 * correct / (reference + called)}, index=CLASSES)
    summary = {"sites": int(counts.sum()), "accuracy": correct.sum() / counts.sum(),
               "balanced_accuracy": table.recall.mean(), "macro_f1": table.f1.mean(),
               "good_flagged": int(counts[0, 1:].sum())}
    print(f"\n{title}\n{matrix.to_string()}\n\n{table.round(3).to_string()}")
    print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in summary.items()))
    return matrix, table, summary
