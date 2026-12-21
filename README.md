# Site-level defect classification for two-photon polymerized metasurfaces

Data and code for the microscopy classification in *Automated Structure–Performance Metrology for Two-Photon Polymerized Optical Metasurfaces*.

## Contents

```
data/images/intentional/   three intentionally defective 21 x 21 arrays
data/images/natural/       eleven natural height and scale arrays
data/labels.csv            human visual grade of every site: Good, Missing, Fallen, Irregular, or Ungraded
data/calibration.csv       lattice registration for the natural micrographs
model/                     trained supervised classifier
src/unsupervised.py        unsupervised pipeline
src/train.py               supervised classifier: held-out evaluation and final model
```

`Ungraded` sites lie on write-field seams. They are not used for training or scoring but are kept because neighboring sites use them for context.

## Run

Tested with Python 3.13 and the pinned versions in `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python src/unsupervised.py   # Table 1, and the unsupervised natural-array results
python src/train.py          # Table 3, the supervised natural-array results, and model/
```

Both scripts print confusion matrices and class metrics and write site-level predictions to `outputs/`. `train.py` predicts each natural array with a model trained on the intentional arrays and the other natural arrays, with the 10, 11, and 12 µm arrays withheld together, and then retrains on every graded site to produce `model/supervised_extratrees.joblib`.

## Using the trained model

```python
import sys, joblib, pandas as pd
sys.path.insert(0, "src")
from site_features import site_features
from train import decide

saved = joblib.load("model/supervised_extratrees.joblib")
sites = pd.read_csv("data/labels.csv").query("array == 'height_10um'")
predicted = decide(saved["model"], site_features(sites))
```

New arrays need a row in `data/calibration.csv` and a site list with `array`, `row`, `col`, and `cohort` columns.

## License

MIT
