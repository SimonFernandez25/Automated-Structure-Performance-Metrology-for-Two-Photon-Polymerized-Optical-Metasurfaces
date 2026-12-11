# Intentional-array microscopy classification

This code implements the intentional-array microscopy pipeline from *Automated Structure-Performance Metrology for Two-Photon Polymerized Optical Metasurfaces*.

## Run the pipeline

Tested with Python 3.10. The three study micrographs in `inputs/` are already
cropped to the array boundaries. For other images, crop to the lattice bounds
and align rows and columns before running.

```sh
python -m pip install -r requirements.txt
python pipeline.py inputs
```

The pipeline pools all three arrays. It creates a 21 by 21 grid per image,
and extracts nominal 64 by 64 pixel tiles. It then runs Missing, Fallen,
sharp-contrast, and local outlier factor stages in sequence. Assigned sites
exit the pipeline. Sites still unassigned at the end are Good. The CSV records the array, one-based
row and column, prediction, and decision stage in `outputs/site_predictions.csv`.

To export the crops, run `python segment.py inputs`.
