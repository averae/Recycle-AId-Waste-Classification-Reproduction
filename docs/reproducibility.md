# Reproduction checklist

1. Use Python 3.10–3.12 and install the pinned packages: `python -m pip install -r requirements.txt`.
2. Download TrashNet from the linked Kaggle dataset using its provider-approved process. Extract the four supported folders under `data/trashnet/`. Do not commit the data or credentials.
3. Validate image folders and counts: `python scripts/prepare_dataset.py --dataset-dir data/trashnet`.
4. Run the independent, default ResNet-50 and ResNet-152 training commands in the root README. Do not run only one model and claim a two-model comparison.
5. Inspect each `results/<architecture>/experiment.json`, `split.csv`, `history.csv`, checkpoint, and training curves. Keep hardware/runtime and data provenance with any shared results.
6. Evaluate both models on their persisted common validation split. If actual independent test images are available, place them in separate class folders, check their provenance, and run independent evaluation. Use `--require-100-per-class` to enforce the paper’s sample count.
7. Run `python scripts/compare_results.py`; confirm each result row’s protocol and that missing runs remain “Not yet run.”
8. For a pipeline smoke test, use a small `--max-samples-per-class`, fewer epochs, and lower resolution, and label the output as a smoke test—not as reproduced research.

The random seed defaults to 42 and is recorded along with runtime devices, dependencies, effective hyperparameters, and the saved split. Deterministic operations are requested where TensorFlow supports them. Reproducibility is not guaranteed across hardware/software environments.
