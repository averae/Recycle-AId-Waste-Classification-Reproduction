# Results and artifacts

No experiment has been run by this repository’s authoring workflow. There are no model checkpoints, confusion matrices, or measured reproduction results checked in.

`published_results.json` records only per-class precision values visible in the paper’s indexed abstract; the architecture attribution and overall accuracy remain unknown in that source and are represented by `null`. The repository does not claim that these figures are independently reproduced.

After running the training, evaluation, and comparison scripts, generated files include:

- `resnet50/` and `resnet152/`: checkpoints, final models, `experiment.json`, `split.csv`, `history.csv`, and training curves.
- `metrics_<architecture>_<evaluation-set>.json` and `.csv`: numerical metrics and evaluation protocol.
- `confusion_<architecture>_<evaluation-set>.png`: confusion matrix.
- `comparison.json` and `comparison.csv`: published-vs-measured status and scores.
- `model_comparison.png`: chart of models with measured result files.

Generated artifacts and model files are ignored by Git. Keep experiment outputs with the associated dataset provenance and runtime report if sharing results.
