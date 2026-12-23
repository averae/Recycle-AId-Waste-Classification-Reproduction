# Dataset setup

This reproduction uses the four requested TrashNet classes only: `cardboard`, `metal`, `paper`, and `plastic`. The `glass` and general `trash` classes are excluded by discovery and are not used in training or evaluation.

1. Download the dataset from [Kaggle: TrashNet](https://www.kaggle.com/datasets/feyzazkefe/trashnet).
2. Read and comply with the dataset provider’s current license and terms. This repository does not redistribute the dataset.
3. Extract the archive so the four class folders are nested under `data/trashnet/`. For example:

   ```text
   data/trashnet/
   ├── cardboard/
   ├── glass/       # ignored
   ├── metal/
   ├── paper/
   ├── plastic/
   └── trash/       # ignored
   ```

   A single enclosing folder from an archive is also accepted when each requested class folder occurs only once under the chosen dataset directory.
4. Validate and report class counts before training:

   ```bash
   python scripts/prepare_dataset.py --dataset-dir data/trashnet
   ```

Training and validation paths are split at runtime using the configured seed. Images are decoded and resized in a `tf.data` pipeline rather than loaded in full into memory.

## Independent test images

Place genuine, independently sourced images under `data/independent_test/<class>/`. Do not copy training/validation images into this directory. The evaluator rejects path and exact-byte overlaps with the actual saved split. For a strict paper-style count, use exactly 100 images per class and pass `--require-100-per-class`. The paper’s custom enclosure images are not publicly included here and must not be fabricated.

Downloaded datasets, private photos, model weights, and generated experiment artifacts are excluded from version control.
