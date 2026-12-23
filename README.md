# Recycle AId: independent waste-classification reproduction

An educational, independent implementation of the software-based image-classification experiments in **“Recycle AId: Training an Artificial Intelligence Model Based on Computer Vision for Solid Waste Classification.”** It uses TensorFlow/Keras, ImageNet-pretrained ResNet-50 and ResNet-152, and the publicly available TrashNet images. It is not the original authors’ implementation, and this repository does not contain the paper’s custom camera images.

> **Scientific status:** no model training or independent test evaluation has been run as part of creating this repository. Results produced by the scripts are written only after an experiment is actually run. The paper’s hybrid dataset cannot be reproduced without its custom images.

## Paper and objective

**Citation:** M. Melendez-Villadiego, M. K. Huerta, J. Manzur-Urueta, O. S. Gonzalez, V. Oliveros-Corredor, C. Viloria-Nunez, and D. Rueda-Delgado, “Recycle AId: Training an Artificial Intelligence Model Based on Computer Vision for Solid Waste Classification,” *IEEE Access*, vol. 14, 2026. [https://doi.org/10.1109/ACCESS.2026.3662988](https://doi.org/10.1109/ACCESS.2026.3662988).

The paper classifies **cardboard, metal, paper, and plastic** using transfer learning on a hybrid dataset of TrashNet and custom images captured in a sorting enclosure. This reproduction supports a clearly labeled TrashNet-only partial reproduction, while allowing genuine external images to be supplied by a researcher.

## Implemented methodology

| Setting | Default |
|---|---|
| Classes | cardboard, metal, paper, plastic |
| Input | RGB image resized to 1024 × 768 pixels (width × height), 3 channels |
| Split | Reproducible, stratified 80% training / 20% validation |
| Backbones | ImageNet-pretrained Keras ResNet-50 and ResNet-152, separate runs |
| Classifier | Global average pooling → Dense(512, ReLU) → Dense(4, softmax) |
| Optimizer / learning rate | Adam / 0.001 |
| Batch size / epochs | 32 / 50 |
| Loss | Sparse categorical cross-entropy |

Both backbones use Keras ResNet Caffe preprocessing. The full pretrained backbone is trainable by default to reflect the paper’s description of fine-tuning. Since the paper does not specify frozen layers or a fine-tuning schedule, this is an implementation assumption; set `model.freeze_backbone: true` or `model.fine_tune_at` in `config.yaml` to change it. The implementation uses the Keras **ResNet-152 v1** application, not ResNet-152V2.

## Dataset

Download and extract [TrashNet from Kaggle](https://www.kaggle.com/datasets/feyzazkefe/trashnet) yourself. See [`data/README.md`](data/README.md) for directory layout and data-handling details. Place the four class folders under `data/trashnet/`; `glass` and general `trash` are not used. No Kaggle API credentials or dataset files are included.

The paper reports a hybrid dataset of 2,095 images, including custom hardware-captured images unavailable here. The local dataset is therefore not that 2,095-image hybrid dataset. The `prepare_dataset` command validates the four classes, reports counts and unreadable files, and checks for exact duplicate files. Duplicate detection is byte-identical SHA-256 matching; it does not detect near-duplicates.

```bash
python scripts/prepare_dataset.py --dataset-dir data/trashnet
```

Independent evaluation images must be genuine, separately held-out images, organized in the same four class folders. The evaluator checks both resolved file paths and exact file hashes against the saved training/validation split. For the paper’s test design, require exactly 100 images per class:

```bash
python scripts/evaluate_models.py \
  --architecture resnet50 \
  --model-path results/resnet50/best_model.keras \
  --dataset-dir data/independent_test \
  --evaluation-set independent \
  --require-100-per-class
```

If no independent test data is available, use the validation set and report it as validation—not as a reproduction of the paper’s independent test evaluation.

## Installation

Use Python 3.10–3.12 and preferably a clean virtual environment. The pinned dependencies are in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

TensorFlow uses a compatible GPU automatically when available; otherwise it runs on CPU. The first model construction with `weights: imagenet` downloads the published Keras ImageNet weights. This repository does not launch training automatically.

## Train the two models independently

Run commands from the repository root. The default configuration uses the paper’s full 50-epoch settings. Each command writes the best validation-accuracy checkpoint, final model, per-epoch history, split, configuration/runtime record, and training curves under `results/<architecture>/`.

```bash
python scripts/train_resnet50.py --dataset-dir data/trashnet
python scripts/train_resnet152.py --dataset-dir data/trashnet
```

Any setting can be overridden without editing the YAML:

```bash
python scripts/train_resnet50.py \
  --dataset-dir data/trashnet \
  --batch-size 32 --learning-rate 0.001 --epochs 50 \
  --image-size 768 1024 --seed 42 \
  --output-dir results/resnet50
```

For a small pipeline check only (not a research run):

```bash
python scripts/train_resnet50.py --dataset-dir data/trashnet \
  --epochs 1 --image-size 224 224 --batch-size 4 \
  --max-samples-per-class 20 --output-dir results/smoke_resnet50
```

The default validation evaluation reads the saved split so both architectures are evaluated on the same held-out images. Evaluation writes JSON/CSV metrics and a confusion-matrix figure:

```bash
python scripts/evaluate_models.py --architecture resnet50 \
  --model-path results/resnet50/best_model.keras --evaluation-set validation
python scripts/evaluate_models.py --architecture resnet152 \
  --model-path results/resnet152/best_model.keras --evaluation-set validation
python scripts/compare_results.py
```

Metrics include accuracy, per-class precision/recall/F1/accuracy, macro- and weighted-F1, supports, and a confusion matrix. `compare_results.py` reports **Not yet run** until corresponding metric files exist; it does not create estimates.

## Google Colab

Open [`notebooks/Recycle_AId_Reproduction_Colab.ipynb`](notebooks/Recycle_AId_Reproduction_Colab.ipynb) in Colab, select a GPU runtime if available, and set `SMOKE_TEST = True` for a small subset and short run or `False` for the 50-epoch experiment. Put the four-class dataset in Google Drive and update the notebook’s dataset path. The notebook copies results to Drive and has no saved outputs because it has not been executed.

## Results

| Source / run | Result status |
|---|---|
| Paper, reported proposed model | The IEEE-indexed abstract reports class precision: metal 87.1%, paper 70.2%, plastic 76.3%, cardboard 70.2%. The accessible abstract excerpt does not establish an architecture-specific attribution; it is not assigned to ResNet-50 or ResNet-152 here. |
| ResNet-50 reproduction | **Not yet run** |
| ResNet-152 reproduction | **Not yet run** |
| Paper overall accuracy and ResNet-152 metrics | **Not verified in accessible primary text; not supplied** |

See [`docs/paper_comparison.md`](docs/paper_comparison.md) and [`results/README.md`](results/README.md) for provenance and reporting rules. Published figures are not independently measured results.

## Reproducibility and limitations

- Run the unit suite with `python -m unittest discover -s tests -v`. The model-construction test is skipped when TensorFlow is not installed.
- Seed 42 is applied to Python, NumPy, and TensorFlow; deterministic TensorFlow operations are requested where supported. `experiment.json` records configuration, runtime, devices, and split details.
- GPU type, library versions, input resolution, data composition, preprocessing, and initialization can affect results. Deterministic execution is not guaranteed across hardware and TensorFlow/CUDA versions.
- The public TrashNet subset does not reproduce the paper’s hybrid data or real enclosure domain. Validation results must not be presented as independent-test results.
- Exact duplicate detection cannot detect visual near-duplicates; all external test images still require a human provenance/leakage review.
- ResNet-152 is memory intensive at the paper’s image resolution. Lowering resolution or using a smaller batch is a practical deviation and must be recorded.
- Custom external images are not created, generated, or included by this project.

Detailed methods and assumptions: [`docs/methodology.md`](docs/methodology.md). Limitations: [`docs/limitations.md`](docs/limitations.md). Reproduction checklist: [`docs/reproducibility.md`](docs/reproducibility.md).

## Attribution and educational use

This repository is an independent educational software reproduction. It does not claim authorship of the paper, its scientific contributions, the TrashNet dataset, or original custom images. Cite the paper and the dataset when using this code or reporting results, and follow the dataset provider’s current license and terms. Do not describe locally produced metrics as the paper’s results.

## Repository map

```text
src/       dataset, preprocessing, models, training, evaluation, plots, utilities
scripts/   dataset preparation, independent training/evaluation, result comparison
tests/     unit tests; TensorFlow-specific model test skips when TensorFlow is absent
data/      dataset instructions; downloaded data is not committed
docs/      methodology, comparison, limitations, reproducibility
results/   published-results provenance and generated-result instructions
notebooks/ Colab workflow (unexecuted)
```

## License

The reproduction code is provided under the MIT License; see [`LICENSE`](LICENSE). Dataset and paper rights remain with their respective owners.
