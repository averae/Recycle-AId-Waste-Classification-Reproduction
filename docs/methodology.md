# Methodology and implementation assumptions

## Paper protocol

The target work is M. Melendez-Villadiego et al., “Recycle AId: Training an Artificial Intelligence Model Based on Computer Vision for Solid Waste Classification,” *IEEE Access*, vol. 14, 2026, DOI [10.1109/ACCESS.2026.3662988](https://doi.org/10.1109/ACCESS.2026.3662988). As stated in the paper and the supplied problem specification, the four labels are cardboard, metal, paper, and plastic; the study uses a 2,095-image hybrid dataset combining TrashNet and custom images collected in a physical enclosure. Its reported experimental settings include 1024 × 768 × 3 images, an 80/20 training/validation split, pretrained ResNet-50 and ResNet-152, a 512-unit dense classifier, Adam at 0.001, batch size 32, 50 epochs, and sparse categorical cross-entropy.

## Data protocol in this reproduction

Only the four named TrashNet class folders are loaded. Each class is stratified into training and validation partitions with a 0.2 validation fraction and seed 42. A split is persisted for each run. Both architectures use the same deterministic paths and labels when run with the same dataset, seed, and split settings. The input pipeline decodes individual files, resizes to height 768 by width 1024, applies Keras ResNet preprocessing, and batches/prefetches without caching the entire image corpus.

Dataset preparation reports image counts and unreadable images. Exact duplicates are reported using streaming SHA-256; it is not perceptual deduplication. External evaluation rejects exact duplicate content and path overlap with the actual persisted training/validation set. This check is an aid, not proof of provenance or independence.

## Models and training

The model constructors are `tf.keras.applications.ResNet50` and `tf.keras.applications.ResNet152`, both with `include_top=False` and ImageNet weights by default. Each receives global average pooling, a 512-unit ReLU dense layer, then four softmax outputs. Both use `tf.keras.applications.resnet.preprocess_input`, appropriate to these Keras v1 ResNet applications.

The default model config leaves all backbone layers trainable. This best reflects the paper’s description of fine-tuning, but is an implementation assumption: the accessible methodology does not specify frozen layers, unfreezing schedule, or BatchNorm policy. Frozen transfer learning and partial unfreezing are configurable. No early stopping, augmentation, class weighting, or scheduler is silently added.

Adam, 0.001 learning rate, batch size 32, 50 epochs, and sparse categorical cross-entropy are the default. Best checkpoint selection monitors validation accuracy; the final-epoch model is saved separately. The complete history and effective configuration are recorded. GPU acceleration is used when available; the recorded runtime lists Python, TensorFlow, platform, and detected devices.

## Evaluation

Validation metrics are kept distinct from independent-test metrics. The validation evaluator reuses the saved split rather than recomputing it. External test data can be evaluated with exactly 100 images per class using `--require-100-per-class`, and the result file records whether it is validation or independent evaluation. Reported metrics are accuracy, class precision, recall, F1, per-class accuracy, macro/weighted F1, support, and confusion matrix.

The publication’s custom hardware-captured images are not present in this repository. TrashNet-only scores are a partial reproduction and are not described as replication of the published hybrid-data experiment. The paper’s indexed abstract figures are recorded in `results/published_results.json` only with the known provenance and unknown architecture attribution.

## Smoke test vs research run

`--max-samples-per-class`, reduced resolution, or fewer epochs are for validating code paths only. Such outputs are not full experiments and must not be compared as if they used the paper’s protocol. A paper-setting run uses no subset limit, image size 768 × 1024 (height × width), 50 epochs, batch size 32, and learning rate 0.001.
