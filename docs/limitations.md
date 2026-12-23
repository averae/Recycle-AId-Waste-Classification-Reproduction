# Limitations and responsible interpretation

- **Unavailable hybrid-data component:** the paper includes custom images captured with physical hardware. They are not included or publicly available in this repository. No synthetic substitutes are created.
- **Partial dataset reproduction:** the default experiment uses only public TrashNet images in four classes. Its class counts and visual domain differ from the paper’s 2,095-image hybrid data.
- **Independent test data:** no paper test images are provided. The 100-per-class mode validates user-supplied data counts and checks exact content/path leakage but cannot verify that images are genuinely independent or collected under the same protocol.
- **Published metrics:** only abstract figures visible in the indexed record are transcribed. Full architecture-specific results and overall accuracy are marked unavailable rather than inferred.
- **Training specification:** backbone trainability is not fully described in the accessible paper methods. Full fine-tuning is the default assumption, with frozen/partial fine-tuning configurable.
- **Resource requirements:** 1024 × 768 input images and ResNet-152 can require substantial memory and time. Smaller images, batch sizes, or smoke subsets change the experimental conditions and must be disclosed.
- **Duplicate detection:** SHA-256 detects byte-identical copies only; it does not identify resized, cropped, or visually similar duplicates.
- **Reproducibility:** fixed seeds and deterministic-op requests improve repeatability but do not guarantee bitwise identity across hardware, drivers, and TensorFlow builds.
- **No results are bundled:** model weights and experiment outputs are generated only after user-run experiments.

## Attribution and ethical use

Credit the original paper authors and TrashNet provider in all reports. Follow the dataset’s current terms. Do not claim authorship of the paper’s research, represent this educational code as the original implementation, or describe validation measurements as independent-test or published results.
