# Comparison with the published paper

**Paper:** M. Melendez-Villadiego et al., “Recycle AId: Training an Artificial Intelligence Model Based on Computer Vision for Solid Waste Classification,” *IEEE Access*, vol. 14, 2026, DOI [10.1109/ACCESS.2026.3662988](https://doi.org/10.1109/ACCESS.2026.3662988).

## What is and is not compared

The paper’s abstract indexed by IEEE Xplore reports precision values of 87.1% for metal, 70.2% for paper, 76.3% for plastic, and 70.2% for cardboard. Those values are preserved verbatim in `results/published_results.json`. The indexed abstract excerpt available during this implementation does not tie those values to a specific ResNet architecture. They are therefore labeled as the published proposed-model figures, not assigned to ResNet-50 or ResNet-152.

| Metric | Published paper excerpt | ResNet-50 (this project) | ResNet-152 (this project) |
|---|---:|---:|---:|
| Metal precision | 87.1% | Not yet run | Not yet run |
| Paper precision | 70.2% | Not yet run | Not yet run |
| Plastic precision | 76.3% | Not yet run | Not yet run |
| Cardboard precision | 70.2% | Not yet run | Not yet run |
| Overall accuracy | Not verified from accessible excerpt | Not yet run | Not yet run |
| Macro/weighted F1 | Not verified from accessible excerpt | Not yet run | Not yet run |
| Architecture-specific metrics | Not verified from accessible excerpt | Not yet run | Not yet run |
| Independent evaluation images | Paper describes 100 images per class | Not available | Not available |

“Not yet run” means there is no corresponding output artifact. It is not a zero score. A validation result produced locally is reported as validation and is not directly compared to the paper’s independent test result.

## Reproduction differences

The paper uses a 2,095-image hybrid set containing physical-enclosure images. This project’s default data source is the public four-class TrashNet subset. That changes dataset composition and domain distribution. Differences may also arise from image resizing/interpolation and normalization details, random initialization and split, fine-tuning policy, hardware/runtime nondeterminism, and the availability of the original independent test images.

The TrashNet-only run is consequently a partial reproduction of the software methodology, not a reconstruction of the paper’s complete experiment. Original custom images are not generated or inferred.
