# Same Images, Different Answers:
## Understanding and Improving VLM Reliability at Inference Time

**Fabliha Afaf Sarwar**  
Department of Computer Science  
University of Wyoming, USA

Research project | December 2026

## Overview

This project investigates the reliability of vision-language
models (VLMs) through comparative cross-view geographic
verification.

Given a ground-level panorama and two aerial candidate
images, the model must identify the aerial image
corresponding to the same geographic location.

Beyond classification accuracy, this study investigates
geographic generalization, prediction consistency,
uncertainty estimation, calibration, adaptation-induced
failures, and compute-aware inference-time verification.

## Research Contributions

### 1. Cross-Domain VLM Reliability Assessment

A controlled geographic verification benchmark constructed
from CV-Cities evaluates two VLM families across Sydney,
Singapore, and Cape Town.

### 2. Adaptation-Induced Robustness and Failures

Parameter-efficient fine-tuning improves accuracy,
calibration, and physical candidate-selection consistency.

However, adaptation also introduces errors on previously
correct examples, accounting for approximately half of
the remaining failures.

### 3. Perturbation-Aware Reliability Screening

A training-free uncertainty estimator combines predictive
confidence with candidate-order instability.

The combined score is:

    U_conf = 1 - max(p_A, p_B)

    U_order = abs(p_A_original - p_B_swapped)

    U_combined = (2 * U_conf + U_order) / 2

The objective is to identify potentially unreliable
predictions without modifying model parameters.

### 4. Compute-Aware Selective Verification

A confidence-guided inference policy selectively invokes
additional predictions when the primary model has
confidence below a validation-selected threshold.

The primary model is fine-tuned Qwen. Flagged examples
receive three additional inference passes using candidate
swapping and a complementary fine-tuned Gemma model.

The uncertainty estimator and selective verification
policy are evaluated separately in the present study.

## Models

| Model | Base parameters | Trainable parameters |
|---|---:|---:|
| Qwen3-VL-4B-Instruct | 4.438B | 33.03M |
| Gemma-3-4B-IT | 4.300B | 29.80M |

Both models use Low-Rank Adaptation (LoRA).

- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Optimizer: AdamW
- Learning rate: 1e-4
- Weight decay: 0.01
- Training epochs: 2
- Effective batch size: 8
- Optimizer updates per model: 500
- Random seed: 42
- Precision: BF16
- Hardware: NVIDIA H100 80 GB

The vision encoders, multimodal projectors, and original
model parameters remain frozen.

## Dataset

Source dataset:
[CV-Cities](https://huggingface.co/datasets/gaoshuang98/CV-Cities)

The study uses 20,090 source ground-satellite pairs
from three cities to construct 3,665 comparative
verification examples.

| Split | Examples |
|---|---:|
| Sydney training | 2,000 |
| Sydney validation | 208 |
| Sydney test | 457 |
| Singapore test | 500 |
| Cape Town test | 500 |
| Total | 3,665 |

Singapore and Cape Town are not used during
task-specific training.

Candidate labels are balanced or nearly balanced
within each partition.

Negative candidates are divided into nearby
(500 to less than 2,500 m) and distant
(at least 2,500 m) geographic locations.

Geographic coordinates are not provided to the VLMs.

## Main Results

### Geographic Verification Accuracy (%)

| Checkpoint | Sydney | Singapore | Cape Town | Pooled |
|---|---:|---:|---:|---:|
| Qwen pretrained | 92.56 | 88.80 | 90.40 | 90.53 |
| Qwen fine-tuned | 98.03 | 94.00 | 95.20 | 95.68 |
| Gemma pretrained | 83.81 | 75.60 | 78.00 | 79.00 |
| Gemma fine-tuned | 96.72 | 92.00 | 94.20 | 94.23 |

### Candidate-Order Robustness

| Checkpoint | Consistency (%) | Physical candidate flips |
|---|---:|---:|
| Qwen pretrained | 88.06 | 174 |
| Qwen fine-tuned | 97.74 | 33 |
| Gemma pretrained | 64.17 | 522 |
| Gemma fine-tuned | 94.65 | 78 |

Fine-tuning reduces order sensitivity without an
explicit candidate-order consistency objective.

### Adaptation-Induced Prediction Transitions

| Model | Preserved correct | Corrected | Introduced errors | Persistent errors |
|---|---:|---:|---:|---:|
| Qwen | 1,288 | 106 | 31 | 32 |
| Gemma | 1,109 | 264 | 42 | 42 |

### Combined Uncertainty Estimation

Lower area under the risk-coverage curve (AURC)
indicates better ranking of unreliable predictions.

| Checkpoint | Confidence AURC | Order AURC | Combined AURC |
|---|---:|---:|---:|
| Qwen pretrained | 0.019909 | 0.025474 | 0.015556 |
| Qwen fine-tuned | 0.003725 | 0.003673 | 0.003597 |
| Gemma pretrained | 0.078230 | 0.061927 | 0.051142 |
| Gemma fine-tuned | 0.008416 | 0.012633 | 0.007411 |

The combined estimator reduces pooled AURC relative
to confidence alone by 3.44% to 34.63%.

Four of eight paired comparisons support improvements
after Bonferroni correction. Improvements are not
uniform across individual geographic domains.

### Selective Verification

| Policy | Accuracy (%) | ECE | Mean passes | Estimated latency (ms) |
|---|---:|---:|---:|---:|
| Qwen FT original | 95.68 | 0.0321 | 1.0000 | 143.63 |
| Adapted symmetric fusion | 96.29 | 0.0138 | 4.0000 | 684.81 |
| Selected adaptive fusion | 96.36 | 0.0169 | 1.2739 | 192.89 |

The validation-selected policy uses a confidence
threshold of 0.99.

On the held-out population:

- 133 of 1,457 examples trigger additional verification.
- 18 original errors are corrected.
- 8 new errors are introduced.
- Net improvement: 10 correct predictions.
- Estimated latency reduction relative to unconditional
  four-pass fusion: 71.83%.

Latency is calculated from measured individual
inference-pass timings. These measurements do not
represent end-to-end deployment latency.

## Experimental Pipeline

The research workflow includes:

1. Dataset acquisition and geographic partitioning.
2. Comparative triplet and manifest construction.
3. Pretrained model evaluation.
4. Parameter-efficient supervised fine-tuning.
5. Held-out and cross-city evaluation.
6. Paired prediction-transition analysis.
7. Cross-checkpoint failure-overlap analysis.
8. Qualitative failure inspection.
9. Candidate-order perturbation and symmetrization.
10. Confidence-guided selective verification.
11. Risk-coverage and calibration analysis.
12. Spatial and ordinary bootstrap analysis.
13. Combined uncertainty statistical validation.
14. Reproducibility auditing.

Numbered Python scripts preserve the experimental
workflow. The paper_figures directory contains
analytical figures, and research_records/audit
contains the completed reproducibility audit.

## Software Environment

The original experiments were performed on the
University of Wyoming MedicineBow HPC system.

Core environment:

- Python 3.11
- PyTorch 2.11.0
- CUDA runtime 12.8
- torchvision 0.26.0
- Transformers 4.57.3
- PEFT 0.17.1
- NumPy
- pandas
- scikit-learn
- Matplotlib

Consult the environment requirements and individual
experiment configurations for the complete setup.

## Reproducibility

The completed post-experimental audit reports:

    Total checks: 391
    Failed checks: 0
    Status: PASS

The audit verifies:

- Dataset sizes and label distributions.
- Ground-truth candidate correspondence.
- Image-file availability.
- Geographic negative-distance calculations.
- Example ID, recorded physical location, and exact
  image-path disjointness across partitions.
- Row-level prediction alignment.
- Consistency of cached model probabilities.
- Reproduction of selected accuracy counts.
- Historical confidence-metric calculations.

Minor AUROC and average-precision discrepancies
between earlier and later analyses were traced to
numerical probability representations and
differences in uncertainty-score ties.

The final risk-coverage analysis uses the standardized
float64 reconstructed-confidence convention.

Historical outputs are preserved for transparency.

### Running the audit

After configuring the original dataset, model-output
directories, and Python environment, set CVGL_ROOT
to the project data directory and execute the
following from the VLM experiment directory:

    python audit_vlm_record.py

The audit uses existing experimental records and
does not require GPU inference.

### Manuscript Figures

The existing analytical figures include:

- Risk-coverage curves.
- Reliability and calibration diagrams.
- Geographic candidate-order robustness.
- Accuracy-computation trade-off.
- Instability distributions.
- Adaptation effects.
- Confidence-guided selective verification.

The manuscript figure-generation script can be run
from the VLM experiment directory:

    python make_manuscript_figures.py

## Limitations

This study evaluates binary comparative geographic
verification, not full-gallery geographic retrieval.

The experiments use two model families, one source
dataset, three cities, and one training seed per
architecture.

Partition auditing does not rule out perceptual
duplicates or foundation-model pretraining exposure.

The combined uncertainty estimator is retrospective.
Confidence and order stability can both miss confident,
stable errors.

Additional verification can correct errors but can
also introduce new failures.

Independent dataset evaluation, broader architectural
generalization, matched-compute comparisons, and an
integrated reliability-aware inference framework remain
future research directions.

## Data and Model Access

Raw datasets, foundation-model checkpoints, large
training artifacts, and authentication credentials
are excluded from this repository.

Obtain the original datasets and models from their
respective providers, subject to their distribution
and usage terms.

Full end-to-end reproduction requires these external
assets and the corresponding experimental environment.

## Author

Fabliha Afaf Sarwar  
Department of Computer Science  
University of Wyoming

## Acknowledgments

Computational experiments were conducted using the
University of Wyoming Advanced Research Computing
Center (ARCC) MedicineBow HPC system.

## Research Status

Research manuscript and course-project implementation.
This repository does not imply acceptance or
publication at a peer-reviewed conference.

