# Biomedical Sentence Classifier

**TAC 450 Final Project | Fall 2026**

Jessica George, Yinqiao Wang, and Yifan Zhang

## Project Overview

This project investigates model capacity, predictive performance,
and computational scalability of an encoder-only Transformer
for biomedical sentence classification.

The model was implemented in PyTorch and trained from scratch
to classify individual sentences from randomized controlled
trial (RCT) abstracts into five rhetorical categories:

- BACKGROUND
- OBJECTIVE
- METHODS
- RESULTS
- CONCLUSIONS

## Objectives

- Implement an encoder-only Transformer for supervised
  biomedical sentence classification.
- Investigate the effect of increasing Transformer width
  and depth on classification performance.
- Evaluate GPU scaling using Distributed Data Parallel (DDP).
- Examine class-specific performance and misclassification
  patterns.

## Dataset

We used the PubMed 20k RCT and PubMed 200k RCT datasets
developed by Dernoncourt and Lee (2017).

[Original PubMed RCT dataset repository](https://github.com/Franck-Dernoncourt/pubmed-rct)

PubMed 20k was used for preliminary experiments, while
PubMed 200k was used for the final model capacity and
distributed training experiments.

We retained the original training, validation, and test splits.
Sentences were tokenized using GPT-2 byte-pair encoding (BPE),
truncated to a maximum of 512 tokens, and dynamically padded
within each batch.

### PubMed 200k Dataset Characteristics

| Split | Abstracts | Sentences | Non-padding tokens |
|---|---:|---:|---:|
| Training | 190,654 | 2,211,861 | 74,319,899 |
| Validation | 2,500 | 28,932 | 977,656 |
| Test | 2,500 | 29,493 | 981,176 |

The datasets are not included in this repository.
After downloading and extracting the datasets, organize
them locally as follows:

```text
data/
├── PubMed_20k_RCT/
│   ├── train.txt
│   ├── dev.txt
│   └── test.txt
└── PubMed_200k_RCT/
    ├── train.txt
    ├── dev.txt
    └── test.txt
```

## Repository Structure

```text
Biomedical-Sentence-Classifier/
├── README.md
├── requirements.txt
│
├── scripts/
│   ├── PubMedRCT_Transformer.py
│   ├── PubMedRCT_Transformer_DDP.py
│   ├── benchmark_ddp.py
│   └── error_analysis.py
│
├── jobs/
│   ├── preliminary/
│   │   ├── rct_20k_baseline_scaled.job
│   │   ├── rct200k_1gpu_ddp.job
│   │   ├── rct200k_2gpu_ddp.job
│   │   └── pubmed200k_baseline_3epoch.job
│   ├── model_scaling.job
│   └── gpu_scaling.job
│
├── results/
│   ├── preliminary/
│   │   ├── rct20k_results_baseline/
│   │   ├── rct20k_results_scaled/
│   │   ├── results_1gpu_200k_ddp/
│   │   └── results_2gpu_200k_ddp/
│   │
│   ├── model_scaling/
│   │   └── pubmed200k_5epoch_results/
│   │       ├── 2_gpu_baseline/
│   │       └── 2_gpu_scaled/
│   │
│   ├── gpu_scaling/
│   │   └── benchmark_4000_results/
│   │
│   └── error_analysis/
│       ├── five_epoch_error_analysis/
│       │   ├── predictions/
│       │   └── section_presence_analysis/
│       └── label_distribution_analysis/
│
├── analysis/
│   ├── dataset_summary.ipynb
│   ├── preliminary_analysis.ipynb
│   ├── final_model_analysis.ipynb
│   ├── benchmark_analysis.ipynb
│   └── section_presence_analysis.ipynb
│
├── figures/
│   ├── preliminary/
│   │   ├── pubmed20k_accuracy.pdf
│   │   ├── pubmed20k_class_f1.pdf
│   │   ├── pubmed20k_loss.pdf
│   │   ├── pubmed200k_confusion.pdf
│   │   ├── pubmed200k_loss.pdf
│   │   └── pubmed200k_throughput.pdf
│   │
│   └── final/
│       ├── transformer_architecture.png
│       ├── learning_curves.png
│       ├── class_specific_recall.png
│       ├── confusion_matrix.png
│       └── gpu_throughput.png
│
└── report/
    ├── final_report.pdf
    ├── final_presentation.pptx
    └── latex/
```

## Model Implementation

| Script | Description |
|---|---|
| `PubMedRCT_Transformer.py` | Original Transformer sentence classifier used for preliminary PubMed 20k experiments. |
| `PubMedRCT_Transformer_DDP.py` | Single-GPU and distributed training implementation used for PubMed 200k experiments. |
| `benchmark_ddp.py` | Extended benchmarking implementation recording cumulative token counts and elapsed time at selected training steps. |
| `error_analysis.py` | Post-training inference, class probabilities, and extraction of misclassified sentences. |

### Transformer Architecture

The encoder-only Transformer consists of:

- Learned token and positional embeddings.
- Bidirectional multi-head self-attention.
- Pre-normalization Transformer blocks.
- Residual connections.
- Feedforward networks with a hidden dimension four times
  the embedding dimension and ReLU activation.
- Final layer normalization and masked mean pooling.
- Linear classification head with five output logits.

The model was trained end-to-end from scratch using
multiclass cross-entropy loss and AdamW optimization.

![Transformer Architecture](figures/final/transformer_architecture.png)

## Experimental Design

### Preliminary Experiments

Preliminary experiments supported the final project
presentation and included:

- Baseline and scaled Transformer models trained on
  PubMed 20k for five epochs.
- A 300-step single-GPU throughput benchmark on PubMed 200k.
- Three epochs of two-GPU DDP training on PubMed 200k.

### Final Model Capacity Experiment

Both architectures were trained from scratch on PubMed 200k
for five epochs using two NVIDIA Tesla V100 GPUs on one
compute node.

| Hyperparameter | Baseline | Scaled |
|---|---:|---:|
| Embedding dimension | 128 | 256 |
| Transformer blocks | 4 | 8 |
| Attention heads | 4 | 4 |
| FFN hidden dimension | 512 | 1,024 |
| Trainable parameters | 7,291,013 | 19,310,853 |
| Per-GPU batch size | 32 | 32 |
| Global batch size | 64 | 64 |
| Maximum sequence length | 512 | 512 |
| Learning rate | 0.0005 | 0.0005 |
| Dropout | 0 | 0 |
| Epochs | 5 | 5 |
| Random seed | 42 | 42 |

The experiment focused on architectural scaling rather
than systematic hyperparameter optimization. Transformer
width and depth were doubled while other training
hyperparameters were held constant.

The best checkpoint for each architecture was selected
based on minimum validation loss and subsequently
evaluated on the held-out test set.

### Final GPU Scaling Experiment

The scaled Transformer was benchmarked using one and two
NVIDIA Tesla V100 GPUs on a single compute node.

- 4,000 matched training steps per benchmark.
- Three repetitions per GPU configuration.
- Fixed per-GPU batch size of 32 sentences.
- First 10 training steps excluded from throughput measurements.
- Aggregate throughput measured in non-padding tokens per second.
- Sensitivity analyses for benchmark duration and warm-up length.

DDP distributed training examples across GPUs using
DistributedSampler, with NCCL collective communication
used to synchronize gradients across model replicas.

## Key Results

### Preliminary Results

| Metric | Result |
|---|---:|
| PubMed 20k baseline test accuracy | 81.98% |
| PubMed 20k scaled test accuracy | 81.21% |
| PubMed 200k scaled test accuracy | 85.91% |
| PubMed 200k scaled macro-F1 | 80.13% |
| Single-GPU throughput | 20,020 tokens/sec |
| Two-GPU throughput | 31,007 tokens/sec |
| Speedup | 1.55x |
| Parallel efficiency | 77.4% |

The preliminary results motivated additional experiments
using matched training configurations and repeated
throughput benchmarks.

### Final Model Capacity Results

| Metric | Baseline | Scaled |
|---|---:|---:|
| Test accuracy (%) | 86.67 | 86.35 |
| Macro-F1 (%) | 80.99 | 80.58 |
| Weighted F1 (%) | 86.55 | 86.20 |
| Test loss | 0.3680 | 0.3745 |
| Best validation loss | 0.3514 | 0.3564 |
| Mean training tokens/sec | 71,216 | 35,114 |
| Training corpus tokens per parameter | 10.19 | 3.85 |

Increasing model capacity did not improve classification
performance under the tested training configuration.
The baseline model also achieved approximately twice
the training throughput of the scaled model.

Both models demonstrated decreasing validation loss
throughout the five training epochs, providing no clear
evidence of overfitting within the observed training window.

![Learning Curves](figures/final/learning_curves.png)

### Final GPU Scaling Results

| Metric | Result |
|---|---:|
| Single-GPU throughput | 20,844 tokens/sec |
| Two-GPU throughput | 35,286 tokens/sec |
| Speedup | 1.69x |
| Parallel efficiency | 84.64% |

Speedup was calculated as the ratio of mean aggregate
two-GPU throughput to mean single-GPU throughput.

Parallel efficiency was calculated by dividing the
observed speedup by the number of GPUs and multiplying
by 100.

DDP improved aggregate training throughput, although
scaling was sublinear.

![GPU Throughput](figures/final/gpu_throughput.png)

### Classification Error Analysis

METHODS and RESULTS were comparatively well classified,
while BACKGROUND and OBJECTIVE remained challenging.

![Class-Specific Recall](figures/final/class_specific_recall.png)

![Confusion Matrix](figures/final/confusion_matrix.png)

Misclassification between BACKGROUND and OBJECTIVE was
more frequent when the corresponding other section was
absent from the same abstract.

| Misclassification | Section absent | Section present |
|---|---:|---:|
| BACKGROUND to OBJECTIVE | 17.48% | 2.10% |
| OBJECTIVE to BACKGROUND | 26.92% | 12.41% |

These findings motivate future investigation of
abstract-level contextual information.

## Reproducing the Analyses

The `analysis/` directory contains Jupyter notebooks
reconstructed from the saved experimental results to
reproduce the numerical analyses and visualizations
presented in the final presentation and report.

| Notebook | Description |
|---|---|
| `dataset_summary.ipynb` | Dataset characteristics, token counts, label distributions, and token-to-parameter ratios. |
| `preliminary_analysis.ipynb` | Preliminary model comparisons and presentation figures. |
| `final_model_analysis.ipynb` | Final model comparison, learning curves, class-specific recall, and confusion matrix. |
| `benchmark_analysis.ipynb` | Throughput, speedup, parallel efficiency, benchmark-duration sensitivity, and warm-up sensitivity. |
| `section_presence_analysis.ipynb` | Misclassified sentence examples and classification difficulty by section availability. |

The notebooks can be executed using the saved CSV files
without retraining the models or requesting GPU resources.

Recalculating dataset token counts requires downloading
the original datasets. Regenerating figures may produce
minor stylistic differences from the original figures.

## Computing Environment

Experiments were conducted on the University of Southern
California Center for Advanced Research Computing (CARC)
Discovery cluster using:

- Python
- PyTorch
- CUDA
- NVIDIA Tesla V100 GPUs
- SLURM
- NCCL for distributed gradient synchronization
- OpenAI tiktoken for GPT-2 BPE tokenization

### Installation

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

GPU training requires a compatible PyTorch and CUDA
installation.

### Running the SLURM Jobs

Run the job submission commands from the repository root.
Update the SLURM account, partition, and Conda environment
settings as appropriate for your computing environment.

Create the local log directories before submitting jobs:

```bash
mkdir -p logs/{preliminary,model_scaling,gpu_scaling}
```

#### Preliminary Experiments

```bash
sbatch jobs/preliminary/rct_20k_baseline_scaled.job
sbatch jobs/preliminary/rct200k_1gpu_ddp.job
sbatch jobs/preliminary/rct200k_2gpu_ddp.job
```

#### Final Model Capacity Experiment

```bash
sbatch jobs/model_scaling.job
```

#### Final GPU Scaling Experiment

```bash
sbatch --ntasks=1 --gres=gpu:v100:1 jobs/gpu_scaling.job
sbatch --ntasks=2 --gres=gpu:v100:2 jobs/gpu_scaling.job
```

Each GPU benchmark submission runs three repetitions
through a SLURM job array.

### Repository Exclusions

Raw datasets, trained model checkpoints, SLURM logs,
virtual environments, and cache files are not included
in this repository.

Saved experimental results are provided for downstream
analysis. Running post-training inference requires
a trained model checkpoint.

## Limitations and Future Work

- Incorporate neighboring sentences and abstract-level context.
- Investigate architecture-specific hyperparameter optimization.
- Evaluate model width and depth independently.
- Repeat training experiments across additional random seeds.
- Investigate class-weighted loss or resampling.
- Evaluate distributed training across additional GPUs
  and compute nodes.

## Conclusion

Increasing Transformer width and depth did not improve
predictive performance under the tested training configuration.
The smaller baseline model achieved slightly better
classification performance and substantially higher
training throughput.

Distributed training provided a measurable computational
benefit, achieving a 1.69-fold throughput improvement
and 84.64% parallel efficiency across two GPUs.

These findings highlight the importance of evaluating
model capacity, generalization, and computational
scalability separately.

## Project Materials

- [Final Report](report/final_report.pdf)
- [Final Presentation](report/final_presentation.pptx)

## References

1. Dernoncourt, F., & Lee, J. Y. (2017).
   PubMed 200k RCT: a Dataset for Sequential Sentence
   Classification in Medical Abstracts.
   https://aclanthology.org/I17-2052/

2. Vaswani, A., et al. (2017).
   Attention Is All You Need.
   Advances in Neural Information Processing Systems, 30.
   https://arxiv.org/abs/1706.03762

3. Jin, D., & Szolovits, P. (2018).
   Hierarchical Neural Networks for Sequential Sentence
   Classification in Medical Scientific Abstracts.
   https://aclanthology.org/D18-1349/