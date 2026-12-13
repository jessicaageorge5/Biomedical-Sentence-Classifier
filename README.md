# Biomedical Sentence Classifier
We trained a Transformer encoder from scratch to classify individual sentences in randomized controlled trial (RCT) abstracts into five sections: background, objective, methods, results, and conclusions. We adapted the course project originally focused on generative language modeling to sentence classification using the PubMed 200k RCT dataset.

# Dataset

This project uses the PubMed 20k RCT and PubMed 200k RCT datasets developed by Dernoncourt and Lee (2017).

The datasets are publicly available through the original repository:
https://github.com/Franck-Dernoncourt/pubmed-rct

PubMed 20k was used for preliminary experiments, while PubMed 200k was used for the final model capacity and distributed training experiments. We retained the original training, validation, and test splits.

After downloading and extracting the datasets, organize the files as follows:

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

The datasets are not included in this repository to avoid duplicating publicly available resources.

# Repository Structure

```text
pubmed-rct-transformer/
├── README.md
├── requirements.txt
│
├── scripts/
│   ├── PubMedRCT_Transformer.py
│   ├── PubMedRCT_Transformer_DDP.py
│   └── error_analysis.py
│
├── jobs/
│   ├── model_scaling/
│   └── gpu_scaling/
│
├── results/
│   ├── model_scaling/
│   │   └── pubmed200k_5epoch_results/
│   ├── gpu_scaling/
│   │   ├── benchmark_4000_results/
│   │   └── benchmark_analysis/
│   └── error_analysis/
│       ├── five_epoch_error_analysis/
│       ├── section_presence_analysis/
│       └── label_distribution_analysis/
│
├── analysis/
│
├── figures/
│   ├── transformer_architecture.png
│   ├── learning_curves.png
│   ├── class_specific_recall.png
│   ├── confusion_matrix.png
│   └── gpu_throughput.png
│
├── logs/
│   ├── model_scaling/
│   └── gpu_scaling/
│
└── report/
    ├── final_report.pdf
    ├── final_presentation.pptx
    └── latex/
```
