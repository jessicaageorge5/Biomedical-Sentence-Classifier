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

# Directory Structure

```text
pubmed-rct-transformer/
├── README.md
├── requirements.txt
│
├── scripts/
│   ├── PubMedRCT_Transformer.py
│   └── PubMedRCT_Transformer_DDP.py
│
├── jobs/
│   ├── preliminary/
│   ├── model_scaling/
│   └── gpu_scaling/
│
├── results/
│   ├── preliminary/
│   │   ├── baseline_20k/
│   │   └── scaled_20k/
│   ├── model_scaling/
│   │   ├── baseline_200k/
│   │   └── scaled_200k/
│   └── gpu_scaling/
│       ├── 1gpu/
│       └── 2gpu/
│
├── analysis/
├── figures/
├── logs/
│
└── report/
    ├── final_report.pdf
    ├── final_presentation.pptx
    └── latex/
```
