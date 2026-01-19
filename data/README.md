# Data Preparation

This directory stores the datasets used for pre-training and fine-tuning MolDBG.

## Directory Structure

```text
data/
├── pretrain/           # BindingDB dataset (Stage 1)
│   ├── train.json
│   └── valid.json
└── fintune/            # BioLip-BS dataset (Stage 2)
    ├── train.json
    └── valid.json
```

Data Format
## 1. BindingDB (Pre-training)
The json files in `pretrain/` should contain the following columns:

1. `SMILES`: The SMILES string of the ligand.
2. `Protein`: The amino acid sequence of the target protein.
3. `Affinity`: The affinity value (pK_d or pIC50).

## 2. BioLip-BS (Fine-tuning)
The json files in `fintune/` require additional binding site labels:

1. `SMILES`: Ligand SMILES.
2. `Protein`: Protein sequence.
3. `Affinity`: Affinity value.
4. `Binding Sites Label`: Binary sequence string (0/1) indicating binding sites, using list to save label, like [10,12,15,16,1].

## Download Sources
- `BindingDB`: https://www.bindingdb.org/ download `BindingDB_All_202509_tsv.zip` file
- `BioLip`: https://yanglab.qd.sdu.edu.cn/Q-BioLiP/ download `redund_rec.tar`, `Q-BioLiP_relevant.csv` and `ligand.json` file

## Note: 
1. Please run the preprocessing scripts in ./fintune/biolip.ipynb and ./fintune/biolip.ipynb to clean and format the raw data.
2. Please run the data split scripts in ./data_fold_split.ipynb to create 5-fold fintune dataset and 1-fold pretrain dataset 
3. If you want using our processed dataset, please download the `data.tar.gz` (https://huggingface.co/luog93/MolDBG/upload/main/data.tar.gz)