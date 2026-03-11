# MolDBG

<div align="center">

<!-- <img src="md_image/model.png" width="100%" alt="MolDBG Architecture"> -->

<!-- [![Paper](https://img.shields.io/badge/Paper-Nature_Comms-green)](https://doi.org/your_paper_doi_here) -->
<!-- [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/release/python-380/)
[![Pytorch Lightning](https://img.shields.io/badge/pytorch-lightning-red.svg)](https://www.pytorchlightning.ai/) -->

**MolDBG: A site-aware representation learning framework for unified molecular interaction modeling and generative design**

[**Abstract**](#🧬-abstract) | [**Architecture**](#🧠-model-architecture) | [**Project**](#📂-project-structure) | [**Installation**](#🛠️-installation) | [**Usage**](#🚀-usage) | [**Results**](#📊-evaluation-results) | [**Citation**](#📜-citation)

</div>

---

## 🧬 Abstract

Current AI-driven drug discovery models are either designed for predictive screening or generative design, and typically treat proteins as holistic, static entities. This protein-aware strategy ignores the spatial specificity of molecular interactions, frequently leading to binding-site mismatches, high false-positive rates, and failure to generalize to proteins lacking 3D structures. Furthermore, the dynamic proteome remains a formidable frontier that current AI methods struggle to navigate, such as intrinsically disordered proteins (IDPs) and cryptic pockets.

**MolDBG** is a unified multi-scenario framework that integrates:
1.  **Mol**ecular **D**rug-target affinity prediction.
2.  **B**inding site identification (without relying on 3D structures).
3.  Conditional molecular **G**eneration.

We propose MolDBG, a unified site-aware deep learning framework that harmonizes drug-target affinity prediction, binding site identification, and conditional molecular generation within a single synergized architecture. The core of our work is using a site-aware learning strategy that explicitly learns to identify interaction regions before constructing the representation space for multiple tasks. It simulates the rational logic of the medicinal chemist in locating the interaction pocket before drug evaluation and design.

## 🧠 Model Architecture

The **MolDBG** framework comprises a **Latent Sites Query Module (LSQM)** and multiple task-specific decoders:
* **Protein Encoder:** ESM-2 (frozen) for residue-level representations.
* **Molecule Encoder:** MolFormer (frozen) for SMILES token representations.
* **Decoders:**
    * **BS-Decoder:** For binding site identification.
    * **DTA-Decoder:** Mixture-of-Experts (MoE) for robust affinity prediction.
    * **Mol-Decoder:** Autoregressive Transformer for conditional generation.

## 📂 Project Structure

```text
MolDBG/
├── config/                 # Configuration files (YAML)
├── data/                   # Data storage (BindingDB, BioLip-BS)
├── pretrain_ckpt/          # Pre-trained checkpoints (ESM-2, MolFormer,MolDBG)
├── taming/                 # Core model source code
│   ├── models/             # Trainer lightning modules
│   ├── modules/            # Sub-modules (LSQM, Decoders, MoE)
│   ├── losses/             # Loss functions
│   └── data/               # Data loaders
├── demo_ipynb/             # Jupyter notebooks for tutorials
├── main_pretrain.py        # Entry point for Stage 1: Pre-training
├── main_fintune.py         # Entry point for Stage 2: Fine-tuning
└── run.sh                  # Shell script for batch execution
```


## 🛠️ Installation
### 1. Clone the repository:
### git clone [https://github.com/CSUBioGroup/MolDBG.git](https://github.com/CSUBioGroup/MolDBG.git)

### 2. Clone the repository:
```
conda create -n moldbg python=3.8
conda activate moldbg
```

### 3. Install dependencies:
```
pip install torch==1.12.0
pip install torchmetrics==0.11.4
pip install pytorch-lightning==1.6.0
pip install omegaconf==2.0.6
pip install transformers==4.35.2
pip install fairseq==0.12.2
pip install einops==0.8.1
pip install torchmetrics==0.11.4
pip install wandb==0.17.8
pip install pudb
```


## 🚀 Usage
MolDBG follows a Two-Stage Training Strategy.

### 1. Pre-training (Stage 1)
Pre-training on the BindingDB dataset to learn general drug-target interaction fields.
```
python main_pretrain.py --gpu_nodes 1 --base config/pretrain.yaml -t True --gpus 0,1,2,3,4,5,6,7 --save-dir ./logs
```

### 2. Fine-tuning (Stage 2)
Fine-tuning on the BioLip-BS dataset with the Binding Site Decoder enabled.
```
# Ensure the checkpoint from Stage 1 is configured in fintune.yaml

python main_fintune.py --gpu_nodes 1 --base config/fintune.yaml -t True --gpus 0,1,2,3,4,5,6,7 --save-dir ./logs
```

### 3. Inference & Demos
We provide Jupyter notebooks in `ipynb_demo/` for three main scenarios:
- Affinity Prediction: `ipynb_demo/dta_prediction/DTA&BS_prediction.ipynb`
- Target-Aware Molecular Design: `ipynb_demo/mol_generation/randomGen_byMolDBG.ipynb`
- Molecular generation with affinity: `ipynb_demo/mol_generation/HighGen_byMolDBG.ipynb` or `HighGen_byMolDBG.ipynb`
- Binding Site prediction: `ipynb_demo/bs_prediction/DTA&BS_prediction.ipynb`
- Binding sites prediction (Disordered protein ): `ipynb_demo/bs_prediction/expert_IDP.ipynb`
- Binding sites prediction (Cryptic Pockets protein): `ipynb_demo/bs_prediction/expert_CCP.ipynb`


<!-- ## 📊 Evaluation Results
### MolDBG achieves state-of-the-art results on multiple benchmarks.
<img src="md_image/result.png" width="100%" alt="MolDBG Result"> -->

## 📜 Citation
### If you find MolDBG useful for your research, please cite our paper:
```
@article{MolDBG2026,
  title={MolDBG: A site-aware representation learning framework for unified molecular interaction modeling and generative design},
  journal={(Submitted)}, 
  year={2026}
}
```

## 📧 Contact
Please feel free to contact us for any further questions.

- `Min Li`: `limin AT mail.csu.edu.cn`
