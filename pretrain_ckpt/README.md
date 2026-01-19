# Pre-trained Checkpoints

This directory houses the model weights required to initialize MolDBG.

## Required External Models

MolDBG relies on **ESM-2** and **MolFormer** as feature extractors. Please download the weights and place them in the corresponding folders:

### 1. ESM-2 (Protein Encoder)
* **Model:** `esm2_t30_150M_UR50D`
* **Source:** [Hugging Face - Facebook/ESM](https://huggingface.co/facebook/esm2_t30_150M_UR50D)
* **Path:** `./esm2_t30/`

### 2. MolFormer (Molecule Encoder)
* **Model:** `MolFormer-XL`
* **Source:** [Hugging Face - IBM/MolFormer](https://huggingface.co/ibm/MoLFormer-XL-both-10pct)
* **Path:** `./molformer_xl/`

## MolDBG Checkpoints

best checkpoints here:
* `MolDBG/`: Directory for saved MolDBG checkpoints (Stage 1 & Stage 2).
* **Source**: Hugging Face - [MolDBG](https://huggingface.co/luog93/MolDBG)