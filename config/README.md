
# Configuration Files

This directory contains YAML configuration files for different training stages and testing.

## Files Description

* **`pretrain.yaml`**: Configuration for the initial pre-training stage on BindingDB.
* **`fintune.yaml`**: Configuration for the fine-tuning stage on BioLip-BS (includes LSQM masking strategies).
* **`test.yaml`**: Configuration for model evaluation.

## Key Hyperparameters

| Parameter | Description | Default |
| :--- | :--- | :--- |
| `batch_size` | Number of samples per batch | 32 |
| `lr` | Learning rate | 1e-4 |
| `mask_ratio` | Ratio for masking protein tokens in LSQM | 0.15 |
| `delta` | Threshold for binding site prediction success | 0.5 |
| `tolerance_k` | Spatial tolerance neighbor count for evaluation | 3 |
| ...

## Customization config
To change experiment settings, modify the corresponding YAML file directly