# ChRIMP: Explicit Tetrahedral Chirality for MechSMILES

<img src="data/figures/chrimp_logo.png" alt="ChRIMP Logo" width="25%">

This repository extends the original [ChRIMP / MechSMILES project](https://github.com/schwallergroup/ChRIMP), developed by Théo Neukomm in the SchwallerGroup, with explicit support for tetrahedral chirality.

The extension keeps the original MechSMILES electron-flow representation and adds an optional stereochemical update field:

```text
SMILES|electron_movement|TH(center,'mode',ligand_replacements)
```
Test phrase
The `TH(...)` annotation represents tetrahedral stereochemical outcomes such as inversion, clearing a stereochemical assignment, an unknown stereochemical outcome, or racemic/mixed formation. The added code covers parsing, formatting, remapping, tokenization, dataset annotation, model training, and tests for the tetrahedral-chirality extension.

## Project information

**Starting repository:** [`schwallergroup/ChRIMP`](https://github.com/schwallergroup/ChRIMP)  
**Extended repository:** [`artemhrynov/ChRIMP`](https://github.com/artemhrynov/ChRIMP)  
**Model and dataset organization:** [`ClemGregArLu`](https://huggingface.co/ClemGregArLu)  

## Authors of the extension

| Author | GitHub |
|---|---|
| Artem Hrynov | [`artemhrynov`](https://github.com/artemhrynov) |
| Clément Grajzgrund | [`clementgraj`](https://github.com/clementgraj) |
| Gregorio Rolli | [`GregRolli`](https://github.com/GregRolli) |
| Lucas Ingrosso | [`lucasingrosso-cmyk`](https://github.com/lucasingrosso-cmyk) |

## Installation

The required dependencies are listed in `requirements.txt`.

We recommend creating a clean environment:

```bash
conda create -n chrimp python=3.12
conda activate chrimp
```

Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Dataset annotation

The TH-annotated dataset was created from the original [`SchwallerGroup/mech_uspto_31k`](https://huggingface.co/datasets/SchwallerGroup/mech_uspto_31k) dataset.

The source dataset is left unchanged. The annotation script preserves the original train/validation/test splits and adds a TH-aware target column:

```text
mech_smi_min_th
```

The annotation detects stereochemistry-relevant elementary steps and appends `TH(...)` updates when a tetrahedral stereochemical outcome should be represented explicitly.

Two event types are considered:

- attacks on already tetrahedral chiral acceptors, tested with `invert` and `clear`
- attacks on prochiral planar carbon centers, such as carbonyl carbons and trigonal carbocations, tested with `mix` and `clear` (clarification provided below) when the product center becomes tetrahedral stereogenic

## Tetrahedral update modes

The `TH(...)` field supports the following tetrahedral update modes:

| Mode | Meaning |
|---|---|
| `'invert'` | Invert the tetrahedral configuration. |
| `'clear'` | Remove the assigned tetrahedral chirality. |
| `'unknown'` | Mark that the stereochemical outcome is unresolved. |
| `'mix'` | Represent racemic or mixed formation at a tetrahedral center. |

## Model and dataset

The trained model and annotated dataset are available on Hugging Face:

- **Model:** [`ClemGregArLu/chrimp_T5_min_min_1_mech-uspto-31k-th`](https://huggingface.co/ClemGregArLu/chrimp_T5_min_min_1_mech-uspto-31k-th)
- **Dataset:** [`ClemGregArLu/mech_uspto_31k_th`](https://huggingface.co/datasets/ClemGregArLu/mech_uspto_31k_th)

The model can be loaded with:

```python
agent.load_model(
    tokenizer_path="ClemGregArLu/chrimp_T5_min_min_1_mech-uspto-31k-th",
    model_path="ClemGregArLu/chrimp_T5_min_min_1_mech-uspto-31k-th",
)
```

## Training

The model was trained in Google Colab using `scripts/train_chrimp.py`.

A representative training command is:

```bash
python scripts/train_chrimp.py \
  --output_dir /content/drive/MyDrive/chrimp_checkpoints/chrimp_T5_min_min_1_mech-uspto-31k-th \
  --epochs 3 \
  --train_batch_size 8 \
  --eval_batch_size 8 \
  --gradient_accumulation_steps 2 \
  --eval_strategy epoch \
  --fp16 \
  --dataloader_num_workers 2 \
  --resume_from_checkpoint auto
```

## Notebooks

Most notebooks in this repository are stored as `.py` files in the `notebooks` directory and can be run directly as Python scripts.

The summary notebook is kept as `.ipynb` to preserve its presentation-oriented formatting:
[implementation summary notebook](notebooks/summary_notebook/implementing_TH_in_ChRIMP_project.ipynb).

To convert a notebook-style `.py` file to `.ipynb`, run:

```bash
jupytext --to notebook notebooks/<notebook_py_path>
```

If you edit a notebook in `.ipynb` format, convert it back to `.py` with:

```bash
jupytext --set-formats ipynb,py:percent notebooks/<notebook_ipynb_path>
```

## Current limitations and future improvements

At the moment, the `'clear'` and `'mix'` modes have the same practical effect: after a `'mix'` step, the tetrahedral center is no longer assigned as chiral. A future improvement would be to represent `'mix'` with squiggly bonds to distinguish racemic or mixed stereochemical outcomes more explicitly.

Another limitation is that although a significant share of `mech_uspto_31k` contains tetrahedral carbons, most of those centers do not participate directly in a reaction. As a result, many stereocenters do not receive a stereo-mode descriptor and are less useful for training.

## Acknowledgements

We sincerely thank Théo Neukomm for allowing us to extend ChRIMP and for his valuable help, guidance, and support throughout this work.

The original ChRIMP / MechSMILES project was developed by Théo Neukomm in the SchwallerGroup. This repository builds on that work and extends it with explicit tetrahedral-chirality handling.

The original project structure was set up using PyScaffold 4.6. This note is retained for provenance.
