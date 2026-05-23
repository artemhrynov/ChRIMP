# ChRIMP

<img src="data/figures/chrimp_logo.png" alt="ChRIMP Logo" width="25%">

This repository extends the original [ChRIMP / MechSMILES project](https://github.com/schwallergroup/ChRIMP) from the SchwallerGroup, developed by Theo Neukomm, with explicit support for tetrahedral chirality.

The extension keeps the original MechSMILES electron-flow representation and adds an optional stereochemical update field:

```text
smiles|electron_movement|TH(center,'mode',ligand_replacements)
```

The `TH(...)` annotation is used to represent tetrahedral stereochemical outcomes such as inversion, clearing an assignment, unknown stereochemical outcome, or racemic or mixed formation. The added code covers parsing, formatting, remapping, tokenization, dataset annotation, model training, and tests for this tetrahedral-chirality extension.

## Required dependencies
The requirements needed to run the code in this repository smoothly are listed in `requirements.txt`.
We highly recommend to create a new environment to avoid any unexpected behavior:

```bash
conda create -n chrimp python=3.12
conda activate chrimp
```

The dependencies can be easily installed with: 

```bash
pip install -r requirements.txt
```

## Dataset annotation

The dataset was created from the original [SchwallerGroup/mech_uspto_31k](https://huggingface.co/datasets/SchwallerGroup/mech_uspto_31k) dataset. The source dataset is left unchanged; the annotation script preserves the original train/val/test splits and adds a TH-aware target column, `mech_smi_min_th`.

The annotation detects stereochemistry-relevant elementary steps and appends `TH(...)` updates where a tetrahedral outcome should be represented explicitly. Two event types are considered:

- attacks on already tetrahedral chiral acceptors, tested with `invert` and `clear`
- attacks on prochiral planar carbon centers, such as carbonyl carbons and trigonal carbocations, tested with `mix` and `clear` when the product center becomes tetrahedral stereogenic

## Tetrahedral update modes

The `TH(...)` field supports the following tetrahedral update modes:

| Mode        | Meaning                                                            |
|-------------|--------------------------------------------------------------------|
| `'invert'`  | Invert the tetrahedral configuration.                              |
| `'clear'`   | Remove the assigned tetrahedral chirality.                         |
| `'unknown'` | Mark that the stereochemical outcome is unresolved.                |
| `'mix'`     | Represent racemic or mixed formation at a tetrahedral center.      |

## Models

The model and dataset are available on Hugging Face:

- Model: [ClemGregArLu/chrimp_T5_min_min_1_mech-uspto-31k-th](https://huggingface.co/ClemGregArLu/chrimp_T5_min_min_1_mech-uspto-31k-th)
- Dataset: [ClemGregArLu/mech_uspto_31k_th](https://huggingface.co/datasets/ClemGregArLu/mech_uspto_31k_th)

The model can be loaded as follows:

```python
agent.load_model(
    tokenizer_path="ClemGregArLu/chrimp_T5_min_min_1_mech-uspto-31k-th",
    model_path="ClemGregArLu/chrimp_T5_min_min_1_mech-uspto-31k-th",
)
```

## Training

The model was trained in Google Colab using `scripts/train_chrimp.py`. The command assumes the TH-annotated dataset is already available at the configured `--dataset_path`. A representative command is:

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
The notebooks of this repository are stored as `.py` files in the `notebooks` directory, and can be directly run as Python scripts.
The summary notebook is kept as `.ipynb` to preserve its presentation-oriented formatting.
The `.py` files are "inflatable" to traditional `.ipynb` using `jupytext`. To convert them, you can run the following command:

```bash
jupytext --to notebook notebooks/<notebook_py_path>
```

If you happen to do changes to these notebooks in `.ipynb` format, you can convert them back to `.py` with the inverse command:

```bash
jupytext --set-formats ipynb,py:percent notebooks/<notebook_ipynb_path>
```

## Future improvements and current limitations

For now, the `'clear'` and `'mix'` modes have the same effect, i.e. after a `'mix'` step the tetrahedral center is no longer chiral. A future improvement would be to represent `'mix'` with squiggly bonds to distinguish racemic or mixed stereochemical outcomes more explicitly.

A clear limitation remains that although a good share of the data in `mech_uspto_31k` contains tetrahedral carbons, most of them do not participate in a reaction. As a result, most of those centers do not receive a stereo-mode descriptor and are of limited use for training.

## Acknowledgements

The original [ChRIMP / MechSMILES project](https://github.com/schwallergroup/ChRIMP) was developed by Theo Neukomm in the SchwallerGroup. This repository builds on that work and extends it with explicit tetrahedral-chirality handling.

The original project structure was set up using PyScaffold 4.6. This note is retained for provenance; the tetrahedral-chirality extension itself was developed on top of the existing project structure.
