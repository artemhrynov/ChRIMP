'''This is an old script and an other script was used for training and will be replaced soon'''
"Another comment to test something"


from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset_path",
        type=str,
        default="data/processed/mech_uspto_31k_th",
        help="Path to the preprocessed HF dataset saved with save_to_disk.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/chrimp_T5_min_min_1_mech-uspto-31k-th",
        help="Where to save checkpoints and the final trained model.",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="SchwallerGroup/chrimp_T5_min_min_1_flower",
        help="Base T5 checkpoint to fine-tune.",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default="src/chrimp/agent/tokenizer/mechsmiles_tokenizer_folder",
        help="Tokenizer to use.",
    )

    parser.add_argument("--source_reactants", type=str, default="elem_reac_min")
    parser.add_argument("--source_products", type=str, default="elem_prod_min")
    parser.add_argument("--target_column", type=str, default="mech_smi_min_th")

    parser.add_argument("--max_input_length", type=int, default=512)
    parser.add_argument("--max_target_length", type=int, default=512)

    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning_rate", type=float, default=5e-5)

    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)

    parser.add_argument(
        "--eval_strategy",
        type=str,
        default="epoch",
        choices=["no", "steps", "epoch"],
        help="Evaluation strategy. Use 'epoch' for faster training than evaluating every few steps.",
    )
    parser.add_argument("--eval_steps", type=int, default=500)

    parser.add_argument(
        "--save_steps",
        type=int,
        default=500,
        help="Save a checkpoint every N training steps.",
    )
    parser.add_argument(
        "--save_total_limit",
        type=int,
        default=2,
        help="Maximum number of checkpoints to keep.",
    )
    parser.add_argument("--logging_steps", type=int, default=100)

    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help='Use "auto" to resume from latest checkpoint in output_dir, or give a checkpoint path.',
    )

    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use FP16 mixed precision. Recommended for Colab T4 GPU.",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Use BF16 mixed precision. Use only if the GPU supports it.",
    )
    parser.add_argument(
        "--tf32",
        action="store_true",
        help="Allow TF32 on supported NVIDIA GPUs.",
    )

    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=2,
        help="Number of subprocesses used for data loading.",
    )
    parser.add_argument(
        "--dataloader_persistent_workers",
        action="store_true",
        help="Keep dataloader workers alive between epochs.",
    )

    parser.add_argument(
        "--no_predict_with_generate",
        action="store_true",
        help="Disable generation during evaluation. Faster, but exact-match metric becomes less meaningful.",
    )

    parser.add_argument(
        "--report_to",
        type=str,
        default="none",
        help='Use "wandb" if you want Weights & Biases logging.',
    )

    return parser.parse_args()


def exact_match_metric(tokenizer):
    def compute_metrics(eval_pred):
        """
        Computes exact string-match accuracy for seq2seq ChRIMP training.
        """

        preds, labels = eval_pred

        if isinstance(preds, tuple):
            preds = preds[0]

        preds = np.asarray(preds)
        labels = np.asarray(labels)

        if preds.ndim == 3:
            preds = np.argmax(preds, axis=-1)

        pad_token_id = tokenizer.pad_token_id

        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id

        if pad_token_id is None:
            pad_token_id = 0

        preds = np.where(preds < 0, pad_token_id, preds)
        labels = np.where(labels < 0, pad_token_id, labels)

        vocab_size = len(tokenizer)
        preds = np.where(preds >= vocab_size, pad_token_id, preds)
        labels = np.where(labels >= vocab_size, pad_token_id, labels)

        decoded_preds = tokenizer.batch_decode(
            preds,
            skip_special_tokens=True,
        )

        decoded_labels = tokenizer.batch_decode(
            labels,
            skip_special_tokens=True,
        )

        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [label.strip() for label in decoded_labels]

        correct = 0
        total = len(decoded_labels)

        for pred, label in zip(decoded_preds, decoded_labels):
            if pred == label:
                correct += 1

        accuracy = correct / total if total > 0 else 0.0

        return {
            "accuracy": accuracy,
        }

    return compute_metrics


def add_if_supported(kwargs, signature, name, value):
    """
    Adds a TrainingArguments parameter only if the installed transformers
    version supports it.
    """
    if name in signature.parameters:
        kwargs[name] = value


def make_training_args(args):
    """
    Creates Seq2SeqTrainingArguments with compatibility for different
    transformers versions.
    """

    signature = inspect.signature(Seq2SeqTrainingArguments.__init__)

    kwargs = dict(
        output_dir=args.output_dir,

        # Main training parameters
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,

        # Checkpointing
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,

        # Logging
        logging_steps=args.logging_steps,
        report_to=args.report_to,

        # Seq2seq generation during evaluation
        predict_with_generate=not args.no_predict_with_generate,
        generation_max_length=args.max_target_length,
    )

    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = args.eval_strategy
    else:
        kwargs["evaluation_strategy"] = args.eval_strategy

    if args.eval_strategy == "steps":
        kwargs["eval_steps"] = args.eval_steps

    add_if_supported(kwargs, signature, "fp16", args.fp16)
    add_if_supported(kwargs, signature, "bf16", args.bf16)
    add_if_supported(kwargs, signature, "tf32", args.tf32)

    add_if_supported(
        kwargs,
        signature,
        "dataloader_num_workers",
        args.dataloader_num_workers,
    )
    add_if_supported(
        kwargs,
        signature,
        "dataloader_persistent_workers",
        args.dataloader_persistent_workers,
    )

    return Seq2SeqTrainingArguments(**kwargs)


def resolve_checkpoint(args):
    """
    Determines whether training should resume from a checkpoint.
    """

    if args.resume_from_checkpoint is None:
        return None

    if args.resume_from_checkpoint == "auto":
        checkpoint = get_last_checkpoint(args.output_dir)

        if checkpoint is None:
            print(
                f"No checkpoint found in {args.output_dir}. "
                "Starting training from scratch."
            )
            return None

        print(f"Resuming from latest checkpoint: {checkpoint}")
        return checkpoint

    checkpoint_path = Path(args.resume_from_checkpoint)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    print(f"Resuming from checkpoint: {checkpoint_path}")
    return str(checkpoint_path)


def main():
    args = parse_args()

    if args.fp16 and args.bf16:
        raise ValueError("Use either --fp16 or --bf16, not both.")

    if args.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA is not available. Training will run on CPU.")

    dataset_path = Path(args.dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset path not found: {dataset_path}. "
            "Run scripts/annotate_hf_mech_uspto_31k_th.py first."
        )

    ds = load_from_disk(str(dataset_path))
    print(ds)

    if "train" not in ds:
        raise ValueError(f"Expected a train split. Found splits: {list(ds.keys())}")

    if "val" in ds:
        eval_split = "val"
    elif "validation" in ds:
        eval_split = "validation"
    elif "test" in ds:
        eval_split = "test"
    else:
        eval_split = None

    required_columns = {
        args.source_reactants,
        args.source_products,
        args.target_column,
    }

    missing = required_columns - set(ds["train"].column_names)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}. "
            f"Available columns: {ds['train'].column_names}"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model)

    old_vocab_size = model.get_input_embeddings().num_embeddings
    new_vocab_size = len(tokenizer)

    if new_vocab_size != old_vocab_size:
        print(f"Resizing token embeddings: {old_vocab_size} -> {new_vocab_size}")
        model.resize_token_embeddings(new_vocab_size)

    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    def preprocess(batch):
        inputs = [
            f"{reac} >> {prod}"
            for reac, prod in zip(
                batch[args.source_reactants],
                batch[args.source_products],
            )
        ]

        targets = batch[args.target_column]

        model_inputs = tokenizer(
            inputs,
            max_length=args.max_input_length,
            truncation=True,
        )

        labels = tokenizer(
            text_target=targets,
            max_length=args.max_target_length,
            truncation=True,
        )

        model_inputs["labels"] = labels["input_ids"]

        return model_inputs

    tokenized = ds.map(
        preprocess,
        batched=True,
        remove_columns=ds["train"].column_names,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
    )

    training_args = make_training_args(args)

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized[eval_split] if eval_split is not None else None,
        data_collator=data_collator,
        compute_metrics=exact_match_metric(tokenizer)
        if eval_split is not None
        else None,
    )

    trainer_signature = inspect.signature(Seq2SeqTrainer.__init__)

    if "processing_class" in trainer_signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_signature.parameters:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    checkpoint = resolve_checkpoint(args)

    if checkpoint is not None:
        trainer.train(resume_from_checkpoint=checkpoint)
    else:
        trainer.train()

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Saved model to: {args.output_dir}")


if __name__ == "__main__":
    main()