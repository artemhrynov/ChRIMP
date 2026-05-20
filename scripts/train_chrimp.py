from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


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
        help="Where to save the trained model.",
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

    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--logging_steps", type=int, default=100)

    parser.add_argument(
        "--report_to",
        type=str,
        default="none",
        help='Use "wandb" if you want Weights & Biases logging.',
    )

    return parser.parse_args()


def exact_match_metric(tokenizer):
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred

        if isinstance(predictions, tuple):
            predictions = predictions[0]

        decoded_preds = tokenizer.batch_decode(
            predictions,
            skip_special_tokens=True,
        )

        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(
            labels,
            skip_special_tokens=True,
        )

        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [label.strip() for label in decoded_labels]

        exact = np.mean(
            [pred == label for pred, label in zip(decoded_preds, decoded_labels)]
        )

        return {"exact_match": exact}

    return compute_metrics


def make_training_args(args):
    """
    Small compatibility helper because some transformers versions use
    evaluation_strategy, while newer ones may use eval_strategy.
    """
    kwargs = dict(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        predict_with_generate=True,
        save_total_limit=2,
        fp16=False,
        report_to=args.report_to,
        generation_max_length=args.max_target_length,
    )

    signature = inspect.signature(Seq2SeqTrainingArguments.__init__)

    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = "steps"
    else:
        kwargs["evaluation_strategy"] = "steps"

    kwargs["eval_steps"] = args.eval_steps

    return Seq2SeqTrainingArguments(**kwargs)


def main():
    args = parse_args()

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
    trainer.train()

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Saved model to: {args.output_dir}")


if __name__ == "__main__":
    main()