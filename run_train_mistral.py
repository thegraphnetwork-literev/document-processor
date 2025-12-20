import argparse
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
import torch
from collections import Counter

try:
    from peft import LoraConfig, get_peft_model
    peft_available = True
except ImportError:
    peft_available = False

LABELS = ["Metadata", "Majeure", "Mineure-Faits", "Mineure-Subsommation", "Conclusion"]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for i, l in enumerate(LABELS)}

def preprocess(example, tokenizer, max_length):
    text = example["text"]
    label = example["label"]
    if label not in label2id:
        raise ValueError(f"Unknown label: {label}")
    tok = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length
    )
    tok["labels"] = label2id[label]
    return tok

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Enforce Mistral, GPU, LoRA and 8bit only
    if device != "cuda":
        raise RuntimeError("You must run on a CUDA-capable GPU for Mistral LoRA finetuning.")
    if "mistral" not in args.model_name.lower():
        raise RuntimeError("This script is for Mistral models only.")
    if not args.use_lora or not args.load_in_8bit:
        raise RuntimeError("--use_lora and --load_in_8bit are required for Mistral fine-tuning.")
    if not peft_available:
        raise RuntimeError("peft must be installed for LoRA support: pip install peft")

    print(f"Detected device: {device.upper()}")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    pad_token_added = False
    if tokenizer.pad_token is None:
        if tokenizer.eos_token:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            pad_token_added = True

    print("Loading dataset...")
    dataset = load_dataset("json", data_files={"train": args.train_file})

    print("Tokenizing...")
    max_len = args.max_length or 256
    dataset = dataset.map(
        lambda ex: preprocess(ex, tokenizer, max_len),
        batched=False
    )

    print("Label distribution:", Counter([ex["labels"] for ex in dataset["train"]]))
    print("Sample tokenized:", dataset["train"][0])
    dataset = dataset.remove_columns(["label"])

    print("Loading model...")
    model_kwargs = {
        "num_labels": len(LABELS),
        "trust_remote_code": True,
        "load_in_8bit": True,
        "device_map": "auto"
    }
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        **model_kwargs
    )

    if pad_token_added:
        model.resize_token_embeddings(len(tokenizer))

    print("Applying LoRA...")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="SEQ_CLS"
    )
    model = get_peft_model(model, lora_config)

    print("Training...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        bf16=args.bf16,  # careful: bf16 + 8bit can be unsupported on some configs
        save_strategy="epoch",
        logging_steps=10,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        tokenizer=tokenizer
    )

    trainer.train()

    print("\nSaving model & tokenizer...")
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Finetune Mistral LLM for text classification with LoRA and 8-bit on GPU.")
    parser.add_argument("--model_name", type=str, required=True,
        help="HuggingFace model name; must include 'mistral', e.g. mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./model_ckpt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--bf16", action="store_true", help="Use bf16 if possible (GPU).")
    parser.add_argument("--use_lora", action="store_true", required=True,
        help="MUST be set! Use LoRA fine-tuning (for big models on GPU).")
    parser.add_argument("--load_in_8bit", action="store_true", required=True,
        help="MUST be set! Load model in 8-bit (for big models on GPU).")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per device.")
    parser.add_argument("--grad_accum_steps", type=int, default=4,
        help="Gradient accumulation steps (effective batch = batch_size * grad_accum_steps).")
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--max_length", type=int, default=256)

    args = parser.parse_args()
    main(args)

# python run_training.py \
#   --model_name mistralai/Mistral-7B-Instruct-v0.2 \
#   --train_file data/external/annotated_decisions.jsonl \
#   --output_dir mistral_lora_out \
#   --epochs 3 \
#   --bf16 \
#   --use_lora \
#   --load_in_8bit \
#   --batch_size 4 \
#   --grad_accum_steps 4 \
#   --max_length 256 \
#   --learning_rate 1e-4