import argparse
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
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
    # Check label exists
    if label not in label2id:
        raise ValueError(f"Unknown label: {label}")
    tok = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length
    )
    tok["labels"] = label2id[label]  # ensure int, not list/str
    return tok

def main(args):
    # Detect hardware
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Detected device: {device.upper()}")

    # Quick safety for local use
    BIG_MODELS = ["mistral", "llama", "falcon", "gpt-neox", "opt-", "vicuna", "baichuan"]
    if device == "cpu":
        # Warn if big model
        for bigm in BIG_MODELS:
            if bigm in args.model_name.lower():
                print(
                    f"WARNING: Model '{args.model_name}' is likely too large for CPU fine-tuning. "
                    f"Please use a small model (e.g. 'distilbert-base-uncased', 'bert-base-uncased') for local runs."
                )
                break

    # Set sensible max_length by model size
    small_models = ["distilbert", "bert-base", "albert", "electra", "roberta-base"]
    max_len = 2048 if any(m in args.model_name for m in BIG_MODELS) else 512
    if args.max_length:
        max_len = args.max_length

    # Choose efficient loading options when possible
    is_big_model = any(b in args.model_name.lower() for b in BIG_MODELS)
    load_in_8bit = args.load_in_8bit and is_big_model and device == "cuda"

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        if tokenizer.eos_token:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            model.resize_token_embeddings(len(tokenizer))

    print("Loading dataset...")
    dataset = load_dataset("json", data_files={"train": args.train_file})

    print("Tokenizing...")
    dataset = dataset.map(
        lambda ex: preprocess(ex, tokenizer, max_len),
        batched=False
    )
    print(Counter([ex["labels"] for ex in dataset["train"]]))
    print(dataset["train"][0])
    print(dataset["train"][1])
    print(dataset["train"][2])

    dataset = dataset.remove_columns(["label"])

    print("Loading model...")
    model_kwargs = {
        "num_labels": len(LABELS),
        "trust_remote_code": True,
    }
    if load_in_8bit:
        model_kwargs.update({
            "load_in_8bit": True,
            "device_map": "auto"
        })

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        **model_kwargs
    )

    # If on GPU and peft/LoRA is available & user wants to use it
    if args.use_lora and device == "cuda" and is_big_model:
        if not peft_available:
            raise ImportError("PEFT is required for LoRA fine-tuning, try: pip install peft")
        print("Applying LoRA...")
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="SEQ_CLS"
        )
        model = get_peft_model(model, lora_config)
    else:
        print("LoRA not used (not big model, on CPU, or not requested).")

    print("Training...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        bf16=args.bf16 and device == "cuda",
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
    parser = argparse.ArgumentParser(description="Flexible LLM or small model text classifier trainer.")
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased",
        help="HuggingFace model name or path. E.g. mistralai/Mistral-7B-Instruct-v0.2, distilbert-base-uncased, etc.")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./model_ckpt")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--bf16", action="store_true", help="Use bf16 if possible (GPU).")
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA fine-tuning (for big models on GPU).")
    parser.add_argument("--load_in_8bit", action="store_true", help="Load model in 8-bit (for big models on GPU).")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size per device.")
    parser.add_argument("--grad_accum_steps", type=int, default=1,
        help="Number of steps to accumulate gradients before backward/update.")
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, help="Max sequence length (overrides automatic choice).")

    args = parser.parse_args()
    main(args)

# python run_training.py --model_name mistralai/Mistral-7B-Instruct-v0.2 --train_file data/external/annotated_decisions.jsonl --output_dir mistral_lora_out --epochs 3 --bf16 --use_lora --load_in_8bit --batch_size 1 --grad_accum_steps 16 --learning_rate 2e-4

# python run_training.py --model_name distilbert-base-uncased --train_file ./data/train/annotated_decisions.jsonl --output_dir distilbert_out --epochs 3 --batch_size 4 --learning_rate 2e-5 1e-5
# mistralai/Mistral-7B-Instruct-v0.2
# python run_training.py \
#  --model_name mistralai/Mistral-7B-Instruct-v0.2 \
#  --train_file data/external/annotated_decisions.jsonl \
#  --output_dir mistral_lora_out_test \
#  --epochs 1 \
#  --bf16 --use_lora --load_in_8bit \
#  --batch_size 4 --grad_accum_steps 4 \
#  --learning_rate 1e-4

# python run_training.py \
#   --model_name mistralai/Mistral-7B-Instruct-v0.2 \
#   --train_file data/external/annotated_decisions.jsonl \
#   --output_dir mistral_lora_out_test \
#   --epochs 1 \
#   --bf16 \
#   --use_lora \
#   --load_in_8bit \
#   --batch_size 1 \
#   --grad_accum_steps 1 \
#   --max_length 128 \
#   --learning_rate 1e-4

# python run_training.py \
#   --model_name mistralai/Mistral-7B-Instruct-v0.2 \
#   --train_file data/external/annotated_decisions.jsonl \
#   --output_dir mistral_lora_out_test \
#   --epochs 1 \
#   --use_lora \
#   --load_in_8bit \
#   --batch_size 1 \
#   --grad_accum_steps 1 \
#   --max_length 32 \
#   --learning_rate 1e-5

#python run_training.py   --model_name mistralai/Mistral-7B-Instruct-v0.2   --train_file data/external/annotated_decisions.jsonl   --output_dir mistral_test_fp32   --epochs 1   --batch_size 1   --grad_accum_steps 1   --max_length 32   --learning_rate 1e-5