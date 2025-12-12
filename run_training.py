import json
import argparse
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model

LABELS = ["Metadata", "Majeure", "Mineure_en_fait", "Mineure_en_droit", "Conclusion"]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for i, l in enumerate(LABELS)}

def preprocess(example, tokenizer):
    text = example["text"]
    label = example["label"]

    tok = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=2048
    )
    tok["labels"] = label2id[label]
    return tok

def main(args):

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    print("Loading dataset...")
    dataset = load_dataset("json", data_files={"train": args.train_file})

    print("Tokenizing...")
    dataset = dataset.map(
        lambda ex: preprocess(ex, tokenizer),
        batched=False
    )

    print("Loading model in 8-bit...")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        load_in_8bit=True,
        device_map="auto"
    )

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
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=2e-4,
        bf16=True if args.bf16 else False,
        num_train_epochs=args.epochs,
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

    print("Saving model...")
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", type=str, default="mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./lora_classifier")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--bf16", action="store_true")

    args = parser.parse_args()
    main(args)
