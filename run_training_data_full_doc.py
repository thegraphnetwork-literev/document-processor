from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

MODEL = "mistralai/Mistral-7B-Instruct-v0.2"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token # Ensure proper padding

def tokenize(example):
    # Check your structure: adjust if more/less messages
    try:
        text = example["messages"][0]["content"] + "\n\n" + example["messages"][1]["content"]
    except Exception as e:
        print(f"Error with example: {example}\n{e}")
        text = example.get("text", "")
    tokens = tokenizer(
        text,
        truncation=True,
        max_length=8192,
        padding="max_length"
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

def main():

    dataset = load_dataset("json", data_files="annotated_full_doc_decisions.jsonl")["train"]
    dataset = dataset.map(tokenize, remove_columns=dataset.column_names)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        load_in_8bit=True,
        device_map="auto"
    )
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora)

    args = TrainingArguments(
        output_dir="full_doc_model",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=3,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset
    )

    trainer.train()
    model.save_pretrained("full_doc_model")
    tokenizer.save_pretrained("full_doc_model")

if __name__ == "__main__":
    main()