import torch
from datasets import load_dataset, DatasetDict
from transformers import CamembertTokenizer, CamembertForSequenceClassification, Trainer, TrainingArguments, DataCollatorWithPadding
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


MODEL_NAME = 'maastrichtlawtech/legal-camembert-base'
LABELS = ["Metadata", "Majeure", "Mineure-Faits", "Mineure-Subsommation", "Conclusion"]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for i, l in enumerate(LABELS)}

# 1. Load and split your data
dataset = load_dataset('json', data_files='annotated_decisions.jsonl')
split_dataset = dataset['train'].train_test_split(test_size=0.2, seed=42)
data = DatasetDict({
    'train': split_dataset['train'],
    'validation': split_dataset['test'],
})



def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    acc = accuracy_score(labels, predictions)
    # weighted averages
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted"
    )
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

# 2. Initialize tokenizer & batch preprocess
tokenizer = CamembertTokenizer.from_pretrained(MODEL_NAME)
def preprocess_function(examples):
    batch = tokenizer(
        examples['text'],
        truncation=True,
        padding=False,
    )
    batch["label"] = [label2id[label] for label in examples['label']]
    return batch

tokenized_data = data.map(preprocess_function, batched=True)

# 3. Prepare model and LoRA config
num_labels = len(LABELS)

base_model = CamembertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    label2id=label2id,
    id2label=id2label
)

lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    bias="none",
    target_modules=["query", "key"],
)

model = get_peft_model(base_model, lora_config)

# 4. Dynamic data collator
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# 5. Training args
training_args = TrainingArguments(
    output_dir="outputs",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=10,
    learning_rate=2e-5,
    eval_strategy="epoch",
    save_strategy="epoch",
    fp16=torch.cuda.is_available(),
    load_best_model_at_end=True,
    report_to="none",
)

# 6. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_data['train'],
    eval_dataset=tokenized_data['validation'],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# 7. Train!
trainer.train()

# After training: Final evaluation and plots

preds_output = trainer.predict(tokenized_data['validation'])
preds = preds_output.predictions.argmax(axis=-1)
labels = preds_output.label_ids

print("Full classification report:\n")
print(classification_report(labels, preds, target_names=LABELS))

cm = confusion_matrix(labels, preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
fig, ax = plt.subplots(figsize=(8,8))
disp.plot(ax=ax, cmap=plt.cm.Blues, xticks_rotation='vertical', values_format='d')
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix_test.png", dpi=150)

# 8. Save the LoRA adapter and the tokenizer
print("Saving LoRA adapter...")
model.save_pretrained("lora_adapter")
tokenizer.save_pretrained("lora_adapter")

# 9. Merge LoRA into base model (for easier inference anywhere, just like a normal model)
print("Merging LoRA adapter into base model for exporting...")
merged_model = model.merge_and_unload()

print("Saving merged model (base + LoRA weights)...")
merged_model.save_pretrained("merged_model")
tokenizer.save_pretrained("merged_model")

print("Training and saving complete!")