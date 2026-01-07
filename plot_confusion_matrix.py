import torch
from datasets import load_dataset
from transformers import CamembertTokenizer, CamembertForSequenceClassification
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

LABELS = ["Metadata", "Majeure", "Mineure-Faits", "Mineure-Subsommation", "Conclusion"]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for i, l in enumerate(LABELS)}

dataset = load_dataset('json', data_files='annotated_decisions.jsonl')
split_dataset = dataset['train'].train_test_split(test_size=0.2, seed=42)
eval_data = split_dataset["test"]

model = CamembertForSequenceClassification.from_pretrained("merged_model")
tokenizer = CamembertTokenizer.from_pretrained("merged_model")
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

def preprocess_function(examples):
    batch = tokenizer(
        examples["text"],
        truncation=True,
        padding=True,
        max_length=512,
    )
    batch["label"] = [label2id[label] for label in examples["label"]]
    return batch

eval_tokenized = eval_data.map(preprocess_function, batched=True)
eval_tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

preds = []
labels = []
with torch.no_grad():
    for batch in torch.utils.data.DataLoader(eval_tokenized, batch_size=4):  # Smaller batch if on CPU
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
        labels.extend(batch["label"].cpu().numpy())

# ---- Metrics ----
acc = accuracy_score(labels, preds)
prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"F1: {f1:.4f}")
print('-' * 40)
print(classification_report(labels, preds, target_names=LABELS))

# ---- Confusion Matrix Plot ----
cm = confusion_matrix(labels, preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
fig, ax = plt.subplots(figsize=(7, 7))
disp.plot(cmap="Blues", ax=ax, xticks_rotation=45)
plt.title("Confusion Matrix on Test Set")
plt.tight_layout()

# Save before plt.show()
plt.savefig("confusion_matrix_test.png", dpi=150)
plt.show()