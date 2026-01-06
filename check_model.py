from transformers import CamembertTokenizer, CamembertForSequenceClassification
import torch
from torch.nn.functional import softmax

MODEL_DIR = "merged_model"  # path to your merged CamemBERT classifier
LABELS = ["Metadata", "Majeure", "Mineure-Faits", "Mineure-Subsommation", "Conclusion"]

# Load tokenizer and ensure pad_token is set
tokenizer = CamembertTokenizer.from_pretrained(MODEL_DIR)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

model = CamembertForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

device = torch.device("cpu")  # Change to "cuda" if using GPU
model = model.to(device)
if getattr(model.config, "pad_token_id", None) is None:
    model.config.pad_token_id = tokenizer.pad_token_id

with open('lst.txt', 'r') as f:
    sentences = [line.strip() for line in f if line.strip()]

inputs = tokenizer(
    sentences,
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=512,
)
inputs = {k: v.to(device) for k, v in inputs.items()}

with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    pred_ids = logits.argmax(dim=-1).tolist()
    probs = softmax(logits, dim=-1).cpu().tolist()

for sent, pred_idx, prob_vec in zip(sentences, pred_ids, probs):
    label = LABELS[pred_idx]
    confidence = prob_vec[pred_idx]
    print(f"Sentence: {sent}")
    print(f"Predicted label: {label} (confidence: {confidence:.3f})")
    print(f"Full probs: {dict(zip(LABELS, [round(p,3) for p in prob_vec]))}")
    print("-" * 40)