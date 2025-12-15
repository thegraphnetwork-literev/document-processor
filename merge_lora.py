import sys
from transformers import AutoModelForSequenceClassification
from peft import PeftModel
MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
LORA_PATH = "mistral_lora_out"  # Directory from first script ("--output_dir")
NUM_LABELS = 5  # Match your problem

print("Loading base model...")
base = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=NUM_LABELS)

print("Loading LoRA-adapted weights...")
lora = PeftModel.from_pretrained(base, LORA_PATH)

print("Merging and unloading LoRA adapters...")
merged = lora.merge_and_unload()

SAVE_PATH = "merged_classifier"
print(f"Saving merged model to {SAVE_PATH} ...")
merged.save_pretrained(SAVE_PATH)
print("Done! Now ready for GGUF conversion.")

# To execute the commands below get llama.cpp installed
# python convert-hf-to-gguf.py merged_classifier --outfile mistral_classifier.gguf
# ./quantize mistral_classifier.gguf mistral_classifier.Q4_K_M.gguf Q4_K_M

# mistral_classifier.Q4_K_M.gguf

