from peft import PeftModel
from transformers import AutoModelForCausalLM

base_model_path = "mistralai/Mistral-7B-Instruct-v0.2"       # or your local copy
lora_model_path = "full_doc_model"                           # your LoRA fine-tuned/Trainer output dir
merged_output_path = "merged_lora_mistral"

# Load base model in float16 to avoid OOM
model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype="auto"
)
# Attach LoRA
model = PeftModel.from_pretrained(model, lora_model_path)
# Merge
model = model.merge_and_unload()  # IMPORTANT!

# Save the merged model (weight are now merged with base!)
model.save_pretrained(merged_output_path)

# use this commands
# Requires convert-hf-to-gguf.py
# python3 convert-hf-to-gguf.py merged_lora_mistral --outfile merged_lora_mistral.gguf
# Requires llama.cpp, see quantization table
# ./quantize merged_lora_mistral.gguf merged_lora_mistral-q4_0.gguf Q4_0