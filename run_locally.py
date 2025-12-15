# This script just classify sentences
from llama_cpp import Llama

llm = Llama(
    model_path="mistral_classifier.Q4_K_M.gguf",
    n_ctx=4096,
    n_threads=8
)

template = """
You are a Swiss legal classifier. Provide ONLY one label among:
Metadata, Majeure, Mineure-Faits, Mineure-Subsommation, Conclusion.

Text:
{t}
"""

def classify_local(text):
    out = llm(template.format(t=text), max_tokens=8, temperature=0)
    return out["choices"][0]["text"].strip()
