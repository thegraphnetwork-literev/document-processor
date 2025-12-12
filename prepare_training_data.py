from pathlib import Path
import json


def build_jsonl(documents, output_path="training.jsonl"):
    with open(output_path, "w", encoding="utf-8") as f:
        for doc in documents:
            doc_id = doc["document_id"]
            for label in ["Metadata", "Majeure", "Mineure_en_fait", "Mineure_en_droit", "Conclusion"]:
                sentences = doc.get(label, [])
                if not sentences:
                    continue
                merged = " ".join(sentences)
                entry = {
                    "document_id": doc_id,
                    "label": label,
                    "text": merged
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

print("JSONL file created successfully.")

SECTIONS = ["Metadata", "Majeure", "Mineure-Faits", "Mineure-Subsommation", "Conclusion"]
def main():
    DEST_TRAIN_DIR = Path("./data/train") 
    DEST_TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    DEST_TRAIN_FILE = DEST_TRAIN_DIR / "annotated_decisions.jsonl"
    RAW_TRAIN_DIR = Path("./data/external")
    documents_paths = list(RAW_TRAIN_DIR.glob("*_structured.json"))

    print(f"document for the sample: {len(documents_paths)}")
    rows = [] 

    for idx, document_path in enumerate(documents_paths):
        with open(document_path, "r") as f:
            data = json.load(f)
            for section, sentences in data["structured_sentences"].items():
                if section in SECTIONS:
                    row = {"document_id": idx, "text": " ".join(sentences), "labels": section}
                    rows.append(row)
    
    
    with open(DEST_TRAIN_FILE, "w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("Done! annotated_decision.jsonl")
    print(DEST_TRAIN_FILE)



if __name__ == "__main__":
    main()
