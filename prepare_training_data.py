from pathlib import Path
import json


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
                    for sentence in sentences:
                        if len(sentence) < 20:
                            continue
                        row = {"text": sentence.strip(), "label": section}
                        rows.append(row)
    
    print(len(rows))
    with open(DEST_TRAIN_FILE, "w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("Done! annotated_decision.jsonl")
    print(DEST_TRAIN_FILE)



if __name__ == "__main__":
    main()
