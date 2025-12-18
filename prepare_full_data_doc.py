from pathlib import Path
import json

SECTIONS = ["Metadata", "Majeure", "Mineure-Faits", "Mineure-Subsommation", "Conclusion"]
PROMPT = """
        Given the following Swiss judicial decision, segment it into these five sections:
        - Metadata
        - Majeure
        - Mineure-Faits
        - Mineure-Subsommation
        - Conclusion

        Then, output a valid JSON object with exactly these keys:
        - Metadata
        - Majeure
        - Mineure-Faits
        - Mineure-Subsommation
        - Conclusion

        Each value must be a list of text fragments (strings) taken from the corresponding section.
        If a section is empty, use an empty list for that key ([]).
        Do not include any explanations, comments, headings, or text outside the JSON.

        Judicial decision:
        {decision_text}
        """

def main():
    DEST_TRAIN_DIR = Path("./data/train") 
    DEST_TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    DEST_TRAIN_FILE = DEST_TRAIN_DIR / "annotated_full_doc_decisions.jsonl"
    RAW_TRAIN_DIR = Path("./data/external")
    documents_paths = list(RAW_TRAIN_DIR.glob("*_structured.json"))


    print(f"document for the sample: {len(documents_paths)}")
    rows = [] 
    
    for document_path in documents_paths:
        filename = document_path.name.replace("_structured.json", ".txt")
        with open(RAW_TRAIN_DIR / filename) as f:
            full_doc = f.read()
        with open(document_path, "r") as f:
            data = json.load(f)

            row = {
                "messages": [
                {
                "role": "user",
                "content": PROMPT.format(decision_text=full_doc),
                },
                {
                "role": "assistant",
                "content": data["structured_sentences"]
                }]
            }
            rows.append(row)
    
    with open(DEST_TRAIN_FILE, "w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("Done! annotated_full_doc_decisions.jsonl")
    print(DEST_TRAIN_FILE)

if __name__ == "__main__":
    main()
