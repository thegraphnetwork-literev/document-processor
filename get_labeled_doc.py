import json
path_file = "./data/external/3396469__ACJC_385_2025__chambre_civile_structured.json"
with open(path_file, 'r') as f:
    reader = json.load(f)

rows = []
for section, sentences in reader['structured_sentences'].items():
    for sentence in sentences:
        row = {'text': sentence.strip(), 'label': section}
        rows.append(row)

with open("validation_file.jsonl", "w", encoding='utf-8') as out:
    for row in rows:
        out.write(json.dumps(row, ensure_ascii=False) + '\n')

print('Done! validation_file.jsonl')