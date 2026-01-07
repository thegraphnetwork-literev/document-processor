import re
import json
# List of French abbreviations that should not be seen as sentence boundaries
abbreviations = [
    r"art", r"n°", r"al", r"cf", r"ch", r"env", r"etc", r"ex", r"vs", r"p", r"pp", r"av", r"s", r"ss", r"no", r"m",
    r"me", r"mme", r"dr", r"sci", r"prof", r"mr", "ms", "ing"
]
# Dynamic regex fragment for (abbreviation.)
abbrev_pattern = r"(?:%s)\." % "|".join(abbreviations)

def legal_sentence_split(text):
    # Normalize whitespace
    text = re.sub(r'[\u00a0\t]', ' ', text)
    text = re.sub(r'\r\n?', '\n', text)
    
    # Protect abbreviations by replacing them temporarily
    protected = {}
    def protect_abbrev(m):
        key = f"§§{len(protected)}§§"
        protected[key] = m.group()
        return key
    text = re.sub(abbrev_pattern, protect_abbrev, text, flags=re.IGNORECASE)

    # Protect enumerations (e.g., "ch. 1.", "art. 24.")
    enum_pattern = r"(\b(?:ch|art|al)\.\s*\d+)\."
    text = re.sub(enum_pattern, lambda m: m.group(1) + "§ENUM§", text, flags=re.IGNORECASE)

    # Split on sentences: "." or "!", or "?", followed by whitespace/newline and uppercase, but not for protected enums/abbrv
    sentence_regex = re.compile(
        r'(.*?[\.\?!…§ENUM§])(?:(?=\s+[A-ZÉÈÎÔÂÙÎË{«)])|(?=\n+)|$)', re.DOTALL)
    raw_sentences = [s.group(0) for s in sentence_regex.finditer(text) if s.group(0).strip()]

    # Restore abbreviations and enumerations, clean whitespace
    processed = []
    for sent in raw_sentences:
        sent = sent.replace('§ENUM§', '.')
        # Restore protected abbreviations
        for k, v in protected.items():
            sent = sent.replace(k, v)
        sent = sent.strip()
        if sent:
            processed.append(sent)

    # Remove purely empty or whitespace lines
    return [s.strip() for s in processed if s.strip()]


# EXAMPLE USAGE:
if __name__ == "__main__":

    MAX_LEN = 10
    with open('./adm_doc.txt', 'r') as f:
        text = f.read()
   
    sentences = legal_sentence_split(text)
    #print(sentences)
    cleaned_sentences = []
    buffer =[]
    for sentence in sentences:
        if len(sentence) <= MAX_LEN:
            buffer.append(sentence)
        else:
            if buffer:
                # Prepend short strings to the large one
                sentence = ' '.join(buffer) + " " + sentence
                buffer = []
            cleaned_sentences.append(sentence)
    # handle trailing shorts if wanted:
    if buffer:
        cleaned_sentences.extend(buffer)
    print(cleaned_sentences)
    with open('lst.json', 'w') as f:
        f.write(json.dumps(cleaned_sentences, ensure_ascii=False, indent=2))
