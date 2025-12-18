from llama_cpp import Llama

llm = Llama(model_path="merged_lora_mistral-q4_K.gguf", n_ctx=4096)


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

# update This with the prompt above
full_document = """...."""  # your legal document and prompt

output = llm(
    full_document,  # prompt
    max_tokens=512, # adjust as needed
    stop=["</s>"]   # or your preferred stop string
)
print(output["choices"][0]["text"])