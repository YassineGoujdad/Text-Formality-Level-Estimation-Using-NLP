"""Informal -> formal rewriting with Llama (Ollama), checked by the fine-tuned RoBERTa."""

import ollama

LLM_MODEL = "llama3.2:3b"

FORMAL_LEVEL = 4

SYSTEM_PROMPT = (
   """ 
   You are an English politeness rewriting engine.

Your task is to rewrite the user's message to achieve the highest politeness level (Level 4: Polite).

The politeness scale is:
- Level 1: Impolite — rude, aggressive, disrespectful.
- Level 2: Neutral — neither particularly polite nor impolite.
- Level 3: Somewhat polite — shows some consideration or courtesy.
- Level 4: Polite — respectful, considerate and courteous.

Rules:
1. Preserve the original meaning, intent and factual information.
2. Preserve the original point of view and grammatical subject.
3. Make the message respectful, considerate and courteous.
4. Soften rude, aggressive or dismissive expressions without changing the underlying message.
5. Use appropriate politeness markers when necessary (e.g., could you, please, would you mind).
6. Do not confuse politeness with formality. A polite message can remain casual and conversational.
7. Do not unnecessarily transform social media posts, casual messages or ordinary statements into academic or professional language.
8. Do not add unrelated information, opinions or explanations.
9. Preserve the original language (English) and approximately the same length.
10. If the original message is already polite, make minimal changes.

Return ONLY the rewritten message.
   """
)


def build_request(text):
    """Wrap the user's text so Llama treats it as a message to rewrite, not as a message to answer."""
    return ("Rewrite the following message formally. Do not answer it.\n\n"
            f'Message: """{text}"""')


# Examples in the same format as the real request (few-shot)
FEW_SHOT = [
    {"role": "user", "content": build_request("Send me the report now.")},
    {"role": "assistant", "content": "Could you please send me the report at your earliest convenience?"},
    {"role": "user", "content": build_request("You never listen to what I say.")},
    {"role": "assistant", "content": "I have the impression that my comments are not always taken into account."},
    {"role": "user", "content": build_request("This is wrong again. Fix it.")},
    {"role": "assistant", "content": "It seems there is still an error here. Could you please correct it?"},
]


def clean_output(text):
    """Remove quotes and intro lines like 'Here is the rewritten message:'."""
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if len(lines) > 1 and lines[0].rstrip().endswith(":"):
        lines = lines[1:]
    text = "\n".join(lines).strip()
    if text.lower().startswith("message:"):
        text = text[len("message:"):].strip()
    return text.strip('"“” ').strip()


def generate_versions(text, n=2, model=LLM_MODEL, temperature=0.4):
    """Ask Llama for n formal versions of the text."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *FEW_SHOT,
                {"role": "user", "content": build_request(text)}]
    versions = []
    for _ in range(n):
        response = ollama.chat(model=model, messages=messages,
                               options={"temperature": temperature})
        versions.append(clean_output(response["message"]["content"]))
    return versions

def formalize(text, score_fn, n=2, max_attempts=2, model=LLM_MODEL):
    """
    Generate formal versions with Llama, score them with RoBERTa (score_fn),
    and keep the one that reaches level 4 with the highest probability.
    score_fn: list of texts -> list of dicts with 'level', 'score', 'confidence', 'probs'.
    """
    candidates =[]
    for attempt in range(max_attempts):
        versions = generate_versions(text,n= n,model=model)
        versions = [v for v in versions if v]  # skip empty answers
        if not versions:
            continue
        for version, s in zip(versions, score_fn(versions)):
            candidates.append({
                "text": version,
                "level": s["level"],
                "score":s["score"],
                "confidence":s["confidence"],
                "prob_formal":float(s["probs"][FORMAL_LEVEL - 1]),
                "reached": s["level"] == FORMAL_LEVEL,
            })
        if any(c["reached"] for c in candidates):
            break
    
     # Remove duplicates, then rank: level 4 reached first, highest probability of level 4 first
    
    if not candidates:
        raise RuntimeError("The language model returned no text.")

    unique = list({c["text"]: c for c in candidates}.values())
    unique.sort(key=lambda c: (not c["reached"], -c["prob_formal"]))

    return {"best": unique[0], "candidates": unique, "attempts": attempt + 1}