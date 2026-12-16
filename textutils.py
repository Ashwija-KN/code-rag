import re


def stem(word):
    if word.endswith("ss") or len(word) <= 3:
        return word
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word


def tokenize(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    words = re.findall(r"[A-Za-z0-9]+", text)
    return [stem(w.lower()) for w in words]