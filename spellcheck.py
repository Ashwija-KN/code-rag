import difflib
import re

from textutils import stem


def vocabulary(chunks):
    words = set()
    for c in chunks:
        text = c["name"] + " " + c["text"]
        text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
        words.update(w.lower() for w in re.findall(r"[A-Za-z]{3,}", text))
    return words


def suggest(question, chunks):
    vocab = vocabulary(chunks)
    stems = {stem(w) for w in vocab}
    vocab_list = sorted(vocab)

    fixed = []
    changed = False
    for word in question.split():
        core = re.sub(r"[^A-Za-z]", "", word).lower()
        if len(core) >= 5 and "_" not in word and stem(core) not in stems:
            match = difflib.get_close_matches(core, vocab_list, n=1, cutoff=0.8)
            if match:
                fixed.append(match[0])
                changed = True
                continue
        fixed.append(word)

    return " ".join(fixed) if changed else None