from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

sentences = [
    "Greg/Phillip, Attached is the Grande Communications Service Agreement.",
    "Where: ECS 5075 conference room (GMT-06:00) Central Time.",
    "Please be advised that the KeySpan Energy Delivery deadline for September enrollments is Tuesday, August 21, 2001.",
]

for text in sentences:
    words = text.split()
    tokens = tokenizer.tokenize(text)
    ids = tokenizer.encode(text)
    print(f"'{text}'")
    print(f"{len(words)} words -> {len(tokens)} tokens: {tokens}")
    print(f"ids: {ids}")
    print(f"Vocabulary size: {tokenizer.vocab_size}\n")
