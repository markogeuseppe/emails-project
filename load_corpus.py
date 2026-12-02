from datasets import load_dataset

# Cargar el split de entrenamiento desde Hugging Face
ds = load_dataset("Yale-LILY/aeslc", split="train")

# Filtrar correos vacíos sobre el propio dataset para que los índices de ds y documents coincidan siempre
ds = ds.filter(lambda row: row["email_body"] is not None and len(row["email_body"].strip()) > 0)

# Lista de textos que se usarán para TF-IDF y embeddings
documents = list(ds["email_body"])

# Estadísticas básicas (tokenización simple por espacios, estándar para este chequeo rápido)
num_docs = len(documents)
total_tokens = sum(len(doc.split()) for doc in documents)
avg_tokens = total_tokens / num_docs

print(f"Loaded {num_docs} documents")
print(f"{num_docs} documents, {total_tokens} tokens, {avg_tokens:.0f} tokens/doc on average")
