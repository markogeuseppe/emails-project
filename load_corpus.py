from datasets import load_dataset

# Load the training split from Hugging Face
ds = load_dataset("Yale-LILY/aeslc", split="train")

# Filter empty emails on the dataset itself so that ds and documents indexes always match
ds = ds.filter(lambda row: row["email_body"] is not None and len(row["email_body"].strip()) > 0)

# List of texts to be used for TF-IDF and embeddings
documents = list(ds["email_body"])

# Basic statistics (simple tokenization by spaces, standard for this quick check)
num_docs = len(documents)
total_tokens = sum(len(doc.split()) for doc in documents)
avg_tokens = total_tokens / num_docs

print(f"Loaded {num_docs} documents")
print(f"{num_docs} documents, {total_tokens} tokens, {avg_tokens:.0f} tokens/doc on average")
