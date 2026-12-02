import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from load_corpus import ds, documents

if len(sys.argv) < 2:
    print('Usage: python3 baseline_search.py "your query"')
    sys.exit(1)

query = " ".join(sys.argv[1:])

# Vectorizar el corpus y la consulta con el mismo TfidfVectorizer
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)
query_vec = vectorizer.transform([query])

# Calcular similitud coseno y obtener los 5 índices con mayor puntaje
scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
top_indices = scores.argsort()[::-1][:5]

print(f'\nQuery: "{query}"')
for rank, idx in enumerate(top_indices, start=1):
    # int(idx) evita errores al indexar un dataset de Hugging Face con numpy.int64
    row = ds[int(idx)]
    subject = row["subject_line"].strip().replace("\n", " ")
    snippet = " ".join(row["email_body"].split())[:120]
    print(f"{rank}. (score {scores[idx]:.3f}) [{subject}] {snippet}...")
