import sys
import ollama

query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Explain TF-IDF in two sentences."
response = ollama.chat(
    model="qwen2.5:1.5b",
    messages=[{"role": "user", "content": query}],
)
print(response["message"]["content"])