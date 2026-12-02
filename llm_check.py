import ollama

response = ollama.chat(
    model="qwen2.5:1.5b",
    messages=[{"role": "user", "content": "Explain TF-IDF in two sentences."}],
)
print(response["message"]["content"])
