from transformers import pipeline

clf = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
)

examples = [
    "This module is surprisingly useful.",
    "This will confirm the meeting for tomorrow morning at 11:30 a.m. CST in Conference Room 50M03.",
    "Please be advised that the KeySpan Energy Delivery deadline for September enrollments is Tuesday, August 21, 2001.",
    "Attached is the first draw request, I will need some of these funds immediately.",
]

for text in examples:
    result = clf(text, truncation=True)
    print(f"{result[0]['label']:>8} ({result[0]['score']:.3f})  {text[:80]}")
