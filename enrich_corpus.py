import csv
import os
import random
from transformers import pipeline

DEFAULT_LABELS = [
    "meeting and scheduling",
    "legal and contracts",
    "finance and energy trading",
    "administrative and HR",
    "personal and social",
]

_classifier = None


def get_classifier():
    """Load the zero-shot pipeline once and reuse it across calls."""
    global _classifier
    if _classifier is None:
        _classifier = pipeline(
            "zero-shot-classification",
            model="valhalla/distilbart-mnli-12-1",
        )
    return _classifier


def classify_email(text, candidate_labels=None):
    """Classify a single email text into one of the candidate categories."""
    if candidate_labels is None:
        candidate_labels = DEFAULT_LABELS

    clf = get_classifier()
    # Limit very long forwarded threads so CPU inference stays fast and within model limits
    result = clf(text[:2000], candidate_labels=candidate_labels)
    return {
        "label": result["labels"][0],
        "score": round(result["scores"][0], 4),
        "second_label": result["labels"][1],
        "second_score": round(result["scores"][1], 4),
    }


def main(sample_size=50, seed=42, output_path="results/enriched_emails.csv"):
    from load_corpus import ds, documents

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    random.seed(seed)
    sample_indices = random.sample(range(len(documents)), sample_size)

    rows = []
    label_counts = {}

    print(f"\nClassifying {sample_size} emails with valhalla/distilbart-mnli-12-1...")
    for count, idx in enumerate(sample_indices, start=1):
        body = documents[idx]
        subject = ds[idx]["subject_line"].strip().replace("\n", " ")
        snippet = " ".join(body.split())[:140]

        pred = classify_email(body)
        label = pred["label"]
        label_counts[label] = label_counts.get(label, 0) + 1

        rows.append(
            {
                "doc_id": idx,
                "subject_line": subject,
                "body_snippet": snippet,
                "predicted_label": label,
                "confidence": pred["score"],
                "second_label": pred["second_label"],
                "second_confidence": pred["second_score"],
            }
        )
        print(f"[{count:02d}/{sample_size}] {label:<26} ({pred['score']:.3f}) | {subject[:55]}")

    fieldnames = [
        "doc_id",
        "subject_line",
        "body_snippet",
        "predicted_label",
        "confidence",
        "second_label",
        "second_confidence",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} enriched emails to {output_path}")
    print("\nCategory distribution:")
    for lbl, cnt in sorted(label_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {lbl:<26}: {cnt}")


if __name__ == "__main__":
    main()
