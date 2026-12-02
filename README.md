# Email/Message Organizer

An application to classify emails by topic or intent, extract action items and entities, and search past messages semantically.

## Corpus
- **Source:** [Yale-LILY/aeslc on Hugging Face](https://huggingface.co/datasets/Yale-LILY/aeslc)
- **Size:** 18,302 documents (14,436 in train split)
- **Why I chose it:** It contains real corporate Enron emails with clean, separate `email_body` and `subject_line` columns, making it well-suited for semantic search, entity extraction, and action-item detection without heavy preprocessing.

## Setup
~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~

## Week 1 Progress
*(To be completed at the end of Week 1)*
