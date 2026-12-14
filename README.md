# Email/Message Organizer

An application to classify emails by topic or intent, extract action items and entities, and search past messages semantically.

## Corpus
- **Source:** [Yale-LILY/aeslc on Hugging Face](https://huggingface.co/datasets/Yale-LILY/aeslc)
- **Dataset Card:** See [DATASET_CARD.md](DATASET_CARD.md) for full documentation on structure, statistics, licensing, and biases.
- **Size:** 14,436 documents (train split; 1,706,788 tokens, ~118 tokens/doc on average)
- **Why I chose it:** It contains real corporate Enron emails with clean, separate `email_body` and `subject_line` columns, making it well-suited for semantic search, entity extraction, and action-item detection without heavy preprocessing.

## Setup
~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Week 1: corpus stats, TF-IDF baseline search, and local LLM check
python3 load_corpus.py
python3 baseline_search.py "conference room meeting tomorrow"
python3 llm_check.py

# Week 2: tokenization, sentiment pipeline check, and zero-shot corpus enrichment
python3 tokenizer_check.py
python3 pipeline_check.py
python3 enrich_corpus.py
~~~

## Week 1 Progress
This week I set up the GitHub repository, configured a Python virtual environment, implemented a corpus loader (`load_corpus.py`), built a TF-IDF cosine similarity search baseline (`baseline_search.py`), and connected a local Ollama model (`qwen2.5:1.5b`) via Python (`llm_check.py`). I chose the `Yale-LILY/aeslc` dataset (14,436 corporate emails in the train split) because it provides clean, separate `email_body` and `subject_line` columns directly in Parquet format, whereas the first Enron datasets I inspected on Hugging Face were wrapped in Llama-2 fine-tuning prompts or lacked separate metadata. During setup, I also ran into a GitHub authentication error (`403 Permission denied` / `Invalid username or token`) when pushing to the remote repository, which I resolved by generating a classic Personal Access Token with the `repo` scope. Finally, I recorded good and bad TF-IDF baseline queries along with a local LLM time capsule in `notes/week_1.md` to benchmark against semantic search and RAG in upcoming weeks.

## Week 2 Progress
This week I inspected WordPiece subword tokenization with `distilbert-base-uncased` (`tokenizer_check.py`), tested the `sentiment-analysis` pipeline (`pipeline_check.py`), and enriched a 50-email sample of my corpus using `zero-shot-classification` with `valhalla/distilbart-mnli-12-1` (`enrich_corpus.py`), saving the predictions to `results/enriched_emails.csv`. A concrete finding from the enriched sample is that the zero-shot model heavily over-predicted `personal and social` (34 of 50 emails, with 0 predictions for `administrative and HR`), misclassifying formal legal contract emails and an internal HR survey while correctly capturing explicit scheduling and social messages. A specific issue I encountered was label-wording sensitivity combined with domain mismatch: rewording `personal and social` to `casual non-work personal conversation` improved scores on the HR survey, but actually worsened predictions on two legal emails addressed directly to colleagues because the MNLI-trained model latched onto the genre word "conversation" rather than the legal topic. I also documented the model card limitations (including missing license metadata) in `notes/week_2.md` and wrote the full corpus documentation in `DATASET_CARD.md`.
