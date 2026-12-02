# Email/Message Organizer

An application to classify emails by topic or intent, extract action items and entities, and search past messages semantically.

## Corpus
- **Source:** [Yale-LILY/aeslc on Hugging Face](https://huggingface.co/datasets/Yale-LILY/aeslc)
- **Size:** 14,436 documents (train split; 1,706,788 tokens, ~118 tokens/doc on average)
- **Why I chose it:** It contains real corporate Enron emails with clean, separate `email_body` and `subject_line` columns, making it well-suited for semantic search, entity extraction, and action-item detection without heavy preprocessing.

## Setup
~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Load corpus and print statistics
python3 load_corpus.py

# Run TF-IDF baseline search
python3 baseline_search.py "conference room meeting tomorrow"

# Check local LLM (requires Ollama running with qwen2.5:1.5b)
python3 llm_check.py
~~~

## Week 1 Progress
This week I set up the GitHub repository, configured a Python virtual environment, implemented a corpus loader (`load_corpus.py`), built a TF-IDF cosine similarity search baseline (`baseline_search.py`), and connected a local Ollama model (`qwen2.5:1.5b`) via Python (`llm_check.py`). I chose the `Yale-LILY/aeslc` dataset (14,436 corporate emails in the train split) because it provides clean, separate `email_body` and `subject_line` columns directly in Parquet format, whereas the first Enron datasets I inspected on Hugging Face were wrapped in Llama-2 fine-tuning prompts or lacked separate metadata. During setup, I also ran into a GitHub authentication error (`403 Permission denied` / `Invalid username or token`) when pushing to the remote repository, which I resolved by generating a classic Personal Access Token with the `repo` scope. Finally, I recorded good and bad TF-IDF baseline queries along with a local LLM time capsule in `notes/week_1.md` to benchmark against semantic search and RAG in upcoming weeks.
