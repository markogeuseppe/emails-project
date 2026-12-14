# Dataset Card: Yale-LILY/aeslc (Enron Email Subject Line Corpus)

## Description
The Annotated Enron Subject Line Corpus (`aeslc`) is a collection of real English corporate email messages sent and received by employees of Enron Corporation, primarily around 2000–2002. Originally curated for email subject-line generation, the corpus covers business operations in the US energy and financial trading sector (meetings, legal contracts, power/gas deals, HR notices) mixed with everyday workplace and personal correspondence.

## Source & Licensing
- **Original source:** [Yale-LILY/aeslc on Hugging Face](https://huggingface.co/datasets/Yale-LILY/aeslc), introduced in Zhang & Tetreault (ACL 2019), *"This Email Could Save Your Life: Introducing the Task of Email Subject Line Generation"* ([arXiv:1906.03497](https://arxiv.org/abs/1906.03497)).
- **License:** Listed as `unknown` (`More Information Needed`) on the Hugging Face dataset card.
- **Why I am allowed to use it:** The underlying Enron emails were released into the public record by the U.S. Federal Energy Regulatory Commission (FERC) during its federal investigation and have been widely distributed for non-commercial academic NLP research. Using this dataset is appropriate for university coursework and prototyping, though it should not be redistributed in a commercial product without clarifying upstream licensing and privacy constraints.

## Structure
All splits share the same two string columns:
- `email_body`: The main body text of the email (character lengths range from ~93 to ~39k characters in the `train` split).
- `subject_line`: The original human-written subject line of the email (1 to 117 characters).

In this project (`load_corpus.py`), **`email_body`** is used as the `documents` list for search and classification, while `subject_line` is preserved in `ds` as metadata for display and manual error inspection.

## Size & Statistics
- **Total splits on Hugging Face:** 18,302 emails (`train`: 14,436; `validation`: 1,960; `test`: 1,906).
- **Subset used in this project (`train` split):**
  - **Documents:** 14,436
  - **Total tokens (whitespace-split):** 1,706,788
  - **Average length:** ~118 tokens/document

## Collection & Processing
- **Original collection:** Extracted by Yale LILY Lab researchers from the public Enron Email Corpus, filtering messages to build clean `(email_body, subject_line)` pairs for headline/subject generation (the Hugging Face card notes that full curation details are documented in the 2019 ACL paper rather than on the Hub page itself).
- **Local processing:** In `load_corpus.py`, I load the `train` split directly from Hugging Face Parquet files and filter out any rows with missing or empty `email_body` strings (all 14,436 rows pass this filter). In `enrich_corpus.py`, I draw a reproducible random sample of 50 emails (`random.seed(42)`) and cap inputs at 2,000 characters for CPU zero-shot inference.

## Limitations & Biases
- **Over- and under-representation:** The corpus is heavily skewed toward US corporate employees (predominantly male executives and energy traders based in Houston, Texas) writing in American English (`en-US`) between 2000 and 2002. Non-US workplaces, other industries, modern communication styles, and other languages are virtually absent.
- **Noise and sensitive information:** Although cleaner than raw Enron dumps, the corpus still contains automated system notifications (e.g., MailSweeper quarantine alerts, bounced `qmail-send` errors, expense-approval reminders), promotional spam, typos, forwarded threads, and real personally identifiable information (names, phone numbers, home addresses, and partial account details).
- **What this data should not be used for:** It should not be used to train or validate production email classifiers for modern, multilingual, or non-corporate inboxes, nor deployed in privacy-sensitive commercial systems without PII scrubbing. As observed in Week 2 Step 3, classifying raw `email_body` text without `subject_line` also exposes models to mixed-register emails (personal anecdotes embedded in work threads and specialized legal/trading jargon), which caused `valhalla/distilbart-mnli-12-1` to misclassify legal agreements and HR surveys as `personal and social`.
