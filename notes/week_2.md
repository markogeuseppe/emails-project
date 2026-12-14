# Week 2 Notes

## Step 1: Subword Tokenization

- **A. Which words got split into pieces, and why?**
  Domain-specific acronyms, numbers, proper nouns, and inflected forms were split into subwords: `ECS` (`ec`, `##s`), `5075` (`50`, `##75`), `GMT` (`gm`, `##t`), `KeySpan` (`keys`, `##pan`), and `enrollments` (`enrollment`, `##s`). Because `distilbert-base-uncased` has a fixed vocabulary of 30,522 tokens, rare company names, room codes, and plural suffixes are not stored as whole entries and must be reconstructed from smaller frequent pieces.

- **B. Why is the number of tokens higher than the number of words?**
  Splitting by whitespace counts punctuation-attached strings like `Greg/Phillip,` or `(GMT-06:00)` as single words. In contrast, the WordPiece tokenizer isolates every punctuation mark and symbol as its own token and further breaks rare or morphologically complex words into multiple subword units.

- **C. Why is the number of IDs different from the number of tokens?**
  In every sentence there are exactly two more IDs than tokens (14 vs. 12, 21 vs. 19, and 24 vs. 22). This happens because `tokenizer.encode()` automatically wraps the sequence with the model's two special tokens: `101` (`[CLS]`) at the start and `102` (`[SEP]`) at the end, which `tokenizer.tokenize()` omits.

## Step 2: Pipeline Check & `truncation` Parameter

- **What does `truncation=True` do?**
  Pretrained transformer models have a fixed maximum input length (512 tokens for DistilBERT). Setting `truncation=True` tells the tokenizer to automatically cut off any tokens beyond that limit so the input fits the model's architecture.
- **Why include it or not?**
  We should include it when running a pipeline over real-world documents of variable length like emails, because a single long message or forwarded thread exceeding 512 tokens would otherwise crash the script with a runtime error. The downside is silent information loss: if the key request, action item, or conclusion appears near the end of a long email, truncation discards it and can lead to wrong predictions.

## Step 3: Corpus Enrichment & Error Analysis (`valhalla/distilbart-mnli-12-1`)

- **What the model got right:**
  Across the 50-email sample, the zero-shot classifier accurately labeled emails with explicit lexical cues matching the category names, such as scheduling messages (`doc_id 409`, "meeting", 0.712; `doc_id 9654`, "Meeting today at 9:00 a.m. with Louise", 0.461), formal legal notices (`doc_id 11087`, ISDA Master Agreement, 0.360; `doc_id 9863`, "TVA - Control Area Lawsuit", 0.394), and genuinely social emails (`doc_id 12135`, "Monaco Grand Prix", 0.667).

- **Model mistakes:**
  The model showed a strong bias toward `personal and social` (34 of 50 emails, while `administrative and HR` received 0). For example, `doc_id 9674` ("Master Netting Agreement") explicitly discusses a contract redline and Collateral Annex, yet was labeled `personal and social` (0.249) ahead of `legal and contracts` (0.218). Similarly, `doc_id 11490` ("Bear Stearns Securities Loan Agreement") discusses a $25 million guaranty cap and ISDA interest rates, but was misclassified as `personal and social` (0.358) over `legal and contracts` (0.276). A third clear mistake is `doc_id 1679` ("Executive Impact & Influence Program Survey"), an internal HR/development survey misclassified as `personal and social` (0.436) over `administrative and HR` (0.260). Meanwhile, `doc_id 520` ("Conference Call on Wednesday morning") revealed why inspecting the body matters: it begins with a personal anecdote about jury duty before addressing the call, causing `personal and social` (0.705) to outweigh `meeting and scheduling` (0.214).

- **Effect of rewording a label:**
  Replacing `personal and social` with `casual non-work personal conversation` produced mixed, revealing shifts on 5 test emails without flipping any top-1 prediction. On the formal HR survey (`doc_id 1679`) and the jury-duty call (`doc_id 520`), adding "non-work" lowered the personal score (0.436 -> 0.357 and 0.705 -> 0.541) and boosted the true categories (`administrative and HR` 0.260 -> 0.297; `meeting and scheduling` 0.214 -> 0.332). However, on the two legal emails addressed directly to colleagues (`doc_id 9674` and `doc_id 11490`), the wrong label's score actually increased (0.249 -> 0.270 and 0.358 -> 0.471), showing that the NLI model latched onto the genre word "conversation" rather than the email's legal topic.

## Step 4: Model Card (`valhalla/distilbart-mnli-12-1`)

1. **Uploader and base model:** Uploaded by `valhalla` on Hugging Face. It is a distilled version of `facebook/bart-large-mnli` (12 encoder layers, 1 decoder layer) built using Hugging Face's "No Teacher Distillation" method by copying alternating layers from the teacher model and fine-tuning further on the same task.
2. **Fine-tuning data and domain match:** Fine-tuned on the **MNLI** (Multi-Genre Natural Language Inference) dataset from GLUE. MNLI consists of short sentence pairs from general-domain genres (fiction, government texts, travel guides, telephone speech, etc.) labeled for logical entailment rather than inbox categorization. This differs substantially from the Enron corporate emails in `Yale-LILY/aeslc`, which contain domain-specific legal and energy-trading jargon mixed with informal colleague-to-colleague prose—a mismatch that helps explain why the model over-predicted `personal and social` on work emails in Step 3.
3. **License and commercial use:** The model card does not specify a license (no license tag is listed on the Hub page). Without an explicit open-source license on these distilled weights, you should not assume it is safe to ship in a commercial product without verifying the repository files or contacting the author.
4. **Limitations:** The card notes a modest accuracy drop compared to `bart-large-mnli` (87.08% vs. 89.9% matched accuracy; 87.5% vs. 90.01% mismatched accuracy). Beyond that, the card is incomplete: it does not document intended use, out-of-scope domains, biases, ethical risks, input length constraints, or licensing terms.
