# Week 1 Notes

## TF-IDF Baseline Queries (for Week 6 comparison)

### Good Query
- **Query:** "conference room meeting tomorrow"
- **Observation:** Strong lexical match (scores 0.358 to 0.446). All top 5 results are actual emails scheduling or confirming meetings in conference rooms, including dates and locations.

### Bad Query
- **Query:** "urgent deadline payment overdue"
- **Observation:** Poor intent matching. Because TF-IDF matches isolated high-IDF keywords rather than combined meaning, rank 1 (0.404) is an urgent committee notice unrelated to payments, rank 2 (0.211) is a regular payment schedule, and ranks 3 to 5 (0.159 to 0.188) are energy pipeline deadline extensions. None actually describe an overdue payment.

## LLM Time Capsule (for Week 5 RAG comparison)

- **Model:** `qwen2.5:1.5b` (via Ollama)
- **Question:** "In the internal email about the RisktRAC: Managing Books and Portfolios meeting on February 5, 2002, what time was the meeting scheduled and in which conference room was it held?"
- **Model Answer (no RAG):**
  > To determine the scheduled time and the conference room where the RisktRAC: Managing Books and Portfolios meeting was held on February 5, 2002, I would need to refer to the specific internal email document or the meeting minutes. However, since I don't have access to the original text, I can't provide the exact details of the time and location from memory.
  >
  > If you have access to the email or the meeting minutes, you can find the exact information there. Alternatively, you could check the company's official records or archives for this specific meeting's details.
- **Expected Ground Truth (from corpus):** 2:00 PM–3:00 PM (GMT-06:00) Central Time, in conference room ECS 5075.
