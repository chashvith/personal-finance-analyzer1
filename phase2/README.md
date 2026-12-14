# Phase 2: Offline Knowledge-Based Personal Finance Chatbot (BCS515B)

This folder contains the **Phase 2** starter architecture for the **Personal Finance Analyzer** domain, built with zero LLM / AI API calls so it runs 100% offline.

## Folder Structure

- [`intent.py`](intent.py) — Offline intent recognition (`scikit-learn` TF-IDF + cosine similarity) and regex slot extraction (`category`, `merchant`, `month`, `amount`).
- [`kb.py`](kb.py) — `Rule` and `KnowledgeBase` classes, `facts_from_chat_tools()` adapter for Phase 1 CSV/statement data, 4 starter sample facts/rules, and the `DOMAIN_RULES` list for your 15+ domain rules.
- [`engine.py`](engine.py) — Starter skeleton for `unify()`, `forward_chain()`, and `backward_chain()`, plus provided helpers (`is_variable`, `apply_subst`, `eval_builtin`, `ProofStep`, `ProofResult`).
- [`dialogue.py`](dialogue.py) — Stateful conversation manager with follow-up questions for missing slots and `"Why?"` proof-tree formatting.
- [`cli.py`](cli.py) — Offline terminal chatbot.
- [`ui.py`](ui.py) — Offline Streamlit UI.
- [`run_queries.py`](run_queries.py) — Runs the 10 test queries and reports response times.

## Student Checklist (Per Section 7 & Section 8)

1. Implement `unify()`, `forward_chain()`, and `backward_chain()` in `phase2/engine.py`.
2. Write at least **15 domain rules** in `DOMAIN_RULES` inside `phase2/kb.py`.
3. Test your engine with `pytest` and `python3 -m phase2.run_queries`.
4. Fill in the 10-query comparison table (Phase 1 vs. Phase 2), draw the 3 proof trees (Forward, Backward, Resolution/CNF), and include the AI-use declaration in your report.

## How to Run (Offline)

### Terminal CLI
```bash
# Using the 4-fact sample KB:
python3 -m phase2.cli

# Using your CSV statement data:
python3 -m phase2.cli --csv data/synthetic_labeled.csv
```

### Streamlit UI
```bash
streamlit run phase2/ui.py
```

### 10-Query Test Runner
```bash
python3 -m phase2.run_queries
```

### Unit Tests
```bash
python3 -m pytest tests/test_phase2.py
```
