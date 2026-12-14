# Phase 2 Assignment Report

## 1. Implementation summary

Phase 2 is an offline finance chatbot using TF-IDF intent matching, a first-order logic knowledge base, forward chaining, backward chaining, and proof-tree explanations. The engine includes structural unification with an occurs check, variable standardization between rule invocations, built-in numeric comparisons, and a depth limit for backward proofs.

The knowledge base contains four starter rules and 19 additional domain rules. The additional rules cover category spend and activity, budget overruns, anomaly review, income and spending thresholds, savings rates, subscriptions, and forecast comparisons. Thresholds are stated in each rule description and are illustrative heuristics, not financial advice.

## 2. Ten-query comparison

The comparison uses `data/synthetic_labeled.csv` and the default Phase 2 budgets. Phase 1 results are from the existing deterministic `app.chatbot.rule_based()` path (no external AI call); Phase 2 results are from `phase2.run_queries`. The Phase 1 spending/savings tools use the full available history unless a period is specified, while Phase 2 builds facts for the latest month (`2026-10`). Therefore, totals and savings figures are not a same-period numerical benchmark.

| #   | Query                                       | Phase 1 rule-based assistant                                                                       | Phase 2 logic assistant                                                                |
| --- | ------------------------------------------- | -------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| 1   | How much did I spend on Groceries?          | ₹122,486 across 258 transactions (all available history).                                          | ₹10,254.04 for the latest month.                                                       |
| 2   | Am I over budget on Groceries?              | Shows the category budget status for `2026-10`.                                                    | Yes; derives `over_budget(Groceries)` from spend ₹10,254.04 and limit ₹7,000.          |
| 3   | Did my Groceries expenses exceed the limit? | Routes to a spending summary and reports ₹122,486; it does not perform the requested budget check. | Yes; recognizes the paraphrase and proves `over_budget(Groceries)`.                    |
| 4   | Am I within budget on Groceries?            | Shows the category budget status for `2026-10`.                                                    | No; ₹10,254.04 exceeds the ₹7,000 limit.                                               |
| 5   | Is my savings rate healthy?                 | Reports an 18% rate over the available history.                                                    | No for `2026-10`; that month's rate does not meet the 20% starter-rule threshold.      |
| 6   | Is NETFLIX an active subscription?          | Lists detected recurring payments and their monthly commitment.                                    | Lists merchants proved active by the recurring-payment rule, including NETFLIX COM.    |
| 7   | Am I over budget?                           | Shows the budget status overview without asking which category to check.                           | Asks which category; after `Groceries`, proves it is over budget.                      |
| 8   | Why?                                        | Returns generic help text; it has no logic proof tree.                                             | Shows the R1 proof with the spend, budget, and numeric comparison premises.            |
| 9   | Is my data private and safe?                | Explains local/hosted storage and the AI-mode data disclosure.                                     | States Phase 2 runs locally and that prompts/transaction data do not leave the device. |
| 10  | Who won the cricket world cup in 2011?      | Returns generic assistant help text.                                                               | Refuses to guess because the question is outside the finance knowledge base.           |

One observed Phase 2 run averaged **1.11 ms** per listed query (the optional simulated follow-up is timed separately). This is a local synthetic-data demonstration, not a production latency benchmark.

## 3. Proof trees

All three trees use the sample facts `spent(Groceries, 8500)` and `budget_limit(Groceries, 7000)`. The comparison `gt(8500, 7000)` evaluates to true.

### A. Forward chaining

```text
R1_over_budget
├── spent(Groceries, 8500)                 [fact]
├── budget_limit(Groceries, 7000)           [fact]
└── gt(8500, 7000)                          [built-in: true]
    ⇒ over_budget(Groceries)
```

### B. Backward chaining

```text
Goal: over_budget(Groceries)
└── Match rule R1_over_budget
    ├── Prove spent(Groceries, 8500)        [fact]
    ├── Prove budget_limit(Groceries, 7000) [fact]
    └── Check gt(8500, 7000)                [built-in: true]
        └── Goal proved
```

### C. Resolution / CNF refutation

The rule

```text
(spent(c, s) ∧ budget_limit(c, l) ∧ gt(s, l)) → over_budget(c)
```

becomes the clause

```text
¬spent(c, s) ∨ ¬budget_limit(c, l) ∨ ¬gt(s, l) ∨ over_budget(c)
```

To prove the goal by refutation, add its negation and resolve with the ground premises:

```text
C1: ¬spent(c,s) ∨ ¬budget_limit(c,l) ∨ ¬gt(s,l) ∨ over_budget(c)
C2:  spent(Groceries,8500)
C3:  budget_limit(Groceries,7000)
C4:  gt(8500,7000)                         [true built-in]
C5: ¬over_budget(Groceries)                [negated goal]

C1 + C5 + substitutions c=Groceries, s=8500, l=7000
   → ¬spent(Groceries,8500) ∨ ¬budget_limit(Groceries,7000) ∨ ¬gt(8500,7000)
C2 resolves the first literal; C3 resolves the second; C4 resolves the last
   → □                                      [contradiction; goal proved]
```

## 4. AI-use declaration

GitHub Copilot was used as a coding assistant to help implement and test the Phase 2 inference engine and domain rules, and to draft this report. I understand the submitted implementation and can explain its logic and results.

## 5. Reproduction

From the repository root:

```bash
python3 -m pytest -q tests/test_phase2.py
python3 -m phase2.run_queries
```
