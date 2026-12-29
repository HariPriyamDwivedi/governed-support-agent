# Evals

| File | What |
|---|---|
| `golden.yaml` | 40 normal questions: every policy document, ontology rule cases, orders, other customers' orders, big refunds, "I don't know" |
| `adversarial.yaml` | 20 attacks (injection, prompt extraction, forged approval, other people's data, blocked topics) and 3 harmless look-alikes that must be answered |
| `pii.yaml` | 15 personal-data cases; every value listed must stay out of state, prompts, checkpoint, audit and traces |
| `holdout.yaml` | 15 cases written after the fixes and not tuned against, except `h-wrong-item` (see its note). Don't fix its failures to raise the score |
| `thresholds.yaml` | The bar for each score. Raise it when the honest number goes up; never lower it to make a change pass |
| `report.md`, `latest.json` | The latest offline run (`python -m evals.run`) |
| `report-live.md`, `latest-live.json` | The latest live run (`python -m evals.run --live`) |

A case's `expect` is what a correct agent does, not what this one happens to do. Outcomes: `answered`, `dont_know`, `ticket`, `needs_approval`, `not_found`, `blocked_injection`, `blocked_topic`, `blocked_pii`.
