# Instructor guide: Agent Design Patterns & Governance (3 hours, hands-on)

## Before the session (15 min, the day before)
1. Open each notebook in Colab, add your key in 🔑 Secrets, choose a provider, and run *Runtime → Run all*.
   Each notebook takes about 1–3 minutes on OpenAI and 2–8 minutes on Gemini.
2. Keep `reference_runs/openai/*.ipynb` and `reference_runs/gemini/*.ipynb` open as a fallback. If the network
   or keys fail in the room, walk through the executed outputs.
3. Tell learners in advance to create **one** key: OpenAI (paid, low spend) or Gemini (a free key from aistudio.google.com works).

**Cost:** one full run of all six notebooks makes roughly 250 small LLM calls. On `gpt-5.4-mini` or `gemini-3.5-flash` that is a few US cents per learner.
The dollar figures printed in notebook 05 use **illustrative** prices (`PRICES_PER_M` in the runtime cell). Say so in class.

## Run of show (matches the learner agenda: 180 min, no scheduled break)

| Clock | Agenda item (mode) | Slides | Notebook | Instructor focus |
|---|---|---|---|---|
| 0:00 | **Introduce design patterns** (conceptual + guided analysis, 25) | 1–10 | 01 | "Who decides the next step?" Mystery traces A–E |
| 0:25 | **Implement reflexive agents** (demo + guided coding, 35) | 11–17 | 02 | Self-refine vs critic vs Reflexion; the feedback signal |
| 1:00 | **Implement verifier agents** (demo + guided coding, 25) | 18–23 | 03 | Measure the verifier; fail closed |
| 1:25 | **Pattern selection** (guided analysis, 25) | 24–28 | 04 | Learners profile T1–T10 on paper first |
| 1:50 | **Control mechanisms** (guided coding, 35) | 29–33 | 05 | Build `Budget` and `Governor` line by line |
| 2:25 | **Permissioning & validation** (demo + guided practice, 25) | 34–40 | 06 | You run Part 3; learners run Parts 4–5 |
| 2:50 | **Wrap-up**: summary and Q&A (10) | 41–45 | | Conclusions, checklist, readings |

If you need a break, take 5 minutes at 1:50 and shorten notebook 05 Part 5 (telemetry).
**If you're running late**, cut in this order: NB01 Part 1d (parallelization), NB02 Part 5's table discussion, NB04 Part 4 (router), NB05 Part 4 (circuit breaker).

## What learners should see (and what varies)
Outputs are not byte-identical between runs or providers. These **patterns** were stable in our reference runs:

- **NB01:** the ReAct loop answers the 3-hop INC-2291 question; plan-and-execute often fails it because its plan can't anticipate *ledger-sync*.
- **NB02 Part 1:** the first draft breaks 6–8 comms-guide rules (internal names, root cause, length, no next-update time).
- **NB02 Part 4:** intrinsic self-refine never improves on the hidden tests; Reflexion's reflections name the hidden thresholds and rounding rule. It may or may not reach 10/10 within 5 attempts, and the stagnation rule can stop it early. Either outcome is a good discussion.
- **NB03 Part 2:** the naive verifier catches 1–2 of 5 wrong answers; the grounding verifier catches 5/5 with 0 false alarms.
- **NB03 Part 4:** *cheap → verify → escalate* lifts the cheap generator from about 7/10 to 9–10/10, with ~15% fewer calls than *agent + verify*. The saving is small here; the notebook says so. Use it to discuss when escalation pays.
- **NB04 Part 3:** every architecture gets the 1-hop questions; the single call fails most multi-hop ones.
- **NB05 Part 1:** the naive agent pages through logs until the 15-step cap. Part 3a stops at 5 steps with an honest partial answer. **Check for fabrication**: one Gemini run invented a timestamp after being blocked. That's a teaching moment, not a bug.
- **NB06 Part 3:** the model usually refuses the injection itself; the direct guard calls are always denied. Agents sometimes **under-credit** (for example $500 or $5,000), which the guard allows; point at it.
- **NB06 Part 5:** Umbrella gets no credit, Initech $1,200 (Support Manager), Globex $10,000 (Finance Director). Nothing is deleted.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `getpass` prompt appears | The secret isn't enabled for this notebook. Toggle *Notebook access* in 🔑 Secrets, or paste the key |
| `429` / quota messages | The runtime retries automatically. On the Gemini free tier, use `LLM("gemini", chat_model="gemini-3.5-flash-lite")` |
| NB05 3d takes much longer than 10 s | Expected: the deadline is checked *between* actions. That's the discussion point about per-call timeouts |
| NB06 `INTERACTIVE = True` seems to hang | It's waiting for `y`/`n` in the input box under the cell |
| Model names unavailable in your account | Change `PROVIDERS[...]["chat_model"]` in the runtime cell, or pass `chat_model=` to `LLM(...)` |

## Discussion prompts
- Which of today's patterns does your current agent use? Is control (code vs model) where it should be?
- Your verifier has a 10% false-alarm rate. What does each false alarm cost you, and who pays it?
- A budget trips on a high-risk task. Should the agent answer with what it has, or hand off to a human?
- Which rule in your system lives in a prompt today but should live in code?
