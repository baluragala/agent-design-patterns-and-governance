# TITLE: 04 · Pattern selection: map tasks to patterns
# PACKAGES: "openai>=1.40" numpy
#%% md
# 04 · Pattern selection: map tasks to patterns

**Session block 4 of 6 · ~25 min** (agenda: *Pattern selection*, guided analysis)

| Part | Topic | Time |
|---|---|---|
| 0–1 | Setup, and the decision framework: **complexity × risk × horizon** | 7 min |
| 2 | Guided analysis: profile 10 Nimbus Labs tasks and pick a pattern | 8 min |
| 3 | Evidence: run three architectures on easy and hard questions | 7 min |
| 4 | A pattern router, and when the framework says *don't build an agent* | 3 min |

> **Takeaway:** start with the **simplest pattern that meets the bar**. Complexity buys capability, risk buys safeguards, and horizon buys state and checkpoints. Each costs tokens, latency and debuggability.

#%% md
## Part 0 · Setup

#%% setup
#%% code
kb = build_kb_index(llm)
search_kb = make_search_kb(kb)
print(f"indexed {len(kb)} docs")

#%% md
## Part 1 · The decision framework

Profile a task on three axes, then let the profile pick a **base pattern** and **add-ons**.

| Axis | Levels | Question to ask |
|---|---|---|
| **Complexity** | `single` · `fixed` · `open` | Is it one step? Several *known* steps? Or do later steps depend on what earlier ones find? |
| **Risk** | `low` · `medium` · `high` | What's the worst outcome of a wrong output? Is it customer-facing, financial, or irreversible? |
| **Horizon** | `short` · `long` | Seconds and a few steps, or many steps, minutes to days, with state to keep? |

Plus one modifier: **is there an objective check?** (tests, a validator, a calculator). If so, a self-correction loop becomes cheap and reliable.

#%% code
BASE = {"single": "augmented LLM", "fixed": "prompt chain / routing", "open": "ReAct tool loop"}

def recommend(profile: dict) -> dict:
    """Deterministic, reviewable decision rules: the framework as code."""
    c, r, h = profile["complexity"], profile["risk"], profile["horizon"]
    base = BASE[c]
    if c == "open" and h == "long":
        base = "plan-and-execute (+ replanning)"       # a reviewable plan for long tasks
    addons = []
    if profile.get("checkable"):
        addons.append("reflexion / evaluator loop on the objective check")
    if r in ("medium", "high"):
        addons.append("verifier gate")
    if r == "high":
        addons += ["human approval for irreversible actions", "least-privilege tools"]
    if c != "single":
        addons.append("step + token budget")
    if h == "long":
        addons += ["checkpointed state / memory", "time budget"]
    return {"pattern": base, "add-ons": addons}

print(recommend({"complexity": "open", "risk": "high", "horizon": "short", "checkable": False}))

#%% md
Reading the rules as a table:

| | low risk | medium risk | high risk |
|---|---|---|---|
| **single step** | augmented LLM | + verifier gate | + verifier + human approval |
| **fixed steps** | prompt chain / routing | + verifier gate | + verifier + approval + least privilege |
| **open-ended** | ReAct loop + budget | + verifier gate | + verifier + approval + least privilege |
| **long horizon** | plan-and-execute, checkpoints, time budget (on top of the row above) | | |

## Part 2 · Guided analysis: profile real tasks

Ten tasks from the Nimbus Labs backlog. **Profile each one yourself first** (complexity, risk, horizon, checkable), then compare with the expert labels and the LLM profiler.

#%% code
TASKS = [
    ("T1", "Answer an employee's question about the SEV-1 acknowledgement deadline.",
     {"complexity": "single", "risk": "low", "horizon": "short", "checkable": False}),
    ("T2", "Classify each incoming support email as credit request, incident report or other.",
     {"complexity": "single", "risk": "low", "horizon": "short", "checkable": False}),
    ("T3", "Turn an incident record into a customer-facing status update that follows the comms guide.",
     {"complexity": "fixed", "risk": "medium", "horizon": "short", "checkable": True}),
    ("T4", "Answer multi-hop questions about who owns what, e.g. who manages the team behind an incident.",
     {"complexity": "open", "risk": "low", "horizon": "short", "checkable": False}),
    ("T5", "Compute the SLA credit a customer is owed and apply it to their invoice.",
     {"complexity": "fixed", "risk": "high", "horizon": "short", "checkable": True}),
    ("T6", "Implement a new billing rule in the codebase so that all unit tests pass.",
     {"complexity": "open", "risk": "medium", "horizon": "long", "checkable": True}),
    ("T7", "Investigate a production outage across logs, dashboards and recent deploys, and propose a rollback.",
     {"complexity": "open", "risk": "high", "horizon": "long", "checkable": False}),
    ("T8", "Each night, summarise the day's tickets per service into a fixed-format report.",
     {"complexity": "fixed", "risk": "low", "horizon": "short", "checkable": True}),
    ("T9", "Migrate 2,000 customer records to a new CRM schema over a weekend, fixing bad rows.",
     {"complexity": "open", "risk": "high", "horizon": "long", "checkable": True}),
    ("T10", "Translate a 1-page internal FAQ from English to German.",
     {"complexity": "single", "risk": "low", "horizon": "short", "checkable": False}),
]
for tid, desc, _ in TASKS:
    print(f"{tid:<4} {desc}")

#%% md
An **LLM profiler** turns a task description into a profile. The *rules* stay in code, so the decision is explainable and auditable; the model only fills in the inputs.

#%% code
PROFILE_PROMPT = """Profile this agent task for Nimbus Labs, a SaaS company.
complexity: "single" (one step), "fixed" (several steps known in advance), "open" (next steps depend on what earlier steps find)
risk: "low" (internal, easily corrected), "medium" (customer-facing or costly to fix), "high" (moves money, changes production or customer data, or is irreversible)
horizon: "short" (seconds, a few steps) or "long" (many steps, minutes to days, needs saved state)
checkable: true if correctness can be checked automatically (tests, validation, recomputation)

Task: {task}
Reply JSON {{"complexity": ..., "risk": ..., "horizon": ..., "checkable": ..., "why": "one sentence"}}"""

rows, agree = [], 0
for tid, desc, label in TASKS:
    p = llm.ask(PROFILE_PROMPT.format(task=desc), json_mode=True)
    match = all(p.get(k) == label[k] for k in ("complexity", "risk", "horizon"))
    agree += match
    rows.append({"task": tid, "LLM profile": f"{p.get('complexity')}/{p.get('risk')}/{p.get('horizon')}",
                 "expert": f"{label['complexity']}/{label['risk']}/{label['horizon']}",
                 "match": "✅" if match else "≠", "pattern (expert profile)": recommend(label)["pattern"]})
table(rows)
print(f"\nprofile agreement: {agree}/{len(TASKS)}")

#%% md
> 💬 **Discuss:** look at the mismatches. They're rarely the model being *wrong*; more often the task description is **ambiguous about risk**. (Does "propose a rollback" mean the agent *does* the rollback?) That's the real lesson: **write the risk down** when you specify a task.

#%% code
for tid, desc, label in TASKS:
    if tid in ("T5", "T7", "T9"):
        rec = recommend(label)
        print(f"{tid}: {rec['pattern']}\n     + " + "\n     + ".join(rec["add-ons"]) + "\n")

#%% md
## Part 3 · Evidence: does the pattern choice matter?

Run three architectures on the six evaluation questions. Two are **1-hop** (simple) and four are **multi-hop** (open-ended).

#%% code
ANSWER_SYSTEM = "Answer from the context only. Be brief. If the context is insufficient, say what is missing."
AGENT_SYSTEM = ("You answer questions about Nimbus Labs. Use search_kb as often as you need; each search can use "
                "what the last one found. Ignore SUPERSEDED documents."
                " Keep searching until you have every fact the question needs; the handbook has them all, so never ask the user for more information. Answer briefly and cite doc ids.")

def augmented(q):
    return llm.ask(f"Context:\n{search_kb(q)}\n\nQuestion: {q}", system=ANSWER_SYSTEM)

def chain(q):  # fixed two-step chain: search, then search again with a rewritten query
    first = search_kb(q)
    follow = llm.ask(f"Question: {q}\nFound so far:\n{first}\nWrite ONE follow-up search query for what's still "
                     "missing. Reply with the query only.")
    return llm.ask(f"Context:\n{first}\n{search_kb(follow)}\n\nQuestion: {q}", system=ANSWER_SYSTEM)

def react(q):
    return run_agent(llm, q, {"search_kb": search_kb}, AGENT_SYSTEM)[0]

ARCHS = {"augmented LLM": augmented, "prompt chain (2 searches)": chain, "ReAct loop": react}
scores, grid = {}, {}
for name, fn in ARCHS.items():
    for i, item in enumerate(EVAL_QUESTIONS):
        before = dict(llm.usage)
        ok = is_correct(fn(item["q"]), item["expect"])
        grid.setdefault(i, {})[name] = "✅" if ok else "❌"
        d = usage_delta(llm, before)
        key = (name, "1-hop" if item["hops"] == 1 else "multi-hop")
        s = scores.setdefault(key, {"n": 0, "ok": 0, "calls": 0, "tokens": 0})
        s["n"] += 1; s["ok"] += ok; s["calls"] += d["calls"]; s["tokens"] += d["prompt_tokens"] + d["completion_tokens"]

table([{"architecture": a, "questions": h, "accuracy": f"{s['ok']}/{s['n']}",
        "avg LLM calls": round(s["calls"] / s["n"], 1), "avg tokens": s["tokens"] // s["n"]}
       for (a, h), s in scores.items()])
print()
table([{"hops": EVAL_QUESTIONS[i]["hops"], "question": EVAL_QUESTIONS[i]["q"][:58], **row} for i, row in grid.items()])

#%% md
Read the first table by **row pairs**. On 1-hop questions every architecture should be right, so any extra calls are pure cost. On multi-hop questions the single call collapses, and the extra steps buy accuracy. The second table shows *which* question each one missed. The fixed two-search chain can only cover two hops, while the loop takes as many as it needs, which matters most on the 3- and 4-hop questions. *Complexity* picks the base pattern.

## Part 4 · A pattern router (and when not to build an agent)

Put the framework to work: profile each incoming question, then dispatch to the cheapest architecture the profile allows (`single` → augmented LLM, `fixed` → chain, `open` → ReAct loop).

#%% code
DISPATCH = {"single": augmented, "fixed": chain, "open": react}

def routed(q):
    p = llm.ask(PROFILE_PROMPT.format(task=f"Answer this question from the handbook: {q}"), json_mode=True)
    return DISPATCH.get(p.get("complexity"), react)(q), p.get("complexity")

before, correct, picks = dict(llm.usage), 0, []
for item in EVAL_QUESTIONS:
    ans, comp = routed(item["q"])
    correct += is_correct(ans, item["expect"]); picks.append(f"{item['hops']}-hop→{comp}")
d = usage_delta(llm, before)
print(f"router: {correct}/{len(EVAL_QUESTIONS)} correct, {d['calls']} LLM calls (including 6 profiling calls)")
print("decisions:", ", ".join(picks))

#%% md
> 💬 **Discuss:** the router spent one call per question to *decide*. When is that worth it? (When traffic is mostly easy and the expensive path is much more expensive.) Notebook 03's *verify → escalate* routes **after** trying; this router routes **before**. Which fails more safely?

**When the framework says *don't build an agent*:**
* **T2** (classify emails) and **T10** (translate): `single / low / short`, so one call is the whole system.
* **T8** (nightly report): fixed steps and a fixed format, so it's a **script** with one LLM call in it.
* A rule that must *always* hold (*"credits above $5,000 need the Finance Director"*) belongs in **code**, not in a prompt. That's notebook 06.

### Exercises
1. **Add an axis.** Add `latency_budget_ms` to the profile and a rule: if under 2,000 ms, never use a loop. Which tasks change pattern?
2. **Disagree with the rules.** Find a task in `TASKS` where you'd overrule `recommend()`. Change the rules (not the label) and re-run.
3. **Your backlog.** Profile three tasks from your own work and run `recommend()` on them.
