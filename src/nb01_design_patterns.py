# TITLE: 01 · Agent design patterns: a working vocabulary
# PACKAGES: "openai>=1.40" numpy
#%% md
# 01 · Agent design patterns: a working vocabulary

**Session block 1 of 6 · ~25 min** (agenda: *Introduce design patterns*, conceptual + guided analysis)

| Part | Topic | Time |
|---|---|---|
| 0 | Setup and the Nimbus Labs scenario | 3 min |
| 1 | **Workflows**: single call, prompt chaining, routing, parallelization | 8 min |
| 2 | **Agents**: orchestrator–workers, plan-and-execute, ReAct loop, evaluator–optimizer | 8 min |
| 3 | **Guided analysis**: name the pattern from its trace | 6 min |

You already know the components: **the loop, tools, planning and memory**. A *design pattern* is a named, reusable way of wiring those components together. Every pattern in this notebook is ~10 lines of code, and each one records a **trace** so you can see its *shape*.

> **Takeaway:** a pattern is defined by **who decides the next step**. In a *workflow* your code decides. In an *agent* the model decides. Move control to the model only when the task needs it.

#%% md
## Part 0 · Setup

Run the three cells below. In cell 1️⃣, choose `openai` or `gemini`. Everything after that is the same code for both providers.

#%% setup
#%% md
The runtime gives us the Nimbus Labs handbook (a fictional SaaS company), a vector index over it, and `Trace`, which records every LLM call (🧠) and tool call (🔧).

#%% code
kb = build_kb_index(llm)
search_kb = make_search_kb(kb)
print(f"indexed {len(kb)} handbook docs; sample search:\n")
print(search_kb("who owns ledger-sync"))

RESULTS = []   # (pattern, shape, LLM calls, tokens) for the summary table

def record(pattern, trace, before):
    d = usage_delta(llm, before)
    RESULTS.append({"pattern": pattern, "shape": trace.shape(), "LLM calls": d["calls"],
                    "tokens": d["prompt_tokens"] + d["completion_tokens"]})

#%% md
## Part 1 · Workflows: your code decides the path

### 1a. The augmented LLM (one call)
The building block of everything else: **one** model call, augmented with retrieval. The path is fixed: retrieve → answer.

#%% code
def augmented_llm(question):
    t = Trace("augmented LLM")
    context = search_kb(question); t.add("tool", "search_kb", question)
    answer = llm.ask(f"Context:\n{context}\n\nQuestion: {question}",
                     system="Answer from the context only. Be brief.", trace=t, label="answer")
    return answer, t

before = dict(llm.usage)
answer, t = augmented_llm("What is the acknowledgement deadline for SEV-1 incidents?")
print(answer); t.show(); record("augmented LLM", t, before)

#%% md
### 1b. Prompt chaining
Split a task into **fixed steps**, each one a focused LLM call. Add a **gate** (a plain-code check) between steps. Here we turn an incident record into a customer update: extract facts → draft → gate on length → polish.

#%% code
def prompt_chain(incident_id):
    t = Trace("prompt chain")
    record_text = kb_doc(incident_id)
    facts = llm.ask(f"Extract JSON with keys customer, impact, duration, status from:\n{record_text}",
                    json_mode=True, trace=t, label="1 extract")
    draft = llm.ask(f"Write a short apology email to the customer using these facts: {facts}",
                    trace=t, label="2 draft")
    words = len(draft.split())
    t.add("check" if words <= 120 else "fail", "gate: ≤120 words", f"{words} words")
    if words > 120:
        draft = llm.ask(f"Shorten to under 120 words, keep the meaning:\n{draft}", trace=t, label="2b shorten")
    final = llm.ask(f"Polish this for a calm, professional tone. Return only the email:\n{draft}",
                    trace=t, label="3 polish")
    return final, t

before = dict(llm.usage)
email, t = prompt_chain("inc-2310")
print(email[:600]); t.show(); record("prompt chaining", t, before)

#%% md
### 1c. Routing
Classify the input first, then send it to a **specialised** handler. Each handler can have its own prompt, tools, or even a cheaper model.

#%% code
HANDLERS = {
    "credit_request": "You are a billing specialist. Explain the next step for an SLA credit request in 2 sentences.",
    "incident_report": "You are an incident coordinator. Acknowledge the report and say what happens next in 2 sentences.",
    "other": "You are a helpful support agent. Reply in 2 sentences.",
}

def route(email_body):
    t = Trace("routing")
    label = llm.ask(f"Classify this email as one of {list(HANDLERS)}. Reply with JSON {{\"route\": ...}}.\n\n{email_body}",
                    json_mode=True, trace=t, label="classify").get("route", "other")
    label = label if label in HANDLERS else "other"
    t.add("note", "route", label)
    reply = llm.ask(email_body, system=HANDLERS[label], trace=t, label=f"handler:{label}")
    return label, reply, t

before = dict(llm.usage)
for mail in INBOX[:2]:
    label, reply, t = route(mail["body"])
    print(f"{mail['id']} → {label}: {reply[:150]}")
t.show(); record("routing", t, before)

#%% md
### 1d. Parallelization
Run **independent** LLM calls at the same time, then combine them. Two flavours:
* **Sectioning:** different sub-tasks in parallel (below: three reviewers each check one thing).
* **Voting:** the same task several times, majority wins (try it in the exercises).

#%% code
from concurrent.futures import ThreadPoolExecutor

REVIEWERS = {
    "tone":   "Is the tone calm and professional? Reply JSON {\"ok\": true/false, \"why\": \"...\"}.",
    "length": "Is it under 120 words? Reply JSON {\"ok\": true/false, \"why\": \"...\"}.",
    "blame":  "Does it avoid blaming any person or vendor? Reply JSON {\"ok\": true/false, \"why\": \"...\"}.",
}

def parallel_review(text):
    t = Trace("parallelization")
    def one(item):
        name, instr = item
        return name, llm.ask(f"{instr}\n\nText:\n{text}", json_mode=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = dict(pool.map(one, REVIEWERS.items()))
    for name, r in results.items():
        t.add("llm", f"reviewer:{name}", r)
    verdict = all(r.get("ok") for r in results.values())
    t.add("check" if verdict else "fail", "aggregate", f"all ok = {verdict}")
    return results, t

before = dict(llm.usage)
reviews, t = parallel_review(email)
t.show(); record("parallelization", t, before)

#%% md
## Part 2 · Agents: the model decides the path

### 2a. Orchestrator–workers
An orchestrator LLM **decides at run time** how to split the task, workers do the pieces, and a synthesizer merges them. Unlike prompt chaining, the number and content of sub-tasks is not known in advance.

#%% code
def orchestrator_workers(task):
    t = Trace("orchestrator–workers")
    plan = llm.ask(f"Task: {task}\nSplit it into 2-4 independent research questions about the Nimbus Labs "
                   "handbook. Reply JSON {\"questions\": [...]}.", json_mode=True, trace=t, label="orchestrator")
    notes = []
    for q in plan.get("questions", [])[:4]:
        ctx = search_kb(q); t.add("tool", "search_kb", q)
        notes.append(f"Q: {q}\nA: " + llm.ask(f"Context:\n{ctx}\n\nQ: {q}", system="Answer briefly from context.",
                                              trace=t, label="worker"))
    brief = llm.ask(f"Task: {task}\n\nWorker notes:\n" + "\n\n".join(notes) + "\n\nWrite a 4-line briefing.",
                    trace=t, label="synthesizer")
    return brief, t

before = dict(llm.usage)
brief, t = orchestrator_workers("Prepare a briefing on INC-2291 for the VP of Customer Success: who was affected, "
                                "their tier, the credit policy that applies, and who owns the service.")
print(brief); t.show(); record("orchestrator–workers", t, before)

#%% md
### 2b. Plan-and-execute
The model writes a **whole plan first**, then executes it step by step. Good for long tasks where you want to review (or approve) the plan before anything runs.

#%% code
def plan_and_execute(question):
    t = Trace("plan-and-execute")
    plan = llm.ask(f"Question: {question}\nWrite a numbered plan of 2-4 handbook searches that would answer it. "
                   "Reply JSON {\"steps\": [\"search query\", ...]}.", json_mode=True, trace=t, label="planner")
    evidence = []
    for step in plan.get("steps", [])[:4]:
        evidence.append(search_kb(step)); t.add("tool", "search_kb", step)
    answer = llm.ask(f"Evidence:\n" + "\n".join(evidence) + f"\n\nQuestion: {question}\nAnswer briefly.",
                     trace=t, label="answer")
    return answer, t

before = dict(llm.usage)
q = "Who manages the team that owns the service that caused INC-2291?"
answer, t = plan_and_execute(q)
print(answer); t.show(); record("plan-and-execute", t, before)

#%% md
> 💬 **Discuss:** the planner wrote every query **before** seeing any result. Did it know to search for *ledger-sync*? Plan-and-execute is great when the steps are predictable, and brittle when step 2 depends on what step 1 finds.

### 2c. The ReAct tool loop (the "agent")
The model **thinks, calls a tool, reads the result, and decides again**, until it chooses to stop. This is `run_agent` in the runtime, which you built in the previous sessions.

#%% code
AGENT_SYSTEM = ("You answer questions about Nimbus Labs. Use search_kb as many times as you need; "
                "each search can use what you learned from the last one."
                " Keep searching until you have every fact the question needs; the handbook has them all, so never ask the user for more information. Answer briefly and cite doc ids.")

before = dict(llm.usage)
answer, t = run_agent(llm, q, {"search_kb": search_kb}, AGENT_SYSTEM)
print(answer); t.show(); record("ReAct agent", t, before)

#%% md
### 2d. Evaluator–optimizer
One call **generates**, another **evaluates** against criteria, and the generator revises until the evaluator is satisfied. This is the heart of the *reflexive* and *critic* agents in notebook 02, so here's just one round.

#%% code
def evaluator_optimizer(task, criteria, rounds=2):
    t = Trace("evaluator–optimizer")
    draft = llm.ask(task, trace=t, label="generate")
    for r in range(rounds):
        verdict = llm.ask(f"Criteria: {criteria}\n\nDraft:\n{draft}\n\nReply JSON {{\"pass\": true/false, "
                          "\"feedback\": \"...\"}.", json_mode=True, trace=t, label=f"evaluate #{r + 1}")
        if verdict.get("pass"):
            break
        draft = llm.ask(f"{task}\n\nPrevious draft:\n{draft}\n\nFix this feedback: {verdict.get('feedback')}",
                        trace=t, label=f"revise #{r + 1}")
    return draft, t

before = dict(llm.usage)
out, t = evaluator_optimizer("Write a one-sentence Slack status for INC-2310.",
                             "Under 25 words, mentions the customer impact, no names of people.")
print(out); t.show(); record("evaluator–optimizer", t, before)

#%% md
### The vocabulary at a glance

#%% code
table(RESULTS)

#%% md
| Pattern | Who decides the next step? | Components it wires together | Reach for it when… |
|---|---|---|---|
| Augmented LLM | your code (fixed) | LLM + retrieval | one lookup answers it |
| Prompt chaining | your code (fixed sequence + gates) | LLM × N | steps are known in advance |
| Routing | a classifier, then your code | LLM → specialised LLMs | inputs fall into distinct types |
| Parallelization | your code (fan-out / fan-in) | LLM × N at once | sub-tasks are independent, or you want votes |
| Orchestrator–workers | the model (dynamic split) | planning + tools | you can't predict the sub-tasks |
| Plan-and-execute | the model, **once**, up front | planning + tools | steps are predictable; a plan should be reviewable |
| ReAct loop | the model, **every step** | loop + tools (+ memory) | each step depends on the last result |
| Evaluator–optimizer | an evaluator | LLM + critic loop | quality criteria are clear and checkable |

## Part 3 · Guided analysis: name the pattern from its trace

In production you rarely read code; you read **traces**. Below are five traces captured from Nimbus Labs systems. For each one, decide which pattern it is **before** you open the answer.

#%% code
MYSTERY = {
    "A": "LLM(classify → 'billing') → LLM(billing handler)",
    "B": "LLM(plan: 3 steps) → TOOL → TOOL → TOOL → LLM(answer)",
    "C": "LLM → TOOL(search 'INC-2291') → LLM → TOOL(search 'ledger-sync owner') → LLM → TOOL(search 'Payments Platform manager') → LLM(answer)",
    "D": "LLM(draft) → LLM(evaluate: fail, 'too long') → LLM(revise) → LLM(evaluate: pass)",
    "E": "[LLM(reviewer: tone) | LLM(reviewer: facts) | LLM(reviewer: policy)] → CODE(all ok?)",
}
for k, v in MYSTERY.items():
    print(f"{k}: {v}\n")

#%% md
<details><summary><b>Reveal the answers</b></summary>

* **A · Routing.** One classification call, then a specialised handler.
* **B · Plan-and-execute.** The whole plan is written before any tool runs.
* **C · ReAct loop.** Each search query uses a term (*ledger-sync*, *Payments Platform*) that came from the previous result.
* **D · Evaluator–optimizer.** Generate, evaluate, revise until the evaluator passes it.
* **E · Parallelization (sectioning).** Independent reviewers run at the same time; code aggregates.

</details>

> 💬 **Discuss (guided analysis):** trace **C** and trace **B** both answer the same question. Which one would you trust for a *new* question type you've never seen? Which one is easier to audit? Hold that thought: it's the core of the pattern-selection framework in notebook 04.

### Exercises
1. **Voting.** Write `vote(question, n=3)` that calls `llm.ask(..., temperature=0.8)` three times in parallel and returns the majority answer. When is voting worth 3× the cost?
2. **Chaining gate.** Add a second gate to `prompt_chain` that fails if the email mentions an employee's name. What should happen on failure?
3. **Your own system.** Sketch the trace of an AI system you've built or used. Which pattern is it? Is control where it should be?
