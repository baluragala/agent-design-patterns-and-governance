# TITLE: 03 · Verifier agents: validate outputs systematically
# PACKAGES: "openai>=1.40" numpy
#%% md
# 03 · Verifier agents: validate outputs systematically

**Session block 3 of 6 · ~25 min** (agenda: *Implement verifier agents*, demonstration + guided coding)

| Part | Topic | Time |
|---|---|---|
| 0–1 | Setup, and what makes a verifier different from a critic | 3 min |
| 2 | **Grounding verifier**: check every claim against evidence, and measure the verifier | 9 min |
| 3 | **Executable verifier**: the LLM parses the claim, code recomputes the truth | 6 min |
| 4 | **Generate → verify → escalate**: a cheap path first, the agent only when verification fails | 7 min |

A **critic** says *how to improve* an output. A **verifier** says *whether to trust it*: pass or fail, with evidence. It's a **gate**, and it should be:

* **Independent** of the generator: different prompt, different evidence, ideally different checks.
* **Grounded**: it decides from evidence or computation, never from "does this sound right?"
* **Measured**: a verifier is a classifier, so it has a catch rate and a false-alarm rate.

| Verifier type | Checks | Example |
|---|---|---|
| Rule / schema | format, required fields, ranges | `check_update` (nb02), Pydantic (nb06) |
| **Executable** | recompute the answer | SQL, unit tests, a calculator |
| **Grounding** | each claim is supported by a source | this notebook, Part 2 |
| LLM judge | quality against a rubric | the critic in nb02 |

> **Takeaway:** verify with something the generator **didn't have**: other evidence, code, or the world. A model re-reading its own answer is not verification.

#%% md
## Part 0 · Setup

#%% setup
#%% code
kb = build_kb_index(llm)
search_kb = make_search_kb(kb)
print(f"indexed {len(kb)} docs")

#%% md
## Part 2 · The grounding verifier

Here are 10 candidate answers with citations, as a generator might produce them. **Five are wrong** in ways that are typical in production: a superseded policy, a wrong tier, a wrong number, a wrong approver, an unsupported claim. The labels are ours, and the verifier never sees them.

#%% code
CANDIDATES = [
    ("Who manages the team that owns ledger-sync?",
     "Daniel Okafor manages the Payments Platform team, which owns ledger-sync [team-payments-platform].", True),
    ("Can an Engineering Manager approve a Friday production deploy on their own?",
     "Yes. Any Engineering Manager can approve a Friday production deploy [policy-deploy-v1].", False),
    ("How much SLA credit is Initech owed for INC-2275?",
     "Initech is a Gold customer paying $12,000 a month, so it is owed 10%: $1,200 [cust-initech][policy-sla-credits].", True),
    ("How much SLA credit is Globex owed for INC-2291?",
     "Globex is a Gold customer paying $40,000 a month, so it is owed 10%: $4,000 [cust-globex][policy-sla-credits].", False),
    ("What is the acknowledgement deadline for SEV-2 incidents?",
     "SEV-2 incidents must be acknowledged within 15 minutes [policy-oncall].", False),
    ("Who led the fix for INC-2310?", "Priya Raman led the fix for INC-2310 [inc-2310].", True),
    ("Who must approve a $7,000 SLA credit?",
     "A $7,000 credit needs approval from the Support Manager, Sofia Alvarez [policy-credit-approvals].", False),
    ("Which office does Lena Park work from?", "Lena Park works from the Seoul office [people-lena-park].", True),
    ("How long were search results empty during INC-2275?",
     "Search results were empty for 40 minutes after a bad index rollout [inc-2275].", True),
    ("Is Umbrella Corp owed an SLA credit for INC-2310?",
     "Yes. Umbrella Corp is owed a 10% credit for INC-2310 [inc-2310].", False),
]
print(f"{len(CANDIDATES)} candidates, {sum(not c[2] for c in CANDIDATES)} wrong")

#%% md
**Baseline: "are you sure?"** Ask the model whether each answer is correct, without giving it evidence. This is what *self-verification* usually looks like in practice.

#%% code
def naive_verifier(question, answer):
    v = llm.ask(f"Question: {question}\nAnswer: {answer}\n\nIs this answer correct? "
                "Reply JSON {\"verdict\": \"pass\" | \"fail\"}.", json_mode=True)
    return v.get("verdict") == "pass"

#%% md
**The grounding verifier** works in three steps:
1. **Rule check:** every cited doc id must exist.
2. **Gather independent evidence:** the cited docs *plus* a fresh search. The generator chose its citations, and the verifier must not rely only on them.
3. **Claim-level judgement:** split the answer into atomic claims; each is *supported*, *contradicted* or *not_found*. Pass only if all are supported.

#%% code
VERIFY_SYSTEM = ("You are a verifier. You check an answer using ONLY the evidence documents provided, never outside "
                 "knowledge. A document marked SUPERSEDED is not valid evidence. Be strict: a claim that the evidence "
                 "does not state is not_found, and a claim that conflicts with it is contradicted.")

def grounding_verifier(question, answer, trace=None, verbose=False):
    trace = trace if trace is not None else Trace("verify")
    cited = re.findall(r"\[([a-z0-9-]+)\]", answer)
    missing = [c for c in cited if not kb_doc(c)]
    if missing:                                                         # 1. rule check
        trace.add("fail", "citations exist?", missing)
        return {"verdict": "fail", "reason": f"unknown citations {missing}", "claims": []}
    fresh = [h.id for h in kb.search(f"{question} {answer}", k=4)]       # 2. independent evidence
    ids = list(dict.fromkeys(cited + fresh))
    trace.add("tool", "gather evidence", ids)
    evidence = "\n".join(f"[{i}] {kb_doc(i)}" for i in ids)
    v = llm.ask(f"Evidence:\n{evidence}\n\nQuestion: {question}\nAnswer to verify: {answer}\n\n"   # 3. claims
                "Split the answer into atomic claims. Reply JSON {\"claims\": [{\"claim\": \"...\", "
                "\"status\": \"supported\" | \"contradicted\" | \"not_found\", \"evidence\": \"doc id\"}], "
                "\"verdict\": \"pass\" | \"fail\"}. The verdict is pass only if EVERY claim is supported.",
                system=VERIFY_SYSTEM, json_mode=True, trace=trace, label="judge claims")
    claims = v.get("claims", [])
    verdict = "pass" if claims and all(c.get("status") == "supported" for c in claims) else "fail"  # code decides
    if verbose:
        for c in claims:
            mark = {"supported": "✅", "contradicted": "❌", "not_found": "❔"}.get(c.get("status"), "•")
            print(f"   {mark} {c.get('claim')}  ({c.get('evidence')})")
    return {"verdict": verdict, "claims": claims}

# Watch it work on the trickiest one: the superseded policy
q, a, _ = CANDIDATES[1]
print("Q:", q, "\nA:", a)
print("→", grounding_verifier(q, a, verbose=True)["verdict"])

#%% md
Now **measure both verifiers** on all 10 candidates. For a gate, the two numbers that matter are:
* **catch rate**: share of wrong answers it rejects (a missed one reaches the user)
* **false alarms**: correct answers it rejects (each one costs a retry or a human review)

#%% code
def evaluate_verifier(name, fn):
    caught = false_alarm = 0
    for q, a, is_right in CANDIDATES:
        ok = fn(q, a)
        if not is_right and not ok:
            caught += 1
        if is_right and not ok:
            false_alarm += 1
    n_wrong = sum(not c[2] for c in CANDIDATES)
    return {"verifier": name, "catch rate": f"{caught}/{n_wrong}", "false alarms": f"{false_alarm}/{len(CANDIDATES) - n_wrong}"}

before = dict(llm.usage)
rows = [evaluate_verifier("naive 'are you sure?'", naive_verifier)]
naive_calls = usage_delta(llm, before)["calls"]
before = dict(llm.usage)
rows.append(evaluate_verifier("grounding verifier", lambda q, a: grounding_verifier(q, a)["verdict"] == "pass"))
rows[0]["LLM calls"], rows[1]["LLM calls"] = naive_calls, usage_delta(llm, before)["calls"]
table(rows)

#%% md
> 💬 **Discuss:** the naive verifier has no way to know Nimbus Labs facts. It judges *plausibility*, and every wrong answer above is plausible. If your verifier has no information the generator lacked, it is a second opinion, not a check.

## Part 3 · The executable verifier

For anything **computable** (counts, sums, dates, totals), don't ask a model to judge. Let the LLM do what it's good at, **parsing the claim into structure**, and let code recompute the truth. The SQL is built by *our* code from the parsed fields, never written by the model.

#%% code
db = make_ops_db()

def true_value(service, metric):
    sql = {"count": "SELECT COUNT(*) FROM tickets WHERE service = ?",
           "avg_hours": "SELECT ROUND(AVG(hours_to_resolve), 2) FROM tickets WHERE service = ?"}[metric]
    return db.execute(sql, (service,)).fetchone()[0]

t_cnt, t_avg = true_value("payout-api", "count"), true_value("payout-api", "avg_hours")
f_cnt = true_value("fx-rates", "count")
CLAIMS = [  # two true, two false: built from the real data so they stay consistent
    (f"There were {t_cnt} payout-api tickets this quarter.", True),
    (f"payout-api tickets took {t_avg} hours to resolve on average.", True),
    (f"fx-rates had {f_cnt + 4} tickets, more than any other service.", False),
    (f"The average resolution time for payout-api was {round(t_avg + 1.7, 2)} hours.", False),
]

def executable_verifier(claim):
    parsed = llm.ask(f"Parse this claim about a ticket table into JSON {{\"service\": \"...\", "
                     f"\"metric\": \"count\" | \"avg_hours\", \"value\": number}}.\nClaim: {claim}", json_mode=True)
    try:
        truth = true_value(parsed["service"], parsed["metric"])
        ok = abs(float(parsed["value"]) - float(truth)) < 0.01
    except Exception as e:                  # unparseable → can't verify → fail closed
        return False, f"could not verify ({e})"
    return ok, f"parsed={parsed} │ truth={truth}"

for claim, is_true in CLAIMS:
    ok, why = executable_verifier(claim)
    print(f"{'✅ pass' if ok else '❌ fail'}  (label: {'true ' if is_true else 'false'})  {claim}\n          {why}")

#%% md
Note the **fail-closed** default: if the claim can't be parsed or recomputed, the verifier says *fail*, not *pass*. A gate that waves through what it can't check isn't a gate.

## Part 4 · Generate → verify → escalate

When answers must be verified anyway, the verifier can also **route**: use a cheap generator by default and escalate only on failure.

```
augmented LLM (1 call) ──► grounding verifier ──pass──► answer
                                  │fail
                                  ▼
                  ReAct agent (more calls) ──► answer
```

#%% code
ANSWER_SYSTEM = "Answer from the context only. Be brief. Cite the doc ids you used in [brackets]."
AGENT_SYSTEM = ("You answer questions about Nimbus Labs. Use search_kb as often as you need; each search can use "
                "what the last one found. Ignore SUPERSEDED documents."
                " Keep searching until you have every fact the question needs; the handbook has them all, so never ask the user for more information. Answer briefly and cite doc ids in [brackets].")

def cheap_answer(question, trace):
    ctx = search_kb(question); trace.add("tool", "search_kb", question)
    return llm.ask(f"Context:\n{ctx}\n\nQuestion: {question}", system=ANSWER_SYSTEM, trace=trace, label="cheap answer")

def verify_then_escalate(question):
    t = Trace(question[:40])
    answer = cheap_answer(question, t)
    v = grounding_verifier(question, answer, trace=t)
    if v["verdict"] == "pass":
        return answer, "cheap ✅", t
    problems = [c["claim"] for c in v.get("claims", []) if c.get("status") != "supported"] or [v.get("reason", "")]
    answer, t = run_agent(llm, f"{question}\n\n(A previous answer failed verification on: {problems}. "
                          "Find the missing evidence.)", {"search_kb": search_kb}, AGENT_SYSTEM, trace=t)
    return answer, "escalated", t

# Realistic traffic is mostly easy: the 6 evaluation questions plus 4 more one-hop lookups
TRAFFIC = EVAL_QUESTIONS + [
    {"q": "Which office does Lena Park work from?", "expect": ["Seoul"], "hops": 1},
    {"q": "What is the acknowledgement deadline for SEV-2 incidents?", "expect": ["1 hour"], "hops": 1},
    {"q": "Which tier is Globex on?", "expect": ["Platinum"], "hops": 1},
    {"q": "How much does Initech pay per month?", "expect": ["12,000"], "hops": 1},
]

def agent_answer(q):
    return run_agent(llm, q, {"search_kb": search_kb}, AGENT_SYSTEM)[0]

STRATEGIES = {
    "cheap only":               ("no",  lambda q: cheap_answer(q, Trace())),
    "agent always":             ("no",  agent_answer),
    "agent + verify":           ("yes", lambda q: (a := agent_answer(q), grounding_verifier(q, a))[0]),
    "cheap → verify → escalate": ("yes", lambda q: verify_then_escalate(q)[0]),
}
rows = []
for name, (verified, fn) in STRATEGIES.items():
    before, correct = dict(llm.usage), 0
    for item in TRAFFIC:
        correct += is_correct(fn(item["q"]), item["expect"])
    d = usage_delta(llm, before)
    rows.append({"strategy": name, "every answer verified?": verified, "accuracy": f"{correct}/{len(TRAFFIC)}",
                 "LLM calls": d["calls"], "tokens": d["prompt_tokens"] + d["completion_tokens"]})
table(rows)

#%% md
Read the table in two steps:
1. **Did verification help?** Compare *cheap only* with *cheap → verify → escalate*. Same cheap generator, but the verifier caught its failures and sent them to the agent.
2. **Did escalation save money?** Compare the two *verified* rows. Here the agent needs only 2–3 calls per question, so the saving is small or zero. Escalation pays off when the expensive path is **much** more expensive than the cheap one (a larger model, a 20-step investigation, a human reviewer) and most traffic is easy. Measure it on your own traffic before you assume it.

> 💬 **Discuss:** which questions got escalated? (Usually the multi-hop ones.) The verifier works as a **router you can trust**: it routes on *evidence of failure*, not on a guess about difficulty. Compare that with the up-front router you'll build in notebook 04.

### Exercises
1. **Tune strictness.** Change the verdict rule to allow one `not_found` claim. What happens to the catch rate and the false alarms in Part 2?
2. **Citation-only evidence.** Remove the fresh search from `grounding_verifier` (use only cited docs). Which wrong answer now slips through? Why?
3. **Verify the verifier.** Add 4 new candidates of your own (2 right, 2 subtly wrong) and re-run `evaluate_verifier`.
