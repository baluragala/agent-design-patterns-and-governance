# TITLE: 02 · Reflexive and critic agents: self-correction loops
# PACKAGES: "openai>=1.40" numpy
#%% md
# 02 · Reflexive and critic agents: self-correction loops

**Session block 2 of 6 · ~35 min** (agenda: *Implement reflexive agents*, demonstration + guided coding)

| Part | Topic | Time |
|---|---|---|
| 0–1 | Setup, and a first draft that breaks the rules | 5 min |
| 2 | **Self-refine**: the model critiques and revises its own work | 8 min |
| 3 | **Critic agent**: a separate reviewer with a rubric and an objective check | 9 min |
| 4 | **Reflexion**: learn from external feedback (unit tests) across attempts | 10 min |
| 5 | Cost and stopping rules | 3 min |

Three ways to add a self-correction loop, from cheapest to strongest:

| | Who gives the feedback? | Memory across attempts? |
|---|---|---|
| **Self-refine** (reflexive) | the same model, about its own output | no |
| **Critic agent** | a *separate* role with its own prompt and rubric, optionally backed by code checks | no |
| **Reflexion** | the **environment** (tests, tools, a checker), turned into a written lesson | yes: lessons accumulate |

> **Takeaway:** a self-correction loop is only as good as its **feedback signal**. Feedback from the world (tests, checkers) beats the model's opinion of itself.

#%% md
## Part 0 · Setup

#%% setup
#%% md
## Part 1 · A first draft that breaks the rules

Task: write a customer-facing update to **Globex** about incident INC-2291. Nimbus Labs has a communication guide, and a first draft written without it usually breaks several rules.

#%% code
GUIDE = kb_doc("guide-incident-comms")
INCIDENT = kb_doc("inc-2291")
print("GUIDE:", GUIDE, "\n\nINCIDENT:", INCIDENT)

TASK = f"Write a customer-facing status update email to Globex about this incident.\n\nIncident record:\n{INCIDENT}"

draft0 = llm.ask(TASK)
print("\n── first draft ──\n" + draft0)

#%% md
Before we build any loop we need an **objective check**: plain Python that tests each rule in the guide. This is the ground truth we'll use to judge every strategy.

#%% code
INTERNAL_TERMS = ["ledger-sync", "payout-api", "fx-rates", "atlas", "pg-ledger", "cache-pay", "vec-prod",
                  "Redis", "Postgres", "Qdrant", "Priya", "Raman", "Daniel", "Okafor", "Lena", "Meera"]

def check_update(text: str) -> list[str]:
    """Return a list of rule violations (empty list = passes the guide)."""
    issues = []
    words = len(re.findall(r"[A-Za-z0-9$%][\w'’.,%$-]*", text))
    if words > 80:
        issues.append(f"too long: {words} words (max 80)")
    for term in INTERNAL_TERMS:
        if term.lower() in text.lower():
            issues.append(f"names an internal service/system/employee: '{term}'")
    if not re.search(r"next update", text, re.I):
        issues.append("does not say when the next update will be sent")
    if re.search(r"root cause|race condition|caused by|failover", text, re.I):
        issues.append("speculates about root cause")
    if re.search(r"credit|compensat|refund", text, re.I):
        issues.append("promises credits or compensation")
    return issues

for issue in check_update(draft0) or ["(no issues)"]:
    print("❌", issue)

#%% md
## Part 2 · Self-refine: the model reviews its own work

The **reflexive** pattern: the *same* model reads its draft, lists what's wrong against the guide, and rewrites. It stops when it believes the draft is fine. We run `check_update` on each round **only to observe**; it isn't fed back to the model.

#%% code
def self_refine(task, guide, max_rounds=3):
    t = Trace("self-refine")
    draft = llm.ask(task, trace=t, label="draft")
    history = [draft]
    for r in range(max_rounds):
        review = llm.ask(f"Here is your draft:\n{draft}\n\nReview it against this guide:\n{guide}\n\n"
                         "Reply JSON {\"issues\": [\"...\"], \"done\": true/false}. Set done=true only if there are no issues.",
                         json_mode=True, trace=t, label=f"self-review #{r + 1}")
        real = check_update(draft)
        print(f"round {r}: model says done={review.get('done')}, {len(review.get('issues', []))} issues "
              f"│ objective check: {len(real)} issues")
        if review.get("done"):
            break
        draft = llm.ask(f"{task}\n\nYour previous draft:\n{draft}\n\nFix these issues: {review.get('issues')}\n"
                        "Return only the email.", trace=t, label=f"revise #{r + 1}")
        history.append(draft)
    return draft, history, t

refined, hist, t = self_refine(TASK, GUIDE)
print("\n── final ──\n" + refined)
print("\nobjective check:", check_update(refined) or "✅ passes")
t.show()

#%% md
> 💬 **Discuss:** did the model's own *"done"* agree with the objective check? Self-review is cheap and often helps, but a model judging itself shares its own blind spots: it is **confident about its mistakes**. (Word counts are a classic blind spot; models can't count reliably.)

## Part 3 · Critic agent: a separate reviewer

A **critic agent** is a different role with its own system prompt and a **rubric** (one line per rule, scored pass/fail every round). It doesn't see the generator's reasoning, only the output. We make it stronger by giving it **tools**: the critic runs `check_update` and reports those results along with its own judgement.

#%% code
CRITIC_SYSTEM = ("You are a strict reviewer of customer communications at Nimbus Labs. You did NOT write the draft. "
                 "Judge it ONLY against the rules in the guide and the automated check results; do not invent extra "
                 "rules or style preferences. Approve as soon as every rule is met. For each real violation, quote "
                 "the offending words and say how to fix it.")

RUBRIC = [  # one line per rule in the guide: a rubric keeps the critic consistent between rounds
    "R1 at most 80 words (measured by code: trust the automated check)",
    "R2 names no internal services, infrastructure or employees",
    "R3 says when the next update will be sent",
    "R4 does not speculate about root cause",
    "R5 does not promise credits or compensation",
]

def critic(draft, guide, trace):
    auto = check_update(draft)                         # objective, from code
    trace.add("check" if not auto else "fail", "check_update()", auto or "no issues")
    verdict = llm.ask(f"Guide:\n{guide}\n\nRubric:\n" + "\n".join(RUBRIC) +
                      f"\n\nAutomated check results: {auto or 'none'}\n\nDraft:\n{draft}\n\n"
                      "Score EVERY rubric rule. Reply JSON {\"rules\": [{\"rule\": \"R1\", \"pass\": true/false, "
                      "\"fix\": \"quote → fix, or empty\"}]}.",
                      system=CRITIC_SYSTEM, json_mode=True, trace=trace, label="critic")
    # Models can't count words, so code owns R1: ignore the critic's opinion on it
    failed = [r for r in verdict.get("rules", []) if not r.get("pass") and r.get("rule") != "R1"]
    approve = bool(verdict.get("rules")) and not failed and not auto   # code checks have a veto
    return approve, auto + [f"{r.get('rule')}: {r.get('fix')}" for r in failed]

def generator_critic(task, guide, max_rounds=4):
    t = Trace("generator–critic")
    draft = llm.ask(task, trace=t, label="generate")
    for r in range(max_rounds):
        ok, issues = critic(draft, guide, t)
        print(f"round {r}: approve={ok}, {len(issues)} issues")
        if ok:
            return draft, True, t
        draft = llm.ask(f"{task}\n\nYour previous draft:\n{draft}\n\nA reviewer found:\n- " + "\n- ".join(issues) +
                        "\n\nRewrite it to fix every issue while still meeting ALL of these rules:\n" + "\n".join(RUBRIC) +
                        "\nReturn only the email.", trace=t, label=f"revise #{r + 1}")
    ok, _ = critic(draft, GUIDE, t)               # review the last revision too
    return draft, ok, t

before = dict(llm.usage)
final, approved, t = generator_critic(TASK, GUIDE)
critic_cost = usage_delta(llm, before)
print(f"\n── final draft ({'approved by the critic' if approved else 'NOT approved: round limit reached'}) ──\n" + final)
print("\nobjective check:", check_update(final) or "✅ passes")
t.show()

#%% md
Notice the design choices:
1. **The critic doesn't share the generator's context.** It sees only the output, like a real reviewer.
2. **A rubric, not an open question.** "Score R1–R5" gives the same judgement every round; "any issues?" invites the critic to find new nitpicks each time.
3. **Code owns what code can measure.** The critic can't approve a draft the deterministic check rejects, and its opinion on R1 (word count) is ignored, because models can't count words reliably. Without that line, the critic kept failing an 80-word draft forever.
4. **Feedback is specific** (quote → fix), and the reviser sees the whole rubric, so fixing one rule doesn't break another. Revisions converge in a few rounds.

## Part 4 · Reflexion: learning from the environment

Reflexion (Shinn et al., 2023) adds two things to the loop:
1. **External feedback**: the environment says what failed (here, unit tests).
2. **Verbal memory**: after each failure the agent writes a short *reflection* ("what I assumed wrong, what I'll do next"), and every later attempt sees **all** past reflections.

The task: implement the SLA credit calculation. The spec is deliberately incomplete, as specs usually are. The hidden test suite encodes rules that are not in the spec.

#%% code
SPEC = (f"Write a Python function `sla_credit(tier: str, monthly_fee: float, uptime_pct: float) -> float` "
        f"that returns the SLA credit in dollars owed to a Nimbus Labs customer for one month.\n"
        f"Policy: {kb_doc('policy-sla-credits')}")

TESTS = [  # (args, expected)   expected may be an exception type
    (("Platinum", 40000, 99.71), 10000.0),
    (("Gold", 12000, 99.82), 1200.0),
    (("Growth", 2500, 97.0), 0.0),
    (("Gold", 12000, 99.95), 0.0),          # above the Gold SLA (99.9%): no breach
    (("Platinum", 40000, 99.99), 0.0),      # exactly at the SLA: no breach
    ((" gold ", 5000, 99.0), 500.0),        # tier names are messy in the CRM
    (("Gold", 3333, 99.0), 333.0),          # finance pays credits in whole dollars...
    (("Platinum", 1999, 99.0), 499.0),      # ...always rounded DOWN (499.75 → 499)
    (("Bronze", 1000, 99.0), ValueError),   # unknown tier must raise
]

def run_tests(code: str):
    """Execute the candidate code and run the hidden tests. Returns (n_passed, failure messages)."""
    ns: dict = {}
    try:
        exec(code, ns)                      # ⚠️ runs model-written code; see notebook 06 on sandboxing
        fn = ns["sla_credit"]
    except Exception as e:
        return 0, [f"code did not load: {type(e).__name__}: {e}"]
    passed, fails = 0, []
    for args, want in TESTS:
        try:
            got = fn(*args)
            if isinstance(want, type):
                fails.append(f"sla_credit{args} returned {got!r}, expected it to raise {want.__name__}")
            elif abs(float(got) - want) < 0.005:
                passed += 1
            else:
                fails.append(f"sla_credit{args} returned {got!r}, expected {want!r}")
        except Exception as e:
            if isinstance(want, type) and isinstance(e, want):
                passed += 1
            else:
                fails.append(f"sla_credit{args} raised {type(e).__name__}: {e}")
    return passed, fails

def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text

#%% md
**Baseline, intrinsic only.** The model writes code, then "reviews its code for bugs" with no test results, three times.

#%% code
def intrinsic_refine(rounds=3):
    code = extract_code(llm.ask(SPEC + "\nReturn only a python code block."))
    scores = [run_tests(code)[0]]
    for _ in range(rounds - 1):
        code = extract_code(llm.ask(f"{SPEC}\n\nYour code:\n```python\n{code}\n```\nReview it carefully for bugs "
                                    "and edge cases, then return an improved version as a python code block."))
        scores.append(run_tests(code)[0])
    return scores

before = dict(llm.usage)
intrinsic_scores = intrinsic_refine()
intrinsic_cost = usage_delta(llm, before)
print("tests passed per round (no feedback):", [f"{s}/{len(TESTS)}" for s in intrinsic_scores])

#%% md
**Reflexion.** Same model, but each attempt gets the test failures, and the agent keeps a memory of its own reflections.

#%% code
def reflexion(max_attempts=5, patience=2):
    memory: list[str] = []                     # the reflections: episodic, verbal memory
    scores, t = [], Trace("reflexion")
    for attempt in range(1, max_attempts + 1):
        lessons = "\n".join(f"- {m}" for m in memory) or "(none yet)"
        code = extract_code(llm.ask(f"{SPEC}\n\nLessons from your previous attempts:\n{lessons}\n\n"
                                    "Return only a python code block.", trace=t, label=f"attempt #{attempt}"))
        passed, fails = run_tests(code)
        scores.append(passed)
        t.add("check" if not fails else "fail", "run_tests", f"{passed}/{len(TESTS)} passed")
        print(f"attempt {attempt}: {passed}/{len(TESTS)} tests passed")
        if not fails:
            return code, scores, memory, t
        if len(scores) > patience and max(scores[-patience:]) <= max(scores[:-patience]):
            t.add("stop", "stagnation", f"no improvement in {patience} attempts")
            break
        reflection = llm.ask(f"Your code:\n```python\n{code}\n```\nFailed these tests:\n" + "\n".join(fails[:6]) +
                             "\n\nIn 2-3 sentences: which hidden rule or assumption explains these failures, and what "
                             "will you do differently? Be concrete (numbers, thresholds, edge cases).",
                             trace=t, label=f"reflect #{attempt}")
        memory.append(reflection)
        print("   📝", reflection.replace("\n", " ")[:220])
    return code, scores, memory, t

before = dict(llm.usage)
code, reflexion_scores, memory, t = reflexion()
reflexion_cost = usage_delta(llm, before)
print("\n── final code ──\n" + code)
t.show()

#%% md
> ⚠️ **Passing tests is not the same as being right.** A reflexive agent writes whatever rule *fits the failures*. `333.3 → 333` alone could mean "round" or "round down", and only `499.75 → 499` rules out rounding. If your tests can't tell two hypotheses apart, neither can the agent. The feedback signal must be rich enough to rule out the wrong ones.

> 💬 **Discuss:** look at the reflections. Each one turns a raw test failure (*"returned 1200.0, expected 0.0"*) into a **rule** (*"Gold SLA is 99.9%; no credit at or above it"*). That's the same move as procedural memory from the last session: experience becomes a reusable lesson.

## Part 5 · Cost and stopping rules

#%% code
table([
    {"strategy": "intrinsic self-refine (code)", "outcome": f"best {max(intrinsic_scores)}/{len(TESTS)} tests",
     "LLM calls": intrinsic_cost["calls"], "tokens": intrinsic_cost["prompt_tokens"] + intrinsic_cost["completion_tokens"]},
    {"strategy": "Reflexion (code)", "outcome": f"best {max(reflexion_scores)}/{len(TESTS)} tests",
     "LLM calls": reflexion_cost["calls"], "tokens": reflexion_cost["prompt_tokens"] + reflexion_cost["completion_tokens"]},
    {"strategy": "generator–critic (email)",
     "outcome": ("approved" if approved else "not approved") + (", passes guide" if not check_update(final) else ", breaks guide"),
     "LLM calls": critic_cost["calls"], "tokens": critic_cost["prompt_tokens"] + critic_cost["completion_tokens"]},
])

#%% md
Every self-correction loop needs **stopping rules**, or it becomes the runaway agent we'll govern in notebook 05:

| Rule | In this notebook |
|---|---|
| **Success:** the check passes | `if not fails: return` / critic approves |
| **Max rounds:** a hard cap | `max_attempts=5`, `max_rounds=4` |
| **Stagnation:** no improvement for *n* rounds | `patience=2` in `reflexion` |
| **Budget:** tokens, cost or time | notebook 05 |

### Exercises
1. **Critic without code checks.** Remove `check_update` from `critic()` (LLM judgement only). Does it approve drafts that break the rules?
2. **Shared memory.** Save Reflexion's `memory` and pass it to a *fresh* run on a slightly different spec (for example, a Silver tier at 5%). How many attempts does it save?
3. **Different critic model.** Construct a second `LLM(...)` with another model or provider for the critic. Does a different model catch different issues?
