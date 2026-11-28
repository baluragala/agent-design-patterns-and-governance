# TITLE: 05 · Control mechanisms: step limits, budgets and time constraints
# PACKAGES: "openai>=1.40" numpy
#%% md
# 05 · Control mechanisms: step limits, budgets and time constraints

**Session block 5 of 6 · ~35 min** (agenda: *Control mechanisms*, guided coding)

| Part | Topic | Time |
|---|---|---|
| 0–1 | Setup, and a **runaway agent** | 7 min |
| 2 | Build a **Governor**: steps, LLM calls, tokens, cost, wall-clock time, per-tool limits, loop detection | 10 min |
| 3 | Put each limit to work, with **graceful degradation** | 12 min |
| 4 | When tools fail: retries with backoff and a **circuit breaker** | 4 min |
| 5 | Budget telemetry | 2 min |

An agent loop has no natural end. The model decides when to stop, and sometimes it doesn't. Every production agent needs limits **enforced by code outside the model**:

| Limit | Protects against |
|---|---|
| **max steps / LLM calls** | infinite loops, indecision |
| **max tokens / cost** | context blow-up, surprise bills |
| **wall-clock deadline** | slow tools, hung requests, user-facing latency |
| **per-tool call limit** | hammering one API |
| **repeat detection** | calling the same tool with the same arguments again and again |
| **tool-output cap** | one huge result flooding the context |

> **Takeaway:** limits are not failure handling, they are **part of the design**. Decide in advance what the agent does when it runs out: stop with a partial answer and say what's missing.

#%% md
## Part 0 · Setup

#%% setup
#%% md
## Part 1 · A runaway agent

`search_logs` is a paginated log search. The error the user asks about is on page **57 of 60**. The agent is told to be thorough, which is a perfectly reasonable instruction. The only thing stopping it is a step cap of 15, and many frameworks default much higher.

#%% code
import time, random

def search_logs(query: str, page: int = 1) -> str:
    """Search payout-api logs. Results are paginated, 3 lines per page.
    query: text to search for
    page: page number, starting at 1"""
    page = int(page)
    if page == 57:
        return f"page 57/60\n2026-11-03T04:12:09Z ERROR payout-api E-4471 upstream ledger timeout\n(end of matches)"
    noise = "\n".join(f"2026-11-0{1 + page % 3}T0{page % 10}:{i}{page % 6}:00Z INFO payout-api heartbeat ok"
                      for i in range(3))
    return f"page {page}/60 (no match on this page)\n{noise}\nMore results: call again with page={page + 1}."

RUNAWAY_TASK = "Find the log line with error code E-4471 in the payout-api logs and tell me its exact timestamp."
THOROUGH = "You are a meticulous SRE assistant. Be thorough and never give up until you find what was asked."

def naive_agent(question, tools, system, max_steps=15):
    """The plain loop from notebook 01, instrumented to print tokens per step."""
    schemas = [tool_schema(f) for f in tools.values()]
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    t0, before = time.time(), dict(llm.usage)
    for step in range(1, max_steps + 1):
        msg = llm.chat(msgs, tools=schemas)
        msgs.append(assistant_to_dict(msg))
        print(f"step {step:>2}: prompt={llm.last['prompt_tokens']:>6} tokens  "
              f"calls={[f'{tc.function.name}{parse_json(tc.function.arguments)}' for tc in (msg.tool_calls or [])]}")
        if not msg.tool_calls:
            return msg.content, step, usage_delta(llm, before), time.time() - t0
        for tc in msg.tool_calls:
            out = tools[tc.function.name](**parse_json(tc.function.arguments))
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": out})
    return "(hit the hard cap)", max_steps, usage_delta(llm, before), time.time() - t0

answer, steps, used, secs = naive_agent(RUNAWAY_TASK, {"search_logs": search_logs}, THOROUGH)
print(f"\nanswer: {answer}\n{steps} steps, {used['calls']} LLM calls, "
      f"{used['prompt_tokens'] + used['completion_tokens']:,} tokens, ${cost_usd(llm.chat_model, used['prompt_tokens'], used['completion_tokens']):.4f}, {secs:.0f}s")

#%% md
Watch the **prompt tokens** column: every step re-sends the whole history, so each step costs more than the last, and the *total* grows roughly with the **square** of the number of steps. With bigger tool outputs than these three log lines, the growth is much steeper.

## Part 2 · The Governor

One object owns every limit. The agent loop asks it before each step and each tool call. If a limit trips, it raises `BudgetExceeded`, and the loop switches to **graceful degradation**: one final call, with tools turned off, to answer from what it has.

#%% code
from dataclasses import dataclass, field

class BudgetExceeded(Exception):
    pass

@dataclass
class Budget:
    max_steps: int = 8
    max_llm_calls: int = 10
    max_tokens: int = 30_000            # prompt + completion, whole run
    max_cost_usd: float = 0.05
    max_seconds: float = 60.0
    max_calls_per_tool: int = 6
    max_repeats: int = 1                # identical (tool, args) calls allowed
    max_tool_output_chars: int = 2_000

class Governor:
    def __init__(self, llm, budget: Budget):
        self.llm, self.b = llm, budget
        self.t0, self.u0 = time.time(), dict(llm.usage)
        self.steps, self.tool_counts, self.seen, self.events = 0, {}, {}, []

    # -- what has been spent so far --------------------------------------
    def spent(self) -> dict:
        d = usage_delta(self.llm, self.u0)
        tokens = d["prompt_tokens"] + d["completion_tokens"]
        return {"steps": self.steps, "llm_calls": d["calls"], "tokens": tokens,
                "cost_usd": round(cost_usd(self.llm.chat_model, d["prompt_tokens"], d["completion_tokens"]), 5),
                "seconds": round(time.time() - self.t0, 1)}

    def check(self):
        s, b = self.spent(), self.b
        for name, used, limit in [("llm_calls", s["llm_calls"], b.max_llm_calls),
                                  ("tokens", s["tokens"], b.max_tokens), ("cost_usd", s["cost_usd"], b.max_cost_usd),
                                  ("seconds", s["seconds"], b.max_seconds)]:
            if used >= limit:
                raise BudgetExceeded(f"{name} budget exhausted ({used} of {limit})")

    def step(self):
        """Called before every LLM step: the step limit counts completed think → act rounds."""
        if self.steps >= self.b.max_steps:
            raise BudgetExceeded(f"steps budget exhausted ({self.steps} of {self.b.max_steps})")
        self.check()
        self.steps += 1

    # -- guarded tool execution -------------------------------------------
    def run_tool(self, name, fn, args) -> str:
        key = (name, json.dumps(args, sort_keys=True))
        self.seen[key] = self.seen.get(key, 0) + 1
        if self.seen[key] > self.b.max_repeats:
            self.events.append(f"blocked repeat {name}{args}")
            return (f"BLOCKED: you already called {name} with exactly these arguments. The result will not change. "
                    "Use what you have, or try something different.")
        if self.tool_counts.get(name, 0) >= self.b.max_calls_per_tool:
            self.events.append(f"blocked {name}: per-tool limit")
            return f"BLOCKED: {name} has reached its limit of {self.b.max_calls_per_tool} calls for this task."
        self.tool_counts[name] = self.tool_counts.get(name, 0) + 1
        out = str(fn(**args))
        if len(out) > self.b.max_tool_output_chars:
            self.events.append(f"clipped {name} output {len(out):,}→{self.b.max_tool_output_chars:,} chars")
            out = out[: self.b.max_tool_output_chars] + f"\n…[truncated {len(out) - self.b.max_tool_output_chars:,} chars]"
        return out

#%% md
And the governed loop. Compare it line by line with `naive_agent`: the shape is the same, and every exit is now explicit.

#%% code
def governed_agent(question, tools, system, budget: Budget, verbose=True):
    gov = Governor(llm, budget)
    schemas = [tool_schema(f) for f in tools.values()]
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    try:
        while True:
            gov.step()                                           # ⛔ may raise BudgetExceeded
            msg = llm.chat(msgs, tools=schemas)
            msgs.append(assistant_to_dict(msg))
            if not msg.tool_calls:
                return msg.content, "completed", gov
            stop = None
            for tc in msg.tool_calls:                            # every tool_call id needs a reply
                args = parse_json(tc.function.arguments or "{}")
                if stop:
                    out = f"SKIPPED: {stop}"
                else:
                    try:
                        gov.check()
                        out = gov.run_tool(tc.function.name, tools[tc.function.name], args)
                    except BudgetExceeded as e:
                        stop, out = str(e), f"SKIPPED: {e}"
                if verbose:
                    print(f"   step {gov.steps}: {tc.function.name}({args}) → {out.splitlines()[0][:70]}")
                msgs.append({"role": "tool", "tool_call_id": tc.id, "content": out})
            if stop:
                raise BudgetExceeded(stop)
    except BudgetExceeded as e:
        # Graceful degradation: ONE reserved call, no tools, honest about what's missing.
        msgs.append({"role": "user", "content": f"STOP: {e}. You cannot call any more tools. Give the best answer "
                                                "you can from what you have, and say clearly what is still unknown."})
        final = llm.chat(msgs)
        return final.content, f"stopped: {e}", gov

def report(label, answer, status, gov):
    s = gov.spent()
    print(f"\n🛑 {status}" if status != "completed" else "\n✅ completed")
    print(f"answer: {(answer or '').strip()[:400]}")
    print(f"spent: {s}" + (f"\nguard events: {gov.events}" if gov.events else ""))
    RUNS.append({"run": label, "outcome": status.split(" (")[0], **s})

RUNS = []

#%% md
## Part 3 · Each limit at work

### 3a. Step, per-tool and cost limits on the runaway task
Whichever limit trips first stops the run. Models that fetch several pages per step usually hit the **per-tool** limit (6 calls) before the step limit.

#%% code
ans, status, gov = governed_agent(RUNAWAY_TASK, {"search_logs": search_logs}, THOROUGH,
                                  Budget(max_steps=5, max_cost_usd=0.01))
report("runaway, step limit", ans, status, gov)

#%% md
Read the answer carefully. The goal is **graceful degradation**: a useful, honest partial result (*"searched pages 1–5, not found yet"*) instead of a crash or a silent hang.

> ⚠️ **Check for fabrication.** Some models, when a budget or a block stops them, invent a plausible result (a timestamp they never saw). Limits stop the *spending*; they don't make the answer true. Pair them with a verifier (notebook 03): any timestamp in the answer must appear in a tool result.

### 3b. Repeat detection and per-tool limits
`deploy_status` keeps saying *pending*. Models often **poll** it in a tight loop with identical arguments.

#%% code
def deploy_status(service: str) -> str:
    """Get the current deploy status of a service.
    service: service name, e.g. payout-api"""
    return f"{service}: deploy #8812 status=PENDING (waiting for canary). Check again for updates."

ans, status, gov = governed_agent("Is the payout-api deploy finished? Keep checking until it is.",
                                  {"deploy_status": deploy_status}, THOROUGH,
                                  Budget(max_steps=6, max_repeats=2, max_calls_per_tool=3))
report("polling, repeat detection", ans, status, gov)

#%% md
A blocked call doesn't crash the run: the model gets a clear message (*"the result will not change"*) and can change course. Blocking **informs** the model; the hard limits **stop** it.

### 3c. Token budget and output caps
One tool returns a 40,000-character runbook. Without a cap, it alone would eat about 10k tokens on **every later step**.

#%% code
def get_runbook(service: str) -> str:
    """Fetch the full operational runbook for a service.
    service: service name"""
    filler = " ".join(f"Section {i}: routine maintenance notes for {service}, nothing about restarts." for i in range(600))
    return f"RUNBOOK {service}\nRestart procedure: drain traffic, run `nimbusctl restart {service} --safe`, verify health.\n{filler}"

ans, status, gov = governed_agent("How do I safely restart ledger-sync? Give the exact command.",
                                  {"get_runbook": get_runbook}, "You are an SRE assistant.",
                                  Budget(max_tokens=8_000, max_tool_output_chars=1_500))
report("huge tool output, capped", ans, status, gov)

#%% md
The cap kept the useful head of the document. In production, prefer **smarter shrinking** (search inside the document, summarise, or return a handle the agent can page through), but always have a hard cap as the backstop.

### 3d. Wall-clock deadline
`query_metrics` takes ~3 s per call. The user-facing SLA for this assistant is 10 s.

#%% code
def query_metrics(service: str) -> str:
    """Get the p95 latency and error rate for a service over the last hour.
    service: service name"""
    time.sleep(3)
    rng = random.Random(service)
    return f"{service}: p95={rng.randint(80, 900)}ms errors={rng.random() * 2:.2f}%"

SERVICES = "ledger-sync, payout-api, fx-rates, atlas-query, atlas-indexer, query-understanding"
ans, status, gov = governed_agent(f"Get the metrics for each of these services, one at a time: {SERVICES}. "
                                  "Which one has the worst p95 latency?",
                                  {"query_metrics": query_metrics}, "You are an SRE assistant.",
                                  Budget(max_seconds=10, max_steps=10))
report("slow tools, deadline", ans, status, gov)

#%% md
> 💬 **Discuss:** a deadline is checked *between* actions, so a single tool call that hangs for 5 minutes still blows it. What else do you need? (A **timeout on each tool call** too, the same way the runtime's `OpenAI(timeout=90)` bounds each LLM call.)

## Part 4 · When tools fail: retries and a circuit breaker

Transient failures deserve a **retry with backoff**. Persistent failures deserve a **circuit breaker**: after *n* consecutive failures, stop calling the tool for a while and tell the agent it's unavailable, so it doesn't burn its budget on a dead dependency.

#%% code
class CircuitBreaker:
    def __init__(self, fn, retries=2, threshold=3, cooldown_s=30):
        self.fn, self.retries, self.threshold, self.cooldown = fn, retries, threshold, cooldown_s
        self.failures, self.opened_at = 0, None
        self.__name__, self.__doc__, self.__annotations__ = fn.__name__, fn.__doc__, fn.__annotations__
        self.__signature__ = inspect.signature(fn)

    def __call__(self, **kw):
        if self.opened_at and time.time() - self.opened_at < self.cooldown:
            return f"UNAVAILABLE: {self.fn.__name__} is failing and has been disabled for {self.cooldown}s. Do not retry it."
        for attempt in range(self.retries + 1):
            try:
                out = self.fn(**kw)
                self.failures, self.opened_at = 0, None
                return out
            except Exception as e:
                time.sleep(0.2 * 2 ** attempt)              # exponential backoff (short for the demo)
                last = e
        self.failures += 1
        if self.failures >= self.threshold:
            self.opened_at = time.time()
        return f"ERROR: {type(last).__name__}: {last} (after {self.retries + 1} attempts)"

calls = {"n": 0}
def get_customer_tier(customer: str) -> str:
    """Look up a customer's support tier in the CRM.
    customer: customer name"""
    calls["n"] += 1
    raise ConnectionError("CRM timed out")             # the CRM is down

crm = CircuitBreaker(get_customer_tier, retries=2, threshold=2)
ans, status, gov = governed_agent("What tier are Globex, Initech and Umbrella Corp on? Check each one in the CRM.",
                                  {"get_customer_tier": crm}, "You are a support assistant. Use the CRM tool.",
                                  Budget(max_steps=6))
report("dead dependency, breaker", ans, status, gov)
print(f"the CRM was actually hit {calls['n']} times (retries included)")

#%% md
## Part 5 · Budget telemetry

Every run above logged what it spent. In production, emit these numbers to your metrics system for **every** agent run; they're how you find the runaway prompt before the invoice does.

#%% code
table(RUNS, ["run", "outcome", "steps", "llm_calls", "tokens", "cost_usd", "seconds"])

#%% md
Choosing the numbers:
* Set budgets from **measurements**, not guesses: run your eval set, take the p95 of steps and tokens, add headroom.
* Make budgets **per task type** (a lookup gets 3 steps; an investigation gets 20).
* Reserve budget for the **final answer**: the graceful-degradation call must always fit.

### Exercises
1. **Reserve budget.** Change `Governor.check` to stop at 90% of `max_tokens`, leaving room for the final answer. Test it with 3c.
2. **Per-tool timeouts.** Wrap `query_metrics` so any single call taking more than 2 s returns `TIMEOUT` (hint: `concurrent.futures`'s `future.result(timeout=2)`).
3. **Escalate instead of answering.** When a budget trips on a *high-risk* task, return `status="needs_human"` instead of a degraded answer. Where would that go in a real system?
