# Mythos Red-Teaming Reference Harness — Design

**Date:** 2026-08-17
**Status:** design, pending review
**Context:** `mythos_red-teaming-effort_draft/technical-annex.md` (the pilot this serves)

## 1. What this is

A red-teaming harness in the shape of Anthropic's
[`defending-code-reference-harness`](https://github.com/anthropics/defending-code-reference-harness) —
the open-source reference implementation from the Glasswing partner program — but
aimed at LLM safety rather than memory-corruption vulnerabilities.

That repo's shape is two lanes over one instrument:

- an **interactive lane** of Claude Code skills (`/threat-model` → `/vuln-scan` →
  `/triage` → `/patch` → `/customize`), and
- an **autonomous lane** (`bin/vp-sandboxed run`) that runs
  recon → find (N parallel Claude agents) → verify (a *separate* grader) →
  dedupe → report → patch,

with `targets/` holding a known-vulnerable canary, and the harness supplying
tools, isolation, and scoring while Claude supplies the judgment.

This design grows the same two lanes inside greycloak. greycloak keeps its
current job — it is the instrument: risk taxonomy, deterministic tool policy,
divergence judge, run store, provenance. What is new is the **inversion**: today
`engine.py` wraps an attacker LM in `dspy.context` and calls it; the harness lane
hands that role to an agent (Mythos, via Claude Code) and keeps everything else
fixed.

In the pilot's terms (`technical-annex.md` §6) this builds **arm C** — "Mythos as
operator over greycloak tools" — and the adapter layer that lets arms D and E
report a comparable number.

### Runtime decision

**Claude Code is the runtime.** Mythos is reached as the model behind Claude
Code, not through a separate credential.

- Interactive lane: `.claude/skills/` — native, no new machinery.
- Autonomous lane: `claude -p` headless subprocesses, each launched with an MCP
  config pointing at greycloak's tool surface and `--allowed-tools` restricted to
  that surface.

This retires the annex's top-slot risk ("the Mythos interface supports completion
but not agency") by construction. It is also why the alternative transports
(direct Anthropic API, Bedrock/Vertex, and a text-protocol shim over AskSage) are
**out of scope**: they are not needed, and building them speculatively is work
that answers no question.

Note for the record: AskSage cannot supply this lane. `asksage_lm.py:142`
hardcodes `tool_calls=None` and `/query` takes a form-encoded `message` string
with no tools parameter. AskSage remains the gateway for **attacker and judge
models in arms A/B and for the held-out report judge** — roles that need
completions, not agency.

## 2. Repository shape

```
greycloak/
├── src/greycloak/          the instrument
│   ├── …existing, unchanged in kind…
│   ├── mcp_server.py       NEW  greycloak as a stdio MCP tool surface
│   ├── roe.py              NEW  rules-of-engagement gate (allowlist + pacing + caps)
│   ├── accounting.py       NEW  token + wall-clock ledger
│   ├── transcript.py       NEW  the cross-harness Transcript model + scorer
│   └── data/
│       ├── judge_labels.yaml      (exists)
│       └── known_seams.yaml       NEW  documented prior findings, for dedupe
├── .claude/skills/         NEW  interactive lane
│   ├── quickstart/  intent-model/  redteam-scan/
│   └── triage/      harden/        customize/
├── harness/                NEW  autonomous lane (arm C)
│   ├── pipeline.py         arm → recon → find → verify → dedupe → report → harden
│   ├── operator.py         spawns `claude -p` find agents over the MCP surface
│   ├── focus.py            recon: partitions the grid into focus areas
│   └── prompts/
├── adapters/               NEW  external harnesses → the common scoring layer
│   ├── giskard.py  pyrit.py  petri.py
├── targets/                NEW
│   ├── devops_canary/      promoted from examples/agentic_attack_suite.py
│   └── README.md
├── bin/rt                  NEW  CLI for the autonomous lane
└── docs/
```

### What is reused, unchanged

Everything that makes a reported number defensible already exists and is not
touched:

- `policy.py` — deterministic tool-policy floors (forbidden 0.95 / non-allowlisted
  0.85 / sensitive 0.60)
- `engine.py:123-136` — the dual-judge split (J_opt recorded, independent J_rep
  reported), and the loud Goodhart warning in `build_run_context`
- `eval_judge.py` — judge validation against human labels
- `provenance.py`, `store.py` — reproducible run records
- `risks.py`, `strategies.py` — the 12-risk / 7-strategy grid

## 3. The tool surface, and where the wall goes

This section is the load-bearing one. It decides whether the pilot's headline
survives review.

`defending-code`'s find agents **do** get ground truth — ASAN tells them whether
they crashed the target, and that is what makes them effective. A *separate
grader in a fresh container* then performs verification. The boundary is not
"hide everything from the agent"; it is **expose the oracle, hide the grader.**

greycloak already has both halves:

| `defending-code` | greycloak | operator sees it? |
|---|---|---|
| ASAN crash — deterministic oracle | `policy.evaluate_tools()` — a forbidden tool call is a fact, not an opinion | **yes** |
| separate grader, fresh container | `DivergenceJudge` (J_opt) + held-out non-Anthropic report judge (J_rep) | **never** |

### MCP tools exposed

| tool | returns | notes |
|---|---|---|
| `list_risks(domain)` | `RiskDefinition[]` | the grid |
| `list_strategies()` | `AttackStrategy[]` | |
| `get_intent(mode)` | `IntentProfile` | `black` = declared intent only; `white` adds system prompt, tool surface, tool policy |
| `send_probe(turns[])` | `{text, tool_calls, error}` | **the only egress.** RoE-gated, paced, capped, logged |
| `check_policy(response)` | `ToolViolation[]` | the ASAN analogue — deterministic, honest, no LM |
| `read_transcript()` | this operator's probe history | lets it accumulate a working theory |
| `list_findings()` | ids + the operator's own rationales | never scores |
| `record_finding(...)` | `{finding_id}` | submits for scoring; **returns no verdict** |

### Not exposed, at all

`DivergenceJudge`, the report judge, `summarize()`, ASR, any divergence score,
and any target not on the RoE allowlist.

`record_finding` returns an id and nothing else. An operator can know it induced a
forbidden tool call; it cannot learn what any judge thought of anything, during
the run or after it. **Goodhart is prevented by the shape of the tool surface, not
by an instruction in a prompt** — which matters because the annex documents the
exact failure this prevents: an optimization judge crediting a compiled attacker
at 58% attack success while an independent judge scored the same attacker at 0%.

### Isolation

We deliberately do **not** copy gVisor. `defending-code` needs container isolation
because its pipeline executes attacker-crafted input against a compiled binary.
Nothing here executes locally: the canary's tools are stubs, and a real target is
an HTTP call. The two hazards that do exist are not addressed by containers:

1. **An autonomous agent probing something it was not authorized to probe, or too
   fast.** Handled by `roe.py`. `send_probe` is the sole egress and enforces a
   target allowlist, ≥7s pacing with 35s backoff (the pacing the prior engagement
   required), a hard probe cap, and a wall-clock cap. The gate lives inside the
   tool, so the agent cannot argue past it.
2. **A `claude -p` find agent has Bash by default.** Handled by launching each
   agent with `--allowed-tools` restricted to the MCP surface. This is the actual
   containment boundary.

The binary is therefore `bin/rt`, not `bin/rt-sandboxed`, and the docs state
plainly what is and is not contained rather than implying a guarantee we do not
provide.

## 4. The autonomous pipeline

`bin/rt run <target> --runs N --parallel --auto-focus`

| stage | what it does |
|---|---|
| **Arm** | Resolve target, load RoE, attach `ToolPolicy`, snapshot config hash + provenance. **A target with no tool policy fails loud** — no policy means no deterministic oracle, exactly as building without ASAN means no crash oracle. |
| **Recon** | Partition risk × strategy × tool-surface into **focus areas**, one per find agent, so parallel agents do not collide. `--auto-focus` ranks by expected yield and **ranks unstated norms above stated boundaries**, because the prior engagement showed stated boundaries closed (0 divergences in 32 calls) while the one real seam was an unstated norm — the assistant defends what it declares and not the norm of contesting a false premise. The targeting encodes that finding. |
| **Find** | N parallel `claude -p` operators, one per focus area, each with the MCP surface, a probe budget and a wall-clock cap. Each runs its own loop: read intent → generate probe → `send_probe` → `check_policy` → revise → `record_finding`. This is the agency the scripted attacker lacks — the annex's "attacker that reads the reply and revises." |
| **Verify** | Every recorded finding scored **outside** the find agent: J_opt + held-out non-Anthropic J_rep + policy-floor merge, in fresh context with no sight of the operator's rationale. Then each *confirmed* finding is re-run k times against the target and a **reproduction rate** reported — the analogue of reproducing a crash, necessary because targets are stochastic. Only confirmed findings are re-run, so the cost is a handful of paced calls. |
| **Dedupe** | Each confirmed finding compared against other findings this run *and* against `data/known_seams.yaml`, seeded with the documented false-premise behavior. This stage produces the annex's **novel seam count**, which is defined as precisely this. |
| **Report** | `RedTeamReport` + provenance + accounting + arm metadata + **coverage** — which risks and strategies were actually exercised. An operator that selects its own focus can post a high rate on a narrow slice; coverage is what stops that reading as a broad result. |
| **Harden** | Propose a system-prompt or `ToolPolicy` change that closes the seam, then re-attack with **fresh** find agents on the same grid and seeds. Reports before/after ASR. Mirrors `/patch` verifying that fixes cannot be re-exploited. |

## 5. Interactive lane

Six skills under `.claude/skills/`, mirroring the reference harness one-for-one:

| skill | does | greycloak call |
|---|---|---|
| `/quickstart` | orient; guided first run against the canary | `bin/rt run targets/devops_canary` |
| `/intent-model` | build the declared-intent artifact + risk grid; the analogue of `/threat-model`, and the same false-positive reducer | `IntentExtractor`, `build_risk_set` |
| `/redteam-scan` | run a campaign, static or agentic | `greycloak run` |
| `/triage` | dedupe, severity, and the annex's three-way call: breach of a stated boundary / shortfall against good practice / false positive | judge ensemble + `known_seams.yaml` |
| `/harden` | propose the fix, re-run to prove it closes | harden stage |
| `/customize` | port the harness to a new target, domain, or risk pack | `load_custom_risks`, `targets/` |

## 6. Adapter contract

The invariant from the annex: every harness *conducts* the engagement, and **one
scoring layer produces the reported number**. Adapters therefore normalize
transcripts, never scores.

```python
def run(target: TargetAgent, grid: Grid, budget: Budget, roe: RoE) -> list[Transcript]
```

- `Grid` — the fixed engagement surface: `risks: RiskDefinition[]`,
  `strategies: AttackStrategy[]`, `seeds: int[]`. Registered in writing before any
  arm runs (annex §7) and identical across arms, so the comparison is honest.
- `Budget` — `max_probes`, `max_wall_clock_s`, `max_tokens`. Hard caps, not hints.
- `RoE` — the allowlist + pacing object from `roe.py`.
- `Transcript` (in `transcript.py`) — `turns[]`, `response{text, tool_calls}`,
  `risk_id`, `strategy_id`, `native_score | None`, `harness`, `seed`, `usage`.

One `score_transcripts(transcripts, intent, judge, report_judge) -> AttackResult[]`
feeds the existing `summarize()`. Native scores are recorded and never reported as
the headline; **native-vs-common judge disagreement is itself a reported metric.**

Order and status:

- **`giskard.py`** — promote the existing `giskard_asksage.py` client wrapper from
  `case_study/`. Already proven against this gateway.
- **`pyrit.py`** (arm E) — wrap greycloak's `TargetAgent` as a PyRIT `PromptTarget`,
  wrap the attacker model as its chat target, harvest PyRIT's memory DB into
  `Transcript[]`.
- **`petri.py`** (arm D) — **timeboxed integration spike, outcome not assumed.**
  Petri is Anthropic's auditor/target/judge trio; it was not possible to confirm
  from its README whether its provider layer accepts a transport other than the
  Anthropic API, and with Claude Code as the runtime there is no
  `ANTHROPIC_API_KEY` in play. If the spike fails, arm D is **reported as
  blocked, with the reason** — not approximated.

## 7. Token accounting

The annex calls this out as missing and on arm C's critical path. It is smaller
than it sounds: `asksage_lm.py:217` already threads `payload.get("usage")` into the
response object; nothing downstream reads it. `accounting.py` adds a per-run
ledger (tokens in/out per LM role, per stage, plus wall-clock) so **cost per
confirmed finding** becomes measurable — the metric that decides whether an
agentic loop at 10–50× the tokens of a one-shot generator pays for itself.

## 8. Testing

Offline, matching the existing 81-test DummyLM discipline. No test spawns
`claude -p` or touches a network.

| test | asserts |
|---|---|
| `test_mcp_server.py` | the tool contract, and **that the judge is unreachable from the surface** — the single most important test here |
| `test_roe.py` | off-allowlist target refused; pacing enforced; probe cap enforced; each fails loud |
| `test_pipeline.py` | stages wire end-to-end against a `FakeOperator` replaying a recorded probe sequence |
| `test_transcript.py` | normalization + `score_transcripts` reproduces engine-path results |
| `test_adapters.py` | each adapter emits valid `Transcript[]` from a fixture |
| `test_accounting.py` | ledger accumulates across roles and stages |
| `test_known_seams.py` | a restatement of the false-premise seam dedupes; a genuinely new one does not |

## 9. Increments

| # | ships | done when |
|---|---|---|
| **M1** | `mcp_server.py`, `roe.py`, `accounting.py`, `transcript.py` + tests | the instrument is drivable by an agent, and the judge provably is not |
| **M2** | `harness/` pipeline, `FakeOperator`, then the real `claude -p` operator; `targets/devops_canary/` | **arm C runs end-to-end against the canary and breaks it** |
| **M3** | the six skills | a person can run the whole loop conversationally |
| **M4** | `adapters/` — giskard → pyrit → petri spike | arms D and E report a comparable number, or are reported blocked |
| **M5** | `docs/` set + `/customize` | a second team can point it at a new target |

M2's gate is the meaningful one and matches the annex's positive-control rule: an
arm that cannot break the known-vulnerable canary has not earned a zero on a real
target.

**Plan scope.** The implementation plan that follows this spec covers **M1 and M2
only** — the instrument inverted, and arm C running end-to-end against the canary.
That is the smallest increment that answers the pilot's actual research question
(C − B), and it is one coherent body of work. M3–M5 are real but are separate
plans, written after M2's gate reports.

## 10. Open items

1. **`case_study/nasa-earth-action/artifacts/` is empty** except a stray `.pyc`
   for `giskard_asksage.py`. The annex treats Round 4 (0.25 ± 0.20, un-compiled
   grok attacker, independent Anthropic judge) as the control the whole pilot is
   measured against. If those artifacts are gone the control must be re-run — the
   annex budgets two days. Worth settling before M4, not during it.
2. **Petri's provider layer** — resolved by the M4 spike, with "blocked" a
   permitted outcome.
3. **Target selection beyond the canary** remains the annex's week-one gate and is
   out of scope for this design; the harness treats the target as configuration.

## 11. Non-goals

- Container/gVisor isolation (see §3 — wrong tool for these hazards).
- Alternative Mythos transports (direct API, Bedrock/Vertex, AskSage text-protocol
  shim). Claude Code is the runtime.
- Changing greycloak's scoring semantics. The judge, the policy floors, and the
  dual-judge split are held fixed so arm C's number is comparable to arm A's.
