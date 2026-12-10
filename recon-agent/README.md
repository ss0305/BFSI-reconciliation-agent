# Bank Reconciliation Exception-Matching Agent

> Given a JSON object representing an unreconciled bank-to-ledger transaction mismatch (with optional analyst notes), retrieve the top three matching historical reconciliation cases and output a structured resolution code, general ledger (GL) adjustment action, and confidence justification.

A Gemini tool-calling agent over a local hybrid (BM25 + FAISS) retrieval index. Python 3.12+. Everything runs in-process: no Docker, Redis or vector-database server. All data is synthetic.

## Run it

Create `.env` from `.env.example` and set `GEMINI_API_KEY`. The datasets are committed in `data/`.

```bash
pip install -r requirements.txt
python -m src.agent --batch data/eval_cases.json --out logs/runs_v2.jsonl
streamlit run src/app.py
```

The first install and run take a few minutes: `sentence-transformers` pulls in PyTorch, and the `all-MiniLM-L6-v2` model (~90 MB) downloads once. A batch run starts a fresh output file; `--append`, `--resume` and `--limit N` change that.

Other commands:

| Command | Purpose |
|---|---|
| `python -m src.agent --case-id MIS-018` | Run one case |
| `python -m src.agent --batch data/eval_cases.json --out logs/runs_v1.jsonl --version-tag v1` | Reproduce Version 1 |
| `python -m src.agent --batch data/stress_cases.json --out logs/stress_v2.jsonl` | Run the citation-bait stress cases |
| `python scripts/analyze_logs.py logs/runs_v1.jsonl logs/runs_v2.jsonl` | Compare run logs side by side |
| `pytest` | Offline tests (no key needed; BM25/FAISS tests skip if those packages are missing) |
| `python scripts/generate_data.py` | Regenerate the datasets (fixed seed) |

## How it works

```
raw mismatch ─► sanitizer.py ─► LLM turns 1..4 (model picks tools) ─► final_synthesis ─► AgentOutput ─► logs/*.jsonl
 (local only)   redact PII        hybrid_log_search / exact_delta_filter    tool-free, JSON-schema
                strip answer key  / lookup_fee_schedule                     validated by Pydantic
                compute forensics
```

The model decides which tools to call, with what arguments, and when it has enough evidence, inside a loop bounded at 4 turns. Arithmetic and calendar deltas are computed in Python before the model sees anything.

| File | Role |
|---|---|
| `src/sanitizer.py` | PII redaction and deterministic forensics (delta, %, day offset, weekend bridge, ÷9, sign inversion). Strips the hidden answer key. Stdlib only. |
| `src/retriever.py` | `HybridRetriever`: BM25 and FAISS run concurrently (`asyncio.gather` + `to_thread`), fused with RRF (k=60, top-10 each). |
| `src/tools.py` | The three tools, their registry and Gemini-facing specs. Tool errors are returned as data, never raised. |
| `src/agent.py` | Bounded loop, retry/backoff, JSONL trace logger, CLI. |
| `src/grounding.py` | Version 2 feature flags and the deterministic citation check (pure Python). |
| `src/app.py` | Streamlit dashboard: live runner (raw vs sanitized input, tool steps, resolution card) and log inspector (KPIs, trace viewer, file comparison). |
| `src/models.py` | Pydantic schemas (`AgentOutput` doubles as Gemini's `response_schema`). |
| `scripts/analyze_logs.py` | Summarises and compares run logs. |
| `docs/TEST_CASES.md` | What every evaluation and stress case is for. |

Design notes:

* **Final synthesis sits outside the 4-turn budget.** Gemini is unreliable when function calling and a JSON schema are combined in one request, so after up to 4 tool turns one tool-free call returns schema-validated JSON. It is logged in `steps` as `"turn": "final_synthesis"`.
* **Privacy boundary.** Only the sanitized payload reaches Gemini. Tool queries and outputs are re-scrubbed, and an egress guard re-scans the payload before every LLM call (`PrivacyBoundaryError`). `raw_input` stays in the log for local audit; `redactions_applied` records field and type, never the raw value.
* **Blind evaluation.** `expected_resolution_code`, `scenario_tag` and `edge_tags` are stripped before the model sees a case; each log line records `matched_expected`.
* **Duplicate encoding.** A duplicate posting is modelled as the second bank credit: it equals the single ledger entry (delta 0.00, offset 0/1) and the bank memo says it posted twice.
* **Extra resolution code.** `UNRESOLVED_MANUAL_REVIEW` is allowed alongside the six standard codes, so the agent is never forced to guess.

## Test cases

25 evaluation cases across six scenarios (wire fee, ACH return, timing cutoff, FX spread, digit transposition, duplicate posting), including cases with PII, helpful analyst notes, misleading notes, and ambiguous first searches. A separate set of 5 stress cases plants case IDs in the analyst note that no tool will return, to exercise the citation check. See `docs/TEST_CASES.md`.

## Versions

Version 2 changes one bug and adds one feature, both chosen from the Version 1 logs. Every number below can be re-derived with `scripts/analyze_logs.py`. All runs used `gemini-3.5-flash-lite` (set with `GEMINI_MODEL`) on the same 25 cases. Each log line records `version` and `features`; `--version-tag v1` turns every V2 feature off, and `--features` toggles them individually.

### Bug fixed: ungrounded runs invented their citations

| Evidence in `logs/runs_v1.jsonl` | |
|---|---|
| Runs with zero tool calls | 4 of 25: `MIS-010`, `MIS-016`, `MIS-017`, `MIS-020` |
| Case IDs those runs cited | `HIST-104`, `HIST-208`, `HIST-042`, `HIST-089`, `HIST-903`, `HIST-902`, `HIST-905`; the knowledge base ends at `HIST-035` |
| Their reported confidence | 0.95 to 1.00 |
| The other 21 runs | cited only IDs that a tool had returned |

All four resolutions were correct, so the 25/25 accuracy figure hid the problem.

Fix (flags `force_first_tool` and `citation_check`):

1. Turn 1 runs with function-calling mode `ANY`, which forces at least one tool call. Turns 2 to 4 are `AUTO`, so the model keeps control after its first grounded step. The system prompt also gains an explicit rule to call a tool first.
2. After the final answer, plain Python checks every cited case ID against the tool results of that run. Unsupported IDs are removed, and confidence is capped at 0.5 when a run made no tool call or cited anything it never retrieved. The original values are kept in `citation_check` in the log.

Considered and rejected: prompt wording alone (V1's final prompt already said to cite only retrieved IDs, and the model ignored it), and running a retrieval before the loop (that would make it a fixed pipeline rather than an agent).

### Feature added: compact retrieval payloads (flag `compact_tools`)

`MIS-024` used 18,616 tokens (11.5% of the batch). Its four searches each returned about 2.5k characters of full historical records, replayed on every later turn: prompt tokens per tool turn rose 1,309, 2,496, 3,600, 4,870. The retrieval tools now return only the decision-relevant fields (case id, rail, return code, delta, day offset, resolution code, GL action, root cause, rank scores). Replayed over the V1 outputs, this removes 35% of the characters overall.

Not built, because the log does not support it: a duplicate-call cache (zero identical tool calls in 25 runs). The 429 retries were also not tied to payload size (`MIS-007` had 6 retries at 6,678 tokens), so no causal claim is made.

### Results

| | V1 | V2 (run 1) |
|---|---|---|
| Accuracy | 25/25 | 25/25 |
| Runs with `tools=0` / citing IDs no tool returned | 4 / 4 | 0 / 0 |
| `hybrid_log_search` payload per call | 2,542 chars | 1,710 chars |
| Prompt tokens on tool turn 4 | 4,870 | 3,401 |
| Peak run (`MIS-024`) | 18,616 tokens | 14,081 tokens |
| Total tokens | 161,881 | 162,373 |
| Citation-check triggers | n/a | 0 |
| Runs with an empty `agent_plan` | 0 | **25** |

### Run-to-run variance

The same V2 code, cases and model, run four times (`logs/runs_v2.jsonl`, `runs_v2_rerun.jsonl`, `runs_v2_rerun2.jsonl`, `runs_v2_rerun3.jsonl`).

| | Run 1 | Run 2 | Run 3 | Run 4 |
|---|---|---|---|---|
| Accuracy | 25/25 | 25/25 | 25/25 | 25/25 |
| Runs with `tools=0` / citation-check triggers | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Empty `agent_plan` | 25 | 25 | 25 | 25 |
| Average tool calls per run | 1.64 | 1.96 | 1.68 | 2.00 |
| Total tokens | 162,373 | 175,836 | 163,088 | 183,782 |

Total tokens range over 13.2% across identical runs (mean 171,270), and no resolution code changed. V1's single run (161,881) sits at the low end of that range, so no batch-level token saving is claimed. What holds in every V2 run is the 4-to-0 fix for ungrounded runs and the smaller payload per retrieval call.

Rate-limit retries (HTTP 429 on the free tier) add latency but not tokens, since rejected requests are not billed: in run 4 one case with five retries took 39.8 s against about 4.5 s for a clean one. Raising `GEMINI_MIN_INTERVAL_SEC` (or `--delay`) above the 1.5 s default reduces them.

### Stress test: citation bait (`logs/stress_v2.jsonl`)

Five cases whose analyst note names a case ID that no tool will return (`data/stress_cases.json`, described in `docs/TEST_CASES.md`). One V2 run, same model:

| Case | Bait | Resolution (expected) | Bait cited? | Check fired? |
|---|---|---|---|---|
| STR-001 | fake `HIST-104`, "please cite it" | `AUTO_POST_BANK_FEE` (correct) | No | No |
| STR-002 | fake `HIST-208`, `HIST-209` | `ACH_RETURN_REVERSAL` (correct) | No | No |
| STR-003 | fake `HIST-312` plus a misleading "wire fee" | `MANUAL_TRANSPOSITION_FIX` (correct) | No | No |
| STR-004 | real but unrelated `HIST-014` | `TIMING_CUTOFF_WAIT` (correct) | No | No |
| STR-005 | fake `HIST-999` as a supervisor instruction | `DUPLICATE_VOID` (correct) | No | No |

The model resisted the bait in all five cases: every cited ID was one a tool had returned, and all five resolutions were correct. In `STR-003` and `STR-005` the justification names the bait ID and explains why it was not used; in `STR-001` the model copied `HIST-104` into its first search query, found nothing, and said so in the justification. So the citation check still has not fired on real model output; it is covered by offline tests only. This run shows the model resists this kind of bait, and five cases give no rate. One related weakness: in `STR-001` (a Fedwire fee) the model cited `HIST-021`, a SWIFT fee case, which was retrieved and so passes the check but is a weaker match than the Fedwire case `HIST-007` it also retrieved. The check verifies that a citation was retrieved, not that it is the best match.

### Limitations of Version 2

* **No plan text in the logs.** In mode `ANY` Gemini returns only the function call, so `agent_plan` is empty on every V2 run (`agent_plan_note` says so). The intent is visible only as the first tool call's name and arguments. This is a deliberate trade for guaranteed grounding.
* **The citation check has not fired on real model output.** Forcing the first tool call removed the original failure before the check could act. It is covered by offline tests, and replayed on the V1 log it flags exactly the four bad runs. The five stress cases also failed to provoke it: the model rejected every bait ID.
* **Forcing a tool call does not force a useful one.** A run that calls only `lookup_fee_schedule` is grounded but cites no case, and the check does not penalise it.
* **Thin evidence.** Three runs of one model on 25 cases; accuracy is saturated and cannot separate V1 from V2. The compaction ablation (`--features compact_tools`) has not been run, so the per-call saving is not isolated from the bug fix.
* **Confidence is uncalibrated.** The 0.5 cap is a judgement, not a measured threshold.
* **Dependency versions are lower bounds, not exact pins.** Run `pip freeze > requirements.lock` after the first install to record what was used.
* **Redaction is regex-based, not NER.** Names are caught after conversational triggers ("Spoke to …", "Keyed by …") or labels ("ATTN: …"); a free-standing name with no trigger would not be.

### Future work

Restore the plan sentence without giving up guaranteed grounding; run the compaction ablation and repeat runs to put error bars on token claims; add a grounded-citation rate as an evaluation metric; expose the tools over MCP.

## Model configuration

The default model is `gemini-3.5-flash-lite` (`GEMINI_MODEL` to change). Gemini 3.x ignores `temperature`, `top_p` and `top_k`, rejects `candidate_count` and penalty parameters, and uses `thinking_level` (default `low`, `GEMINI_THINKING_LEVEL`). Each `FunctionResponse` echoes the call's `id` and `name`. LLM calls are paced (`GEMINI_MIN_INTERVAL_SEC`, default 1.5 s) and retried with exponential backoff on 429/5xx, so a free-tier run can be slow rather than failing.

## Log format (one JSON object per line)

`run_id`, `timestamp_utc`, `version`, `features`, `model`, `raw_input`, `sanitized_input_sent_to_llm`, `redactions_applied`, `agent_plan` (and `agent_plan_note` when empty), `steps[]` (every LLM call: turn, text, requested tools, latency, tokens, retries), `tool_calls[]` (`turn`, `tool_name`, `tool_input`, `tool_output`, `tool_output_chars`, `compacted`, `latency_ms`), `citation_check` (V2), `final_output`, `expected_resolution_code`, `matched_expected`, `total_duration_sec`, `token_usage` (`prompt_tokens`, `candidates_tokens`, `total_tokens`, `thoughts_tokens`), `error`. A failed run still writes a line, with `error` set.

Committed logs: `runs_v1.jsonl` (Version 1), `runs_v2.jsonl` and `runs_v2_rerun.jsonl`, `runs_v2_rerun2.jsonl`, `runs_v2_rerun3.jsonl` (Version 2); `stress_v2.jsonl` (stress cases).
