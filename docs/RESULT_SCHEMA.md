# Result ledger schema

All experiments append JSON objects to `runs/ledger.jsonl`.

## Required fields

| field | type | description |
|---|---|---|
| `schema_version` | string | currently `1.0` |
| `run_id` | string | timestamp + experiment id + short hash |
| `timestamp_utc` | string | ISO-8601 UTC time |
| `experiment_id` | string | id from `configs/experiment_matrix.json` |
| `status` | string | planned/running/pass/fail/reject/promote/error |
| `git_sha` | string/null | current source revision |
| `command` | string/null | exact command or dry-run description |
| `params` | object | independent variables |
| `metrics` | object | measured values |
| `artifacts` | list[string] | paths to logs/reports/profiles |
| `decision` | string/null | promote/retry/reject/blocked |
| `notes` | string/null | human notes |

## Example

```json
{"schema_version":"1.0","run_id":"20260612T120000Z-M1_TILELANG_MOE_GEMM_SWEEP-ab12cd34","timestamp_utc":"2026-06-12T12:00:00Z","experiment_id":"M1_TILELANG_MOE_GEMM_SWEEP","status":"pass","git_sha":"ab12cd34","command":"python bench/microbench_moe.py ...","params":{"block_M":8,"block_N":128,"block_K":128},"metrics":{"kernel_us":37.2,"output_max_abs_diff":0.0009},"artifacts":["runs/artifacts/.../ncu.ncu-rep"],"decision":"promote","notes":"best p95 so far"}
```

## Summaries

`scripts/summarize_results.py` groups by `experiment_id`, counts statuses and prints latest metrics. The summary output is intentionally simple markdown so that every run can be pasted into an issue or PR.
