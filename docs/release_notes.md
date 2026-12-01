## MESSIER v1.0.3

This release corrects trial counts and model identifiers in TerminalBench, SWE-bench, and GSO.

- **Corpus.** 893,046 records from 31 benchmarks, 735 agents, 11,999 tasks, and 72,000 verifiers.
- **Data.** The release contains task definitions, results, verifier definitions, and 114,530 available trajectories.
- **TerminalBench.** Remove 4,952 duplicate attempts and keep 9,968 Agent Psychometrics outcomes as summaries rather than individual trials. Normalize the GLM-4.6 and Kimi K2 0905 model identifiers.
- **SWE-bench.** Remove 5,468 overlapping Verified imports and 491 zero-filled Pro entries without a recorded run.
- **GSO.** Exclude 94 zero-filled entries absent from the original evaluation reports.
- **Hugging Face.** Generate viewer-compatible Parquet exports alongside the original JSONL tables.
