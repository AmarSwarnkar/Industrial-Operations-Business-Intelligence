# Business insights and evidence status

## Current status

**No dataset rows were downloaded or analyzed in this environment. No numeric insight or before/after result is asserted here.** DNS resolution for Zenodo was unavailable during preparation. The repository provides reproducible transformation logic and dashboard questions; populate this report only after the actual version 2 source files have been run through the workflow.

The dataset record describes real operational data from one heavy-clay production line and documents a correction to planned-time recording in the baseline data. This is source documentation, not a result computed by this project.

## Analysis to complete from reproduced data

1. Compare planned-time-weighted source OEE and its source components by period and date.
2. Compare total, good, and derived rejected quantities; calculate reject rate as rejected units / total units.
3. Rank downtime minutes and event counts by stop reason, type, location, period, and date.
4. Check whether event durations reconcile with source daily planned/unplanned stop totals; report any mismatch rather than forcing a match.
5. If users provide documented cost rates, calculate separate downtime-cost and scrap-cost scenarios and show the assumptions beside the outputs.

## Interpretation guardrails

- Before/after differences are descriptive, not causal evidence of Lean Six Sigma impact.
- This is one production line; do not generalize to all manufacturing or plants.
- Stop events are not maintenance work orders. Do not claim MTTR, MTBF, maintenance productivity, or avoided downtime without a verified event definition and required fields.
- Cost measures are hypothetical scenarios until supported by plant-specific rates.
- Do not add values to this report until generated from the downloaded source data and validated.
