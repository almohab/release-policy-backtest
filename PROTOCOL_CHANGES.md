# Changes to the protocol

Every departure from, or addition to, `PROTOCOL.md` version 1.0.

| When (UTC) | What | Why | Results known at that time? |
|---|---|---|---|
| 2026-12-30 13:06 | Random forest uses 200 trees, each grown on half of the training sample | Protocol did not fix these; chosen for computing time | No |
| 2026-12-30 13:38 | Added, exploratory: contrasts for the *Average* policy, and for *Static* against *Retrain* | The protocol lists these policies but no test for them; the main results made the comparison relevant | **Yes** |
| 2026-12-30 13:38 | Added, exploratory: split-half agreement inside one period (noise ceiling) | Needed to tell change over time from chance | **Yes** |
| 2026-12-30 14:20 | Exact ties between candidates are broken by the fixed candidate order | The protocol did not say how. The first code broke ties by floating-point noise; an independent recomputation found this. It affects mainly *Highest net benefit* (Task A: 23.78 before, see `policy_results.csv` for the final value) | **Yes** |
| 2026-12-30 14:41 | Added, exploratory (Notebook 11): rank agreement without the recalibrated copies; ranking on the evidence of all earlier periods | Objections raised in the simulated peer review of the draft | **Yes** |

The ten confirmatory tests, their definitions and all policies are unchanged.
