# Cloud migration evidence ledger

This file describes target patterns, not proof that private workloads have migrated. A row becomes **Verified** only after a named owner records a dated deployment artifact, live health check, and rollback path in an appropriately private system. Do not add customer names, private project IDs, phone numbers, credentials, or protected data here.

| Workload / capability | Target pattern | Public evidence in this repo | Status |
| --- | --- | --- | --- |
| TPU v5e Spot burst | Ephemeral TPU VM, deadline, checkpoint, post-delete inventory | Dry-run planner only; no live provisioning | Reference implementation |
| Walk-forward experiments | Local NumPy CSV trainer; export metrics/weights | Unit tests over explicit test inputs | Local component only |
| RL/self-play policy fit | Recorded episode CSV; deterministic least-squares baseline | Unit tests over explicit test inputs | Local component only |
| Multimodal semantic indexing | Gemini Embedding 2 with source hashes/timestamps | Architecture documentation | Integration design only |
| Closed-set tagging | Gemini Decisions API or deterministic rules | Architecture documentation | Integration design only |
| Serverless API and static site | Cloud Run, Firebase Hosting | Target pattern only | Not verified here |
| Durable and edge media | GCS origin, optional Cloudflare R2 | Target pattern only | Not verified here |
| Batch video/build offload | Spot CPU shapes selected by zone capacity | Cost guardrail only | Not verified here |

## Evidence to add for each migrated workload

- deployment date and non-sensitive environment label;
- public health endpoint or reproducible command output;
- exact data boundary and retention policy, without sample personal/client data;
- cost alert and scale-to-zero/teardown behavior;
- rollback command and owner.
