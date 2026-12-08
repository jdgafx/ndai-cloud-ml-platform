# Cloud ML Platform

Reference architecture and small, executable building blocks for burst ML, multimodal retrieval, and serverless media workloads. The public repository contains no account credentials, customer datasets, or personal configuration. Cloud integrations require credentials supplied at runtime through environment variables or the standard Google Cloud credential chain.

## Executive overview

This platform keeps the idle footprint near zero and moves interruptible batch work onto ephemeral accelerator or CPU capacity. It combines walk-forward quantitative experiments, arena-policy self-play, fine-tuning and vector clustering with one multimodal retrieval layer and serverless delivery services. Workloads are examples and integration patterns; this repository does not claim that a particular private deployment or account quota has been independently verified.

## Systems architecture

```mermaid
flowchart LR
  subgraph Batch[Google Cloud TPU v5e Spot burst]
    Quota[Quota and budget preflight]
    Guard[Time limit + local and remote cleanup]
    Quota --> Guard
    Guard --> WF[Walk-forward ML\nregime and signal sweeps]
    Guard --> RL[Vectorized RL self-play\n3D arena policies]
    Guard --> FT[Burst LoRA fine-tuning\nGemma / Qwen]
    Guard --> Cluster[Batch vector clustering]
  end
  subgraph Retrieval[Multimodal retrieval]
    Ingest[Video, audio, documents, text]
    Scene[Scene windows and timestamps]
    Embed[Gemini Embedding 2\nshared multimodal vectors]
    Decide[Gemini Decisions API\nclosed-set decisions]
    Store[(SQLite local index\nreplaceable by vector DB)]
    Ingest --> Scene --> Embed --> Store
    Store --> Search[Cross-corpus semantic retrieval]
    Search --> Clip[Timestamped clip selection]
    Decide --> Tag[Fail-closed tagging / dedup]
  end
  subgraph Serve[Serverless and edge delivery]
    Run[Cloud Run\nscale-to-zero or warm]
    Firebase[Firebase Hosting CDN]
    Firestore[Firestore transactions]
    GCS[GCS durable media]
    R2[Cloudflare R2 edge media]
  end
  WF --> Store
  RL --> Store
  Cluster --> Store
  Clip --> GCS
  Clip --> R2
  Search --> Run
  Run --> Firestore
  Run --> Firebase
```

### Compute and cost guardrails

| Workload | Default | Guardrail |
| --- | --- | --- |
| TPU v5e training | Spot TPU VM, short bounded run, artifacts copied to durable storage | Preemptible capacity can stop at any time; quota and availability vary by project and zone. Delete TPU and scratch resources on exit and use a remote deadline as a second safety layer. |
| CPU build/video batches | Spot `n2-highcpu-96` / `n2-standard-128` where available | Confirm zone capacity and current price; persist artifacts outside the VM before teardown. |
| Cloud Run APIs | Scale to zero by default | Min instances keep a service warm and incur ongoing charges. |
| Media | GCS for durable origin; R2 for edge delivery where appropriate | Check storage, request, and egress pricing for the account and traffic pattern. |
| Gemini embeddings | Batch and cache stable inputs | Model availability, supported modalities, dimensions and price can change; see current source docs. |

Public Google Cloud pricing currently lists TPU v5e Spot at **$0.342218 per chip-hour** (about **$0.0057 per chip-minute**); a 1-chip / 8-chip slice is therefore roughly $0.0057 / $0.0456 per minute at that published rate, before VM, disk, network, taxes, or regional/account differences. Spot prices can change daily. This does not verify any individual project's TPU quota. See [Spot TPU pricing](https://cloud.google.com/spot-vms/pricing) and [TPU pricing](https://cloud.google.com/tpu/pricing).

Google documents `gemini-embedding-2` as a multimodal embedding model with configurable output dimensions up to 3,072. The Decisions API documents `gemini-decision-1` for closed-set `noul`, `choice`, and `score` decisions. Treat GA status and price as live product facts and check the linked [model page](https://docs.cloud.google.com/gemini/platform/models/gemini/embedding-2), [Decisions API announcement](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/), and [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing/) before a production rollout.

## Quickstart

Requirements: Python 3.11+, NumPy; pytest for tests. The core examples run locally without cloud credentials.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
pytest -q tests/
```

Build a real-data walk-forward sweep from a CSV with numeric `close` values:

```bash
python -m cloud_ml_platform.walkforward --input ./candles.csv --output ./walkforward.json
```

Train a small policy from a CSV with numeric `reward`, `distance`, and `threat` columns:

```bash
python -m cloud_ml_platform.rl_policy --input ./arena_episodes.csv --output ./policy.json
```

Inspect the safe, non-billing TPU command plan for a local script archive:

```bash
python -m cloud_ml_platform.tpu_burst --script ./train.py --accel v5litepod-1 --zone us-central1-a --dry-run
```

These examples consume caller-provided data and never generate substitute training data. For Google API use, configure Application Default Credentials or the relevant API key in the environment; no secret belongs in source control.

## Verification status

`tests/` covers vector normalization/similarity, SQLite incremental indexing, TPU dry-run safety checks, and deterministic walk-forward and policy training on explicit input rows. No live cloud run or external benchmark is implied by local test results. Deployment and account quota must be verified in the target project.

## Repository map

- `src/cloud_ml_platform/`: local-first reusable components.
- `scripts/`: environment-driven command wrappers.
- `docs/TPU_V5E_RUNBOOK.md`: bounded Spot TPU workflow and deletion controls.
- `docs/GEMINI_EMBEDDING_2_ARCHITECTURE.md`: multimodal scene indexing and retrieval design.
- `docs/CLOUD_MIGRATION_CHECKLIST.md`: workload migration evidence ledger; unknowns are explicit.

## Security

Never commit credentials, personal data, customer media, raw datasets, or generated artifacts. Use `.env` only locally and keep it untracked. See [SECURITY.md](SECURITY.md).
