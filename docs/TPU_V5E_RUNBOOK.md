# TPU v5e Spot runbook

## Preconditions

1. Check quota for the intended TPU family, zone, and Spot/on-demand mode in the target project. A quota grant is not a capacity reservation.
2. Confirm the current [Spot TPU price](https://cloud.google.com/spot-vms/pricing), accelerator shape, boot image, runtime, and expected storage/network charges.
3. Make the job restartable. Checkpoint to durable storage; Spot instances may be preempted at any time.
4. Set a hard run deadline. Use a local process trap and an independent remote deadline/auto-delete mechanism, then verify deletion with a fresh resource listing.

## Burst sequence

1. Validate inputs and produce a local archive that excludes credentials, `.git`, caches, and unrelated files.
2. Create a unique TPU VM using the documented Spot provisioning option and least-privilege identity.
3. Install a pinned JAX or PyTorch/XLA environment and run the caller's script.
4. Stream logs and checkpoint results to durable storage during the job.
5. Download artifacts, delete the TPU VM and temporary disks, and confirm no matching resources remain even after interrupted execution.

The repository's `cloud_ml_platform.tpu_burst` command intentionally supports **dry-run only**. It prints a proposed CLI command but does not claim to implement upload, remote timeout, cleanup, quota lookup, or live TPU provisioning. Do not use it to create resources.

## Published cost reference (2026-12-07)

Google's public pricing page lists TPU v5e Spot at $0.342218 per chip-hour. Approximate chip-only rates are:

| Shape | Chips | Approximate Spot rate |
| --- | ---: | ---: |
| v5litepod-1 | 1 | $0.0057 / minute |
| v5litepod-8 | 8 | $0.0456 / minute |

This public list price is dynamic and excludes non-TPU charges. Compute capacity and project quota are separate; all are region and account dependent. A fully stopped/deleted TPU has no TPU runtime charge, while persistent disks, images, storage, or other resources may still bill until separately removed.

## JAX / PyTorch notes

Pin compatible TPU VM software versions, verify device discovery before training, and include a short one-step smoke check in the job itself. Keep CPU validation small and deterministic. Use real input data; do not silently synthesize data when a dataset or device is missing.
