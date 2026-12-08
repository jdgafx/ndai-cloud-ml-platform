"""Safe TPU burst plan builder. Dry-run does not invoke cloud APIs or bill."""
import argparse
import shlex
from pathlib import Path

ACCELERATORS = {"v5litepod-1": (1, 0.342218), "v5litepod-8": (8, 0.342218)}


def build_plan(script: Path, accel: str, zone: str, max_minutes: int) -> list[str]:
    if accel not in ACCELERATORS:
        raise ValueError("unsupported accelerator")
    if not script.is_file():
        raise ValueError("script does not exist")
    if not zone or "/" in zone or max_minutes < 1 or max_minutes > 60:
        raise ValueError("invalid zone or runtime; max is 60 minutes")
    name = "ndai-tpu-job"
    return ["gcloud", "compute", "tpus", "tpu-vm", "create", name,
            "--zone", zone, "--accelerator-type", accel, "--version", "tpu-ubuntu2204-base",
            "--spot", "--max-run-duration", f"{max_minutes}m"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--script", type=Path, required=True)
    p.add_argument("--accel", choices=ACCELERATORS, default="v5litepod-1")
    p.add_argument("--zone", default="us-central1-a")
    p.add_argument("--max-minutes", type=int, default=30)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if not args.dry_run:
        p.error("live provisioning is not implemented in this reference CLI; use a reviewed launcher")
    command = build_plan(args.script, args.accel, args.zone, args.max_minutes)
    chips, hourly = ACCELERATORS[args.accel]
    print("DRY RUN — no cloud API calls made")
    print("command:", shlex.join(command))
    print(f"published TPU Spot estimate: ${hourly * chips / 60:.6f}/minute (TPU chips only; prices vary)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
