#!/usr/bin/env python3
"""Airfoil-only entry point for the shared velocity PINN trainer."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generalized_PINN import train as shared_trainer


def main() -> None:
    user_args = sys.argv[1:]
    if user_args and user_args[0] in {"train", "verify"}:
        command = user_args.pop(0)
    else:
        command = "train"

    dataset_args = [arg for arg in user_args if arg == "--dataset" or arg.startswith("--dataset=")]
    for option in dataset_args:
        if option == "--dataset":
            index = user_args.index(option)
            if index + 1 < len(user_args) and user_args[index + 1] != "airfoil":
                raise SystemExit("airfoil_PINN only accepts --dataset airfoil")
        elif option != "--dataset=airfoil":
            raise SystemExit("airfoil_PINN only accepts --dataset airfoil")

    args = [command, *user_args]
    if not dataset_args:
        args.extend(("--dataset", "airfoil"))
    if "--run-dir" not in user_args and not any(arg.startswith("--run-dir=") for arg in user_args):
        args.extend(("--run-dir", str(Path(__file__).resolve().parent / "runs/airfoil")))
    if command == "train" and "--config" not in user_args and not any(arg.startswith("--config=") for arg in user_args):
        args.extend(("--config", str(Path(__file__).resolve().parent / "configs/default.json")))
    shared_trainer.main(args)


if __name__ == "__main__":
    main()
