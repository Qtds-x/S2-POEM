import argparse
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "s2poem_a_evuav.yaml"


def _resolve_path(value):
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (PROJECT_ROOT / path).resolve())


def get_parser():
    parser = argparse.ArgumentParser(
        description="Train or test S2POEMA/S2POEMF on EV-UAV"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--model", choices=("s2poem_a", "s2poem_f"))
    parser.add_argument("--data-root")
    parser.add_argument("--model-path")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    overrides = {
        "model": args.model,
        "root": args.data_root,
        "model_path": args.model_path,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
    }
    for section in config.values():
        for key, value in section.items():
            setattr(args, key, value)
    for key, value in overrides.items():
        if value is not None:
            setattr(args, key, value)

    for key in ("root", "model_save_root", "model_path"):
        value = getattr(args, key, None)
        if value is not None:
            setattr(args, key, _resolve_path(value))
    return args


cfg = get_parser()
