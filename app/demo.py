"""Train all three approaches on deterministic synthetic network flows."""

import argparse

from app.data import synthetic
from app.train import Settings, arguments, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    settings = Settings(**vars(parser.parse_args()))
    try:
        settings.validate()
        run_id = run(synthetic(settings.seed), settings, "demo")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Synthetic demo error: {exc}\n")
    print(f"Completed synthetic demo: runs/{run_id}")


if __name__ == "__main__":
    main()
