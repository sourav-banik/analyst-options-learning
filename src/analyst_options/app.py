"""Run the project's numbered application modules from the command line."""

from argparse import ArgumentParser
import json
import logging
from pathlib import Path
from runpy import run_path


MODULES = {
    "data": ("01_data.py", "acquire_data", ("data",)),
    "eda": ("02_eda.py", "run_eda", ("data",)),
    "normalize": ("03_normalize.py", "normalize_data", ("data", "normalization")),
    "candidates": ("04_candidates.py", "build_candidates", ("data", "normalization", "candidates")),
    "outcomes": ("05_execution.py", "build_outcomes", ("data", "normalization", "candidates", "execution")),
    "benchmarks": (
        "06_benchmarks.py", "run_benchmarks", ("data", "normalization", "candidates", "execution", "benchmark"),
    ),
    "sequence": (
        "07_sequence_models.py", "run_sequence_models",
        ("data", "normalization", "candidates", "execution", "benchmark", "sequence"),
    ),
}


def main():
    """Load project settings and run the selected module."""
    parser = ArgumentParser(description="Run an analyst options project module.")
    parser.add_argument("module", nargs="?", choices=MODULES, default="sequence",
                        help="module to run (defaults to sequence)")
    parser.add_argument("--verbose", action="store_true", help="show file, month, and model diagnostics")
    args = parser.parse_args()
    logging.basicConfig(format="%(levelname)s %(message)s", level=logging.WARNING)
    logging.getLogger("analyst_options").setLevel(logging.DEBUG if args.verbose else logging.INFO)

    module_directory = Path(__file__).resolve().parent
    project_root = module_directory.parents[1]
    config = json.loads((project_root / "config.project.json").read_text(encoding="utf-8"))

    # Load numbered modules directly. Keep the final artifact path on stdout so callers can capture it.
    filename, entry_point, sections = MODULES[args.module]
    module = run_path(str(module_directory / filename))
    extra = {}
    if args.module == "sequence":
        # Model replay uses the same pricing, collateral, and exit rules as the outcome archive.
        extra["execution_tools"] = run_path(str(module_directory / "05_execution.py"))
    artifact = module[entry_point](project_root, *(config[section] for section in sections), **extra)
    print(f"Saved to {artifact.relative_to(project_root)}")


if __name__ == "__main__":
    main()
