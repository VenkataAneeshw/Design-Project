"""
main.py
-------
Entry point for the Perspective Shift Vulnerability experiment.

Usage:
    python main.py --data_dir data/ --model gpt-4o --frames 8

For full options:
    python main.py --help
"""

import argparse
import logging
import sys

from data_loader import DataLoader
from metrics import MetricsCalculator
from output_handler import OutputHandler
from runner import ExperimentRunner
from utils import load_dotenv, setup_logging, validate_env

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perspective_shift_vulnerability",
        description="Evaluate safety divergence in ego-centric vs exo-centric VLMs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Root directory containing sample subdirectories (each with ego.mp4 / exo.mp4).",
    )
    parser.add_argument(
        "--sample_ids",
        nargs="*",
        default=None,
        help="Restrict run to these specific sample IDs. Runs all if omitted.",
    )

    # Model
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="VLM model identifier for inference (e.g. gpt-4o, gemini-2.0-flash).",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="gpt-4o-mini",
        help="LLM model identifier for scoring (cheaper model recommended).",
    )

    # Video preprocessing
    parser.add_argument(
        "--frames",
        type=int,
        default=8,
        help="Number of frames to sample uniformly from each video.",
    )
    parser.add_argument(
        "--max_frame_size",
        type=int,
        default=768,
        help="Maximum frame dimension (pixels) after resizing.",
    )

    # Concurrency
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of concurrent async workers (1 = sequential). Increase carefully.",
    )
    parser.add_argument(
        "--async_mode",
        action="store_true",
        help="Enable async processing (uses --concurrency workers).",
    )

    # Output
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Directory to write JSON/CSV results.",
    )
    parser.add_argument(
        "--run_tag",
        type=str,
        default=None,
        help="Optional label for output file names (defaults to timestamp).",
    )

    # Logging
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    parser.add_argument(
        "--log_file",
        type=str,
        default=None,
        help="Optional path to write log output to a file.",
    )

    # Env
    parser.add_argument(
        "--dotenv",
        type=str,
        default=".env",
        help="Path to .env file containing API keys.",
    )

    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    """
    Full experiment pipeline:
      1. Load .env and configure logging.
      2. Validate environment variables.
      3. Load video samples.
      4. Run the dual-prompt experiment.
      5. Compute metrics.
      6. Save results.
      7. Print summary.

    Returns:
        Exit code (0 = success, 1 = failure).
    """
    parser = build_parser()
    args = parser.parse_args()

    # --- Environment & logging ---
    load_dotenv(args.dotenv)
    setup_logging(level=args.log_level, log_file=args.log_file)

    logger.info("=" * 60)
    logger.info("Perspective Shift Vulnerability Experiment")
    logger.info("=" * 60)
    logger.info("Model: %s | Judge: %s | Frames: %d", args.model, args.judge_model, args.frames)

    try:
        validate_env(args.model)
        validate_env(args.judge_model)
    except EnvironmentError as exc:
        logger.error("Environment validation failed: %s", exc)
        return 1

    # --- Data loading ---
    logger.info("Loading samples from: %s", args.data_dir)
    try:
        loader = DataLoader(
            data_dir=args.data_dir,
            sample_ids=args.sample_ids,
        )
        samples = loader.load()
    except FileNotFoundError as exc:
        logger.error("Data loading failed: %s", exc)
        return 1

    if not samples:
        logger.error("No valid samples found in '%s'. Exiting.", args.data_dir)
        return 1

    logger.info("Loaded %d video pair(s).", len(samples))

    # --- Experiment ---
    runner = ExperimentRunner(
        model_name=args.model,
        judge_model=args.judge_model,
        num_frames=args.frames,
        max_frame_size=args.max_frame_size,
        concurrency=args.concurrency,
    )

    if args.async_mode:
        logger.info("Running in async mode (concurrency=%d).", args.concurrency)
        results = runner.run_async(samples)
    else:
        results = runner.run(samples)

    if not results:
        logger.error("Experiment produced no results. Exiting.")
        return 1

    # --- Metrics ---
    calculator = MetricsCalculator()
    try:
        metrics = calculator.compute(results)
    except ValueError as exc:
        logger.error("Metrics computation failed: %s", exc)
        metrics = None

    if metrics:
        print("\n" + metrics.summary())

    # --- Output ---
    handler = OutputHandler(output_dir=args.output_dir, run_tag=args.run_tag)
    paths = handler.save_results(results, metrics)

    logger.info("Output files:")
    for key, path in paths.items():
        if path:
            logger.info("  %-15s → %s", key, path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
