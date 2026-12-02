"""Command-line entry point: repair a generated HTML page with RSU.

Example:
    python run_rsu.py --target target.png --html generated.html --output repaired.html
"""
import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser of the command-line interface."""
    parser = argparse.ArgumentParser(
        description="Repair a generated HTML page against its target screenshot with RSU.",
    )
    parser.add_argument("--target", required=True, help="path to the target screenshot")
    parser.add_argument("--html", required=True,
                        help="path to the HTML page produced by the base generator")
    parser.add_argument("--output", default="repaired.html",
                        help="where to write the repaired HTML (default: %(default)s)")
    parser.add_argument("--screenshot",
                        help="optional path for a PNG render of the repaired page")
    parser.add_argument("--holes", type=int, default=3, metavar="B",
                        help="maximum number of DOM holes per page (default: %(default)s)")
    parser.add_argument("--candidates", type=int, default=8, metavar="K",
                        help="local candidates per hole, including the no-op "
                             "(default: %(default)s)")
    parser.add_argument("--representatives", type=int, default=3, metavar="L_C",
                        help="candidates retained per hole after clustering "
                             "(default: %(default)s)")
    parser.add_argument("--quiet", action="store_true", help="suppress progress messages")
    return parser


def main(argv=None) -> int:
    """Run the pipeline for one page and return the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    for label, value in (("target screenshot", args.target), ("generated HTML", args.html)):
        if not Path(value).is_file():
            parser.error(f"{label} not found: {value}")

    # Imported here so that --help works without the rendering dependencies.
    import rsu_pipeline

    result = rsu_pipeline.run_rsu(
        target_screenshot_path=args.target,
        generated_html=Path(args.html).read_text(encoding="utf-8"),
        B=args.holes,
        K=args.candidates,
        L_c=args.representatives,
        verbose=not args.quiet,
    )
    if not result["success"]:
        print(f"RSU failed: {result['error']}", file=sys.stderr)
        return 1

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result["repaired_html"], encoding="utf-8")
    if args.screenshot:
        screenshot = Path(args.screenshot)
        screenshot.parent.mkdir(parents=True, exist_ok=True)
        screenshot.write_bytes(result["repaired_screenshot_bytes"])
    print(f"Repaired HTML written to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
