"""CYTOVISION command-line runner: analyse images without the dashboard.

Examples (from the project root):
    .venv\\Scripts\\python.exe cytovision.py dataset\\sample_images\\bbbc039_F14_s7.tif
    .venv\\Scripts\\python.exe cytovision.py my_folder\\*.png --out results --um-per-px 0.65
    .venv\\Scripts\\python.exe cytovision.py image.tif --reference mask.png --reference-format bbbc039

For every image it writes, into the output folder:
    <name>_annotated.png     outlines + cell IDs
    <name>_measurements.csv  one row per cell
    <name>_labels.png        16-bit label mask (pixel value = cell ID)
    <name>_report.txt        summary report
and prints one summary line per image.
"""

import argparse
import glob
import sys
from pathlib import Path

from src.evaluation import REFERENCE_FORMATS, evaluate_segmentation, reference_labels_from_bytes
from src.image_io import ImageLoadError, load_image, to_display_rgb
from src.pipeline import AnalysisConfig, analyze
from src.reporting import label_image_png_bytes, measurements_csv_bytes, png_bytes, safe_stem, text_report
from src.visualization import annotate_cells


def expand_inputs(patterns):
    """Accept file names and wildcards (Windows shells do not expand * themselves)."""
    paths = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        paths.extend(matches if matches else [pattern])
    return [Path(p) for p in paths]


def main(argv=None):
    parser = argparse.ArgumentParser(description="CYTOVISION — estimate cell counts and morphology.")
    parser.add_argument("images", nargs="+", help="image files or wildcard patterns")
    parser.add_argument("--out", default="outputs", help="output folder (default: outputs)")
    parser.add_argument("--um-per-px", type=float, default=None, help="spatial calibration (micrometres per pixel)")
    parser.add_argument("--reference", default=None, help="reference mask for ONE image (enables validation)")
    parser.add_argument("--reference-format", choices=list(REFERENCE_FORMATS), default="instance")
    parser.add_argument("--min-area", type=int, default=None, help="minimum cell area in px (default 20)")
    parser.add_argument("--no-watershed", action="store_true", help="do not split touching cells")
    args = parser.parse_args(argv)

    images = expand_inputs(args.images)
    if args.reference and len(images) != 1:
        parser.error("--reference can only be used with exactly one image.")

    config = AnalysisConfig(um_per_px=args.um_per_px)
    if args.min_area is not None:
        config.detection.min_cell_area = args.min_area
    if args.no_watershed:
        config.segmentation.split_touching = False

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    failures = 0

    for path in images:
        try:
            loaded = load_image(path)
            result = analyze(loaded.pixels, config)
        except (ImageLoadError, ValueError) as error:
            print(f"[skipped] {path}: {error}", file=sys.stderr)
            failures += 1
            continue

        evaluation = None
        if args.reference:
            reference = reference_labels_from_bytes(Path(args.reference).read_bytes(), args.reference_format)
            if reference.shape != result.detection.labels.shape:
                print(f"[warning] reference mask size {reference.shape} does not match image; validation skipped",
                      file=sys.stderr)
            else:
                evaluation = evaluate_segmentation(result.detection.labels, reference)

        stem = out_dir / safe_stem(loaded.filename)
        annotated = annotate_cells(to_display_rgb(loaded.pixels), result.detection.labels, result.detection.cells)
        Path(f"{stem}_annotated.png").write_bytes(png_bytes(annotated))
        Path(f"{stem}_measurements.csv").write_bytes(measurements_csv_bytes(result.measurements))
        Path(f"{stem}_labels.png").write_bytes(label_image_png_bytes(result.detection.labels))
        Path(f"{stem}_report.txt").write_text(text_report(loaded.filename, result, evaluation), encoding="utf-8")

        line = f"{loaded.filename}: {result.cell_count} cells (estimated) in {result.seconds:.2f} s"
        if evaluation is not None:
            line += f" | reference {evaluation.reference_count}, F1 {evaluation.f1:.3f}"
        for warning in result.warnings:
            line += f"\n    warning: {warning}"
        print(line)

    print(f"Results written to {out_dir.resolve()}")
    return 1 if failures and failures == len(images) else 0


if __name__ == "__main__":
    sys.exit(main())
