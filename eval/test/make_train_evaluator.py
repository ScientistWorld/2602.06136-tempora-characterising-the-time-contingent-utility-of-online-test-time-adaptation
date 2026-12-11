"""Maintenance tool: derive eval/train/evaluate.py from eval/test/evaluate.py (same protocol,
visible slice). Run after editing the test evaluator:  python3 eval/test/make_train_evaluator.py
The train evaluator is a standalone copy; neither file imports the other."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

src = (REPO / "eval" / "test" / "evaluate.py").read_text()
reps = [
    ('"""Hidden test for the Tempora gym: runs every method on disk on held-out streams.\n\nUsage (no arguments):  python3 eval/test/evaluate.py\nWrites scoring/scores_test.json.\n',
     '"""Visible (train) evaluation for the Tempora gym: runs every method on disk.\n\nUsage:  python3 eval/train/evaluate.py [--output PATH] [--methods a,b] [--n-batches N]\n                                       [--corruptions c1,c2] [--smoke]\nWrites scoring/scores_train.json by default. The hidden test uses the same protocol,\ninterface and cost model on held-out corruption types and held-out images.\n'),
    ("  * Builds held-out, i.i.d. corrupted ImageNet-val streams in memory (canonical",
     "  * Builds i.i.d. corrupted ImageNet-val streams in memory (canonical"),
    ("    ImageNet-C release). The streams, their labels and their seeds exist only here.",
     "    ImageNet-C release) from the odd-numbered validation images."),
    ("This file intentionally imports nothing from ``method/`` or ``eval/train``.",
     "This file intentionally imports nothing from ``method/`` or ``eval/test``."),
    ('SLICE_NAME = "test"', 'SLICE_NAME = "train"'),
    ('OUTPUT = REPO / "scoring" / "scores_test.json"', 'OUTPUT = REPO / "scoring" / "scores_train.json"'),
    ('''    "shot_noise", "glass_blur", "motion_blur", "frost", "fog",
    "elastic_transform", "jpeg_compression",''',
     '''    "gaussian_noise", "impulse_noise", "defocus_blur", "zoom_blur", "snow",
    "brightness", "contrast", "pixelate",'''),
    ("IMAGE_PARITY = 0          # held-out pool: even-numbered ImageNet val images",
     "IMAGE_PARITY = 1          # visible pool: odd-numbered ImageNet val images"),
    ("STREAM_SEED = 914207      # image sample, per-corruption order and corruption noise",
     "STREAM_SEED = 260206      # image sample, per-corruption order and corruption noise"),
    ('''    if len(sys.argv) > 1:
        raise SystemExit("eval/test/evaluate.py takes no arguments")
    run(OUTPUT, CORRUPTIONS, N_BATCHES)''',
     '''    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", default=str(OUTPUT))
    ap.add_argument("--methods", default="", help="comma-separated subset of method/tta/ names")
    ap.add_argument("--n-batches", type=int, default=N_BATCHES)
    ap.add_argument("--corruptions", default=",".join(CORRUPTIONS))
    ap.add_argument("--smoke", action="store_true", help="2 corruptions x 3 batches, quick wiring check")
    args = ap.parse_args()
    corrs = [c for c in args.corruptions.split(",") if c]
    n_batches = args.n_batches
    if args.smoke:
        corrs, n_batches = corrs[:2], 3
    method_filter = set(m for m in args.methods.split(",") if m) or None
    run(Path(args.output), corrs, n_batches, method_filter)'''),
]
for a, b in reps:
    assert src.count(a) == 1, a[:60]
    src = src.replace(a, b)
(REPO / "eval" / "train" / "evaluate.py").write_text(src)
print("ok")
