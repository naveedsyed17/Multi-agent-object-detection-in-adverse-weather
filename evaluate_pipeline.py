"""
Legacy evaluation entry point.

The previous script only counted detections (no ground-truth matching) and used an
incorrect class-id map, which inflated false "truck" labels.

For quantitative metrics (precision, recall, mAP, TP/FP/FN, dashboard), run:

  py run_evaluation.py

This wrapper forwards to run_evaluation.py so existing docs/commands keep working.
"""

import run_evaluation

if __name__ == "__main__":
    raise SystemExit(run_evaluation.main())
