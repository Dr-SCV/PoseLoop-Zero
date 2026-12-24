"""Locations, set by environment variables. The defaults lie inside the repository."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOP_DIR = os.environ.get("BOP_PATH", ROOT + "/bop_data")  # BOP datasets: <BOP_PATH>/<dataset>/{models,models_eval,test...}
WORK_DIR = os.environ.get("POSELOOP_WORK", ROOT + "/outputs")  # caches, hypothesis files, submissions
WAPR_DIR = os.environ.get("WAPR_DIR", ROOT + "/third_party/WAPR")
METRIC6D_DIR = os.environ.get("METRIC6D_DIR", ROOT + "/third_party/Metric6D")
GRAY_SETS = ("itodd",)  # datasets with gray images: templates and crops are gray as well
