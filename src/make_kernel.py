"""Build a self-contained Kaggle kernel folder: the code bundle is embedded in run.py.

Usage:
  python src/make_kernel.py --name pilot-backbone --account <kaggle-username> --jobs jobs/pilot_backbone.json \
      [--datasets owner/slug,owner/slug] [--competition nexar-collision-prediction] \
      [--kernel_sources owner/kernel-slug,...]
Writes kaggle/runs/<name>/{run.py, kernel-metadata.json}; kernel id is <account>/loomhaz-<name>.
Adapted from the previous project's make_kernel.py (which attached the code as a dataset).
"""

import argparse
import base64
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / "kaggle" / "bundle"


def bundle_files() -> dict:
    files = {}
    for p in sorted(BUNDLE_DIR.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".py", ".json", ".txt", ".yaml"}:
            files[str(p.relative_to(BUNDLE_DIR))] = p.read_text()
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--account", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--datasets", default="")
    ap.add_argument("--competition", default="")
    ap.add_argument("--kernel_sources", default="")
    ap.add_argument("--no_internet", action="store_true")
    a = ap.parse_args()

    jobs = json.loads(Path(a.jobs).read_text())
    files = bundle_files()
    blob = base64.b64encode(zlib.compress(json.dumps(files).encode(), 9)).decode()
    src = (ROOT / "kaggle" / "run_template.py").read_text()
    src = src.replace("__BUNDLE__", blob).replace("__JOBS__", json.dumps(jobs))
    d = ROOT / "kaggle" / "runs" / a.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.py").write_text(src)
    split = lambda s: [x for x in s.split(",") if x]
    slug = f"loomhaz-{a.name.lower()}"
    meta = {
        "id": f"{a.account}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": not a.no_internet, "dataset_sources": split(a.datasets),
        "competition_sources": split(a.competition), "kernel_sources": split(a.kernel_sources),
        "model_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"{d}  id={meta['id']}  bundle={len(files)} files, {len(blob) / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
