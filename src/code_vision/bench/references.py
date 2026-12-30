"""Fetch and verify exact public evaluator sources, outside the Agent runtime."""
from __future__ import annotations

import ast
import __future__
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys
import types
import urllib.request

import numpy as np

from .common import Invalid, atomic_write, digest, file_hash, inside, write_json
from .reference_lock import REFERENCES, TASK_REFERENCE


def required_sources(tasks):
    tasks = list(tasks)
    if not tasks or len(set(tasks)) != len(tasks) or any(t not in TASK_REFERENCE for t in tasks):
        raise Invalid("Unique supported protocol identifiers required")
    return sorted({TASK_REFERENCE[t] for t in tasks} | ({"dancetrack"} if "V03" in tasks else set()))


def reference_identity(tasks):
    return {key: REFERENCES[key] for key in required_sources(tasks)}


def verify_references(root, tasks):
    root = Path(root).resolve()
    identities = reference_identity(tasks)
    for key, record in identities.items():
        for name, expected in record["files"].items():
            if file_hash(inside(root, key + "/" + name)) != expected:
                raise Invalid("Pinned evaluator source changed: " + key + "/" + name)
    return {"schema": "avb.reference-pack.v1", "sources": identities,
            "identity": digest(identities), "files": sum(len(r["files"]) for r in identities.values())}


def fetch_references(root, tasks, *, cache=None):
    """Explicit, bounded public-code download. No datasets, weights or model API."""
    root = Path(root).resolve()
    identities = reference_identity(tasks)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    recovered = fetched = 0
    for key, record in identities.items():
        for name, expected in record["files"].items():
            destination = inside(root, key + "/" + name, must_exist=False)
            if destination.exists():
                if file_hash(destination) != expected:
                    raise Invalid("Existing reference differs; no silent replacement")
                recovered += 1
                continue
            if cache is not None:
                data = inside(cache, key + "/files/" + name).read_bytes()
            else:
                url = "https://raw.githubusercontent.com/{}/{}/{}".format(record["repository"], record["commit"], name)
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Code-Vision-reference-pack"}), timeout=30) as response:
                    if response.geturl() != url:
                        raise Invalid("Unexpected reference redirect")
                    data = response.read(2_000_001)
            if len(data) > 2_000_000 or hashlib.sha256(data).hexdigest() != expected:
                raise Invalid("Downloaded evaluator source failed its pinned hash")
            atomic_write(destination, data, immutable=True)
            fetched += 1
    result = verify_references(root, tasks)
    write_json(root / ("pack-" + result["identity"] + ".json"), result, immutable=True)
    return {**result, "copied_or_downloaded": fetched, "reused": recovered,
            "model_requests": 0, "gpu_operations": 0}


def extracted_functions(root, source, path, names, variables=None):
    """Compile unmodified, hash-checked FunctionDefs without unrelated ML imports.

    This is used for TAP-Vid's NumPy metrics/readout and evo geometry. Their
    source modules otherwise import training/data-loader dependencies. Function
    bodies and defaults are unchanged; annotations are deferred.
    """
    reference = REFERENCES[source]
    p = inside(root, source + "/" + path)
    if path not in reference["files"] or file_hash(p) != reference["files"][path]:
        raise Invalid("Unpinned function source")
    parsed = ast.parse(p.read_text(), filename=str(p))
    selected = [n for n in parsed.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise Invalid("Upstream function inventory changed")
    namespace = {"np": np, "__name__": "avb_pinned_" + source, **(variables or {})}
    tree = ast.Module(body=selected, type_ignores=[])
    exec(compile(tree, str(p), "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace


class _NumpyAliases:
    """Local compatibility for unchanged TrackEval np.float/int/bool aliases."""
    def __getattr__(self, name):
        if name in {"float", "int", "bool"}:
            return {"float": float, "int": int, "bool": bool}[name]
        return getattr(np, name)


def load_module(root, source, path):
    p = inside(root, source + "/" + path)
    if file_hash(p) != REFERENCES[source]["files"].get(path):
        raise Invalid("Unpinned module source")
    name = "_avb_upstream_" + source + "_" + digest(str(p))[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, p)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def trackeval_modules(root):
    """Load only the official MOT dataset and metrics, not unrelated backends."""
    verify_references(root, ["V03"])
    base = Path(root).resolve() / "trackeval" / "trackeval"
    prefix = "_avb_trackeval_" + digest(str(base))[:16]
    for suffix, directory in (("", base), (".metrics", base / "metrics"), (".datasets", base / "datasets")):
        name = prefix + suffix
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(directory)]
            module.__package__ = name
            sys.modules[name] = module
    hota = importlib.import_module(prefix + ".metrics.hota")
    identity = importlib.import_module(prefix + ".metrics.identity")
    dataset = importlib.import_module(prefix + ".datasets.mot_challenge_2d_box")
    for name, module in list(sys.modules.items()):
        if name.startswith(prefix + ".") and getattr(module, "np", None) is np:
            module.np = _NumpyAliases()
    return hota.HOTA, identity.Identity, dataset.MotChallenge2DBox


def qv_functions(root):
    # The official top-level compute_mr_ap silently excludes empty prediction
    # queries. Call its exact per-query AP kernel over *every* planned query.
    names = ["compute_average_precision_detection", "interpolated_precision_recall", "compute_temporal_iou_batch_cross"]
    return extracted_functions(root, "qvhighlights", "standalone_eval/utils.py", names)
