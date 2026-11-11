"""Reversible, observed repairs of the pinned 0.480 generation path.

No model/feature implementation is copied. baseline_observer calls the original
generator and original derive_rec. Other modes use their identical code objects,
with a private matching_transforms namespace. No rule table is mutated.
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import sys
import textwrap
import threading
import time
from types import FunctionType

MODES = ("baseline_observer", "mass_delta_only", "reverse_order_only")
HOOKS_SHA256 = "d0cb1e37566a54bbb3082ccd29579ac47fc2526c5d64ef073dc0e628ee5657e8"
DERIVE_SHA256 = "7c1e8c3afb4c17a3ae58fbc6c36fd4cfc552da97b9129c9b46cca3cdc6ee4892"
_LOCK = threading.RLock()


def _clone(fn, overrides):
    namespace = dict(fn.__globals__)
    namespace.update(overrides)
    result = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
    result.__kwdefaults__ = fn.__kwdefaults__
    return result


class _DeriveView:
    """Private mass/order list; reaction application still uses original SMARTS."""

    def __init__(self, original, mode):
        self.original = original
        pairs = [(tuple(c), float(m)) for c, m in original._combos(2)]
        self.original_combos = frozenset(c for c, _ in pairs)
        if mode == "mass_delta_only":
            hydrogen = float(original.chem.MASS["H"])
            pairs = [(c, m - c.count("carboxyl_CH3") * 2 * hydrogen) for c, m in pairs]
        elif mode == "reverse_order_only":
            # All original paths first. No new product/reaction budget and no mass repair.
            added = [(c[::-1], m) for c, m in pairs
                     if len(c) == 2 and c[0] != c[1] and c[::-1] not in self.original_combos]
            pairs = pairs + added
        self.pairs = tuple(pairs)

    def matching_transforms(self, delta, tol=0.003, max_steps=2):
        return [c for c, mass in self.pairs if abs(mass - delta) <= tol and len(c) <= max_steps]

    def __getattr__(self, name):
        return getattr(self.original, name)


def _source(fn, expected):
    path = Path(inspect.getsourcefile(fn))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"Unpinned source: {path}; sha256={digest}")
    return {"path": str(path), "sha256": digest}


def _anchors(fn):
    """Line numbers from the original AST; instrumentation never edits its bytecode."""
    source, start = inspect.getsourcelines(fn)
    tree = ast.parse(textwrap.dedent("".join(source)))
    anchors = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    anchors.setdefault("assign:" + target.id, []).append(start + node.lineno - 1)
        if isinstance(node, ast.If):
            label = ast.unparse(node.test)
            for child in node.body:
                if isinstance(child, ast.Continue):
                    anchors["continue:" + label] = start + child.lineno - 1
        if isinstance(node, ast.ExceptHandler):
            for child in node.body:
                if isinstance(child, ast.Continue):
                    anchors["continue:exception"] = start + child.lineno - 1
                if isinstance(child, ast.Assign):
                    anchors["except:assign"] = start + child.lineno - 1
        if isinstance(node, ast.If) and ast.unparse(node.test) == "len(out) >= cfg.gen_max_total":
            anchors["accepted"] = start + node.lineno - 1
    return anchors


class _Observer:
    def __init__(self, patch, query_id, target, exclude_keys):
        self.patch = patch
        self.gen_code = patch.original_generate.__code__
        self.derive_code = patch.original_derive_rec.__code__
        self.apply_code = patch.derive.apply_transform.__code__
        self.parent = None
        self.product = None
        self.parents = []
        self.products = []
        self.counts = Counter()
        self.errors = []
        self.query_id = query_id
        self.target = float(target)
        self.excluded_count = len(exclude_keys)
        self.started = time.perf_counter()
        self.gen_anchor = patch.gen_anchor
        self.derive_anchor = patch.derive_anchor
        self.apply_anchor = patch.apply_anchor

    def _reject(self, kind, local):
        self.counts["rejected_" + kind] += 1
        if self.product is not None:
            self.product["status"] = "rejected_" + kind
            if local.get("std") is not None:
                self.product["standardized"] = local["std"]
            if kind not in ("standardization", "key") and local.get("k") is not None:
                self.product["score_key"] = local["k"]
            if local.get("p") is not None and kind == "mass":
                self.product["mass_error_da"] = float(local["p"][1] - self.target)

    def _generate_line(self, frame):
        line, local = frame.f_lineno, frame.f_locals
        if line in self.gen_anchor.get("assign:psmi", []):
            self.parent = {"sid": int(local["sid"]), "parent_rank": int(local["rank"]) + 1,
                           "similarity": float(local["sim"]), "query_id": self.query_id,
                           "raw_returned": 0, "reaction_applications": 0,
                           "combo_paths_started": [], "counts": Counter()}
            self.parents.append(self.parent)
        elif line in self.gen_anchor.get("assign:std", []):
            raw, psmi = local["s"], local["psmi"]
            combo = self.patch.combo_store.get((psmi, raw))
            self.product = {"query_id": self.query_id, "parent_sid": int(local["sid"]),
                            "parent_smiles": psmi, "raw": raw,
                            "combo": list(combo) if combo is not None else None,
                            "origin": self.patch.origin(combo), "status": "processing"}
            self.products.append(self.product)
            self.counts["products_filter_entered"] += 1
        elif line == self.gen_anchor.get("continue:std is None"):
            self._reject("standardization", local)
        elif line == self.gen_anchor.get("continue:k is None"):
            self._reject("key", local)
        elif line == self.gen_anchor.get("continue:k in seen"):
            self._reject("duplicate_pool" if local["k"] in local["win_keys"] else "duplicate_generated", local)
        elif line == self.gen_anchor.get("continue:p is None or abs(p[1] - target) > tol"):
            self._reject("properties" if local["p"] is None else "mass", local)
        elif line == self.gen_anchor.get("continue:fp is None"):
            self._reject("fingerprint", local)
        elif line == self.gen_anchor.get("except:assign"):
            self.counts["derive_exceptions_swallowed"] += 1
            if self.parent is not None:
                self.parent["derive_exception_swallowed"] = True
        elif line == self.gen_anchor.get("accepted"):
            result = local["out"][-1]
            self.counts["accepted"] += 1
            if self.product is not None:
                self.product.update(status="accepted", score_key=result["key"],
                                    standardized=result["smiles"], mass=float(result["mass"]),
                                    accepted_rank=len(local["out"]), gen_steps=result["steps"])

    def _derive_event(self, frame, event, arg):
        local = frame.f_locals
        if self.parent is None:
            return
        if event == "call":
            self.parent.update(parent_smiles=local["smiles"], delta_da=float(local["delta"]),
                               tol_da=float(local["tol"]), max_per_parent=int(local["max_per_analog"]),
                               max_steps=int(local["max_steps"]))
        elif event == "line" and frame.f_lineno in self.derive_anchor.get("assign:out", []):
            self.parent["matching_combos"] = len(local["combos"])
        elif event == "line" and frame.f_lineno in self.derive_anchor.get("assign:mols", []) and "combo" in local:
            # Only mols=[mol], not the subsequent mols=nxt assignment.
            if frame.f_lineno == min(self.derive_anchor["assign:mols"]):
                combo = tuple(local["combo"])
                self.parent["combo_paths_started"].append({"combo": list(combo), "origin": self.patch.origin(combo)})
        elif event == "return":
            self.parent["budget_remaining"] = int(local.get("budget", 800))
            self.parent["raw_unique_before_truncation"] = len(local.get("out", {}))
            self.parent["raw_returned"] = len(arg) if isinstance(arg, list) else 0
            self.parent["parent_output_cap_reached"] = len(arg or []) >= int(local["max_per_analog"])
            self.parent["reaction_budget_exhausted"] = local.get("budget", 800) <= 0
            self.counts["raw_returned"] += self.parent["raw_returned"]

    def trace(self, frame, event, arg):
        code = frame.f_code
        if code not in (self.gen_code, self.derive_code, self.apply_code):
            return None
        try:
            if code is self.gen_code and event == "line":
                self._generate_line(frame)
            elif code is self.derive_code:
                self._derive_event(frame, event, arg)
            elif code is self.apply_code and self.parent is not None:
                if event == "call":
                    self.parent["reaction_applications"] += 1
                    self.counts["reaction_applications"] += 1
                elif event == "return":
                    self.parent["counts"]["reaction_products_returned"] += len(arg) if isinstance(arg, list) else 0
                    if isinstance(arg, list) and len(arg) >= frame.f_locals["max_products"]:
                        self.parent["counts"]["reaction_product_cap_reached"] += 1
                elif event == "line":
                    if frame.f_lineno == self.apply_anchor.get("continue:exception"):
                        self.parent["counts"]["reaction_products_invalid"] += 1
                    elif frame.f_lineno == self.apply_anchor.get("continue:s in seen"):
                        self.parent["counts"]["reaction_products_duplicate"] += 1
        except Exception as exc:
            # Observation never changes the result; caller receives an incomplete-audit flag.
            if len(self.errors) < 10:
                self.errors.append(f"{type(exc).__name__}: {exc}")
        return self.trace

    def finish(self, result, exception=None):
        cfg = self.patch.engine.cfg
        return {"schema": 1, "mode": self.patch.mode, "query_id": self.query_id,
                "target_mass": self.target, "excluded_key_count": self.excluded_count,
                "seconds_including_observation": time.perf_counter() - self.started,
                "counts": dict(self.counts), "parents": self.parents, "products": self.products,
                "audit_complete": not self.errors and exception is None,
                "observer_errors": self.errors, "generation_exception": exception,
                "limits": {"parents": cfg.gen_n_analog, "parent_raw_products": cfg.gen_max_per_parent,
                           "accepted_total": cfg.gen_max_total, "reaction_applications_per_parent": 800},
                "accepted_total_cap_reached": result is not None and len(result) >= cfg.gen_max_total,
                "source_pins": self.patch.source_pins, "gen_steps_semantics_unchanged": True}


class GenerationPatch:
    """Use AFTER V1FE installs hooks, for one engine in a single-threaded process.

    with GenerationPatch(E, hooks_v1, "mass_delta_only") as patch:
        patch.query_id = "opaque-query-id"
        C, X, F, names, info = V.run(spectra, target)
        patch.write_last_audit(path)

    Engine.generate is restored on exit, including exceptions. Scientific query
    labels are neither needed nor accepted. Do not run two engines concurrently.
    """

    def __init__(self, engine, hooks, mode="baseline_observer"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.engine, self.hooks, self.mode = engine, hooks, mode
        self.original_generate = engine.generate
        self.original_derive_rec = hooks.derive_rec
        self.derive = hooks.derive
        if self.original_generate.__name__ != "generate_rec":
            raise ValueError("Install V1FE/hooks_v1 before GenerationPatch")
        if self.original_generate.__globals__.get("derive_rec") is not self.original_derive_rec:
            raise ValueError("Generator does not reference this original hooks.derive_rec")
        if engine.cfg.gen_max_per_parent != 60 or engine.cfg.gen_max_total != 150:
            raise ValueError("Pinned experiment requires unchanged budgets60/150")
        self.source_pins = {"hooks": _source(self.original_derive_rec, HOOKS_SHA256),
                            "derive": _source(self.derive.apply_transform, DERIVE_SHA256)}
        self.combo_store = self.original_derive_rec.__globals__["_COMBO"]
        self.view = _DeriveView(self.derive, mode)
        self.gen_anchor = _anchors(self.original_generate)
        self.derive_anchor = _anchors(self.original_derive_rec)
        self.apply_anchor = _anchors(self.derive.apply_transform)
        if mode == "baseline_observer":
            self.call_generate = self.original_generate
        else:
            patched_derive = _clone(self.original_derive_rec, {"derive": self.view})
            self.call_generate = _clone(self.original_generate, {"derive_rec": patched_derive})
        self._query_id = None
        self.last_audit = None
        self._installed = False
        self._wrapper = self.generate

    def origin(self, combo):
        if combo is None:
            return "unknown"
        if self.mode == "reverse_order_only" and tuple(combo) not in self.view.original_combos:
            return "added_reverse_order"
        if self.mode == "mass_delta_only" and "carboxyl_CH3" in combo:
            return "corrected_carboxyl_CH3_mass"
        return "original_path"

    @property
    def query_id(self):
        return self._query_id

    @query_id.setter
    def query_id(self, value):
        # E.run may skip generation entirely when no analogs exist. Never reuse the
        # preceding query's audit in that case, even if the caller reuses an ID.
        self._query_id = value
        self.last_audit = None

    def generate(self, analogs, target, exclude_keys):
        # Preserve input types/objects and the original generator's exception behavior.
        with _LOCK:
            if self.engine.cfg.gen_max_per_parent != 60 or self.engine.cfg.gen_max_total != 150:
                raise ValueError("Pinned experiment requires unchanged budgets60/150")
            if sys.gettrace() is not None:
                raise RuntimeError("An active debugger/tracer would make the audit ambiguous")
            observer = _Observer(self, self.query_id, target, exclude_keys)
            result, error = None, None
            try:
                sys.settrace(observer.trace)
                result = self.call_generate(analogs, target, exclude_keys)
                return result
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                sys.settrace(None)
                self.last_audit = observer.finish(result, error)

    def __enter__(self):
        if self._installed or self.engine.generate is not self.original_generate:
            raise RuntimeError("Another patch replaced this engine generator")
        self.engine.generate = self._wrapper
        self._installed = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.engine.generate is not self._wrapper:
            raise RuntimeError("Engine generator changed concurrently; refusing to overwrite it")
        self.engine.generate = self.original_generate
        self._installed = False

    def write_last_audit(self, path):
        if self.last_audit is None:
            raise RuntimeError("No generation call has finished")
        Path(path).write_text(json.dumps(self.last_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
