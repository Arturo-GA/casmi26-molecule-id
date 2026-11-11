"""Pinned Engine2 retrieval masking, without reindexing its molecular pool.

Insert AFTER L['row_p'] is built and BEFORE deleting L['ik']/L['smi'] or building
the spectrum index. Reuses the audited CSR compactor and R67B identity closure.
"""
from __future__ import annotations
import ast
from functools import lru_cache
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
from typing import Any
import numpy as np

FUNCTION_PINS = {
    "pool_window": "3e66eee4b553f45a5f9f197bbafead7267a431e62d816986305fc99ce130b993",
    "build_index": "adedd927dd36f5d82fdea169786109a89ff4cb7371824c5dc5e8d4ac442254e5",
    "molecule_channels": "e38beb83e63ebf3dbe542df2aec9d31aebad4a66c720ad2ffd6fe7f40ddf7b7f",
    "compute_channels": "5361e58ddfb370ea178d8d188f92e6e7dd316be8f7911439e29d3765b20fba6e",
    "make_submissions": "c87d4566d2a24b4c86d2e7095ce551f79d035ec73e18e540050306ef12231607",
}


def _canonical_ast(node: ast.AST) -> str:
    """Keep the original 3.12 AST pins on both supported runtimes.

    Python 3.13 added show_empty=False to ast.dump, omitting empty list fields
    that 3.12 always emitted. Explicitly retain those fields on 3.13; source and
    all existing pins remain unchanged. None fields retain stdlib defaults.
    """
    options = {"include_attributes": False}
    if "show_empty" in inspect.signature(ast.dump).parameters:
        options["show_empty"] = True
    return ast.dump(node, **options)


def _function_sha(fn: Any) -> str:
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
    return hashlib.sha256(_canonical_ast(tree.body[0]).encode()).hexdigest()


class Engine2Mask:
    def __init__(self, namespace: dict[str, Any], library: dict[str, Any], pool: dict[str, Any],
                 identity_mask: Any, audit_path: str | Path, compact_arrays: Any) -> None:
        if namespace.get("_r68_engine2_mask") is not None:
            raise RuntimeError("Engine2 mask already installed")
        if namespace.get("POOL") is not pool:
            raise ValueError("Expected the actual Engine2 global POOL")
        if not {"smi", "ik", "row_p", "off", "mz", "it"} <= set(library):
            raise ValueError("Install after row_p and before deleting library identity columns")
        self.namespace, self.pool, self.identity_mask = namespace, pool, identity_mask
        self.audit_path = Path(audit_path)
        self.originals = {name: namespace[name] for name in FUNCTION_PINS}
        for name, fn in self.originals.items():
            if _function_sha(fn) != FUNCTION_PINS[name]:
                raise ValueError(f"Unpinned Engine2 function: {name}")
        n = len(pool["mass"])
        for name in ("fp", "mass", "keys", "smiles"):
            if len(pool[name]) != n:
                raise ValueError(f"Engine2 pool alignment failure: {name}")
        if np.any(np.diff(pool["mass"]) < 0):
            raise ValueError("Pool must remain sorted by mass")
        self.report: dict[str, Any] = dict(
            scope="ENGINE2_LIBRARY_POOL_AND_ANALOGS", labels_loaded=False,
            mask_sha256=identity_mask.report.get("mask_sha256"),
            lookup_sha256=identity_mask.report.get("lookup_sha256"),
            source_function_pins=FUNCTION_PINS, pool_rows=n, pool_reindexed=False,
            pool_arrays_modified=False, windows=[], index_checks=[], channel_checks=[],
            record_checks=[], submission_checks=[], status="INSTALLING")
        self._installed = False
        self.masked_library = self._compact_library(library, compact_arrays)
        self._install()

    @lru_cache(maxsize=200000)
    def forbidden_pid(self, pid: int) -> bool:
        pid = int(pid)
        if pid < 0 or pid >= len(self.pool["mass"]):
            raise IndexError("Invalid Engine2 pool index")
        return bool(self.identity_mask.forbidden(str(self.pool["smiles"][pid]), str(self.pool["keys"][pid])))

    def _assert_pids(self, values: Any, label: str) -> np.ndarray:
        a = np.asarray(values, dtype=np.int64)
        if a.ndim != 1:
            raise ValueError(f"Non-vector index: {label}")
        if any(self.forbidden_pid(int(i)) for i in np.unique(a)):
            raise AssertionError(f"Forbidden identity in Engine2 {label}")
        return a

    def _compact_library(self, library: dict[str, Any], compact_arrays: Any) -> dict[str, Any]:
        n = len(library["smi"])
        # Same global closure as Engine1; raw keys additionally participate here.
        removed = np.fromiter((self.identity_mask.forbidden(str(s), str(k))
                               for s, k in zip(library["smi"], library["ik"])), dtype=bool, count=n)
        observed_groups = {self.identity_mask.lookup[str(s)][0] for s, b in zip(library["smi"], removed)
                           if b and str(s) in self.identity_mask.lookup
                           and self.identity_mask.lookup[str(s)][0] in self.identity_mask.groups}
        if observed_groups != self.identity_mask.groups:
            raise AssertionError("Not all globally withdrawn identity groups were found in Engine2 train references")
        keep = ~removed
        if not keep.any():
            raise ValueError("Mask would leave an empty spectral library")
        out: dict[str, Any] = {}
        for name, values in library.items():
            if name in ("off", "mz", "it"):
                continue
            if not isinstance(values, np.ndarray) or len(values) != n:
                raise ValueError(f"Unaligned Engine2 library field: {name}")
            out[name] = values[keep]
        # Audited implementation copies overlapping spans before writing; original
        # peak arrays are writable Engine2 allocations, never mounted dataset files.
        out["off"], out["mz"], out["it"] = compact_arrays(
            library["off"], library["mz"], library["it"], keep, inplace=True)
        if len(out["off"]) != len(out["smi"]) + 1 or out["off"][-1] != len(out["mz"]) or len(out["mz"]) != len(out["it"]):
            raise AssertionError("CSR alignment failure after reference masking")
        if any(self.identity_mask.forbidden(str(s), str(k)) for s, k in zip(out["smi"], out["ik"])):
            raise AssertionError("Forbidden reference survived CSR masking")
        linked = np.asarray(out["row_p"], np.int64)
        self._assert_pids(linked[linked >= 0], "retained library-to-pool links")
        self.report["library"] = dict(rows_before=n, removed=int(removed.sum()), rows_after=len(out["smi"]),
                                       withdrawn_groups_found=len(observed_groups),
                                       peaks_retained=len(out["mz"]), remaining_forbidden=0,
                                       original_pool_indices_preserved=True)
        return out

    def _install(self) -> None:
        old = self.originals
        def pool_window(target: float, ppm: float) -> np.ndarray:
            pids = np.asarray(old["pool_window"](target, ppm), np.int64)
            keep = np.fromiter((not self.forbidden_pid(int(i)) for i in pids), bool, count=len(pids))
            admitted = pids[keep]
            self._assert_pids(admitted, "mass window")
            self.report["windows"].append(dict(target_mass=float(target), ppm=float(ppm),
                                                before=len(pids), removed=int((~keep).sum()), after=len(admitted),
                                                remaining_forbidden=0))
            return admitted
        def build_index(library: dict[str, Any]) -> dict[str, Any]:
            if library is not self.masked_library:
                raise AssertionError("Engine2 index must use the masked library object")
            index = old["build_index"](library)
            self._assert_pids(library["row_p"][index["lib_rows"]], "direct reference index")
            for channel in ("all", "pos", "neg"):
                rep = index[channel]
                self._assert_pids(rep["rep_p"], channel + " analog representatives")
                if not np.array_equal(rep["rep_p"], library["row_p"][rep["rep"]]):
                    raise AssertionError("Analog representative/pool alignment changed")
            self.report["index_checks"].append(dict(direct_rows=len(index["lib_rows"]),
                representatives={k:len(index[k]["rep_p"]) for k in ("all","pos","neg")},remaining_forbidden=0))
            self.save()
            return index
        def molecule_channels(*args: Any, **kwargs: Any) -> Any:
            result = old["molecule_channels"](*args, **kwargs)
            lib, analogs, polarity_analogs = result
            self._assert_pids(lib[0], "direct-match structures")
            self._assert_pids([a[0] for a in analogs], "analogs")
            self._assert_pids([a[0] for a in polarity_analogs], "polarity analogs")
            self.report["channel_checks"].append(dict(direct_structures=len(lib[0]),analogs=len(analogs),
                                                        polarity_analogs=len(polarity_analogs),remaining_forbidden=0))
            return result
        def compute_channels(*args: Any, **kwargs: Any) -> Any:
            result = old["compute_channels"](*args, **kwargs)
            _, records = result
            for record in records:
                self._assert_pids(record["cand"], "candidate records")
                for name in ("ana", "anapol"):
                    self._assert_pids([a[0] for a in record.get(name, [])], name + " records")
                self.report["record_checks"].append(dict(query_id=str(record["mid"]),
                    candidates=len(record["cand"]),remaining_forbidden=0,
                    target_mass=float(record["target"]) if "target" in record else None,
                    neutral_mass_valid=bool("target" in record and np.isfinite(record["target"]) and record["target"]>0),
                    neural_logits_available=record.get("zlog") is not None))
            self.save()
            return result
        def make_submissions(*args: Any, **kwargs: Any) -> Any:
            result = old["make_submissions"](*args, **kwargs)
            for name, frame in result.items():
                for values in frame["smiles"]:
                    if any(self.identity_mask.forbidden(s) for s in str(values).split(";") if s):
                        raise AssertionError("Forbidden identity in Engine2 output or filler")
                self.report["submission_checks"].append(dict(variant=name,queries=len(frame),remaining_forbidden=0))
            self.report["status"] = "PASS_ENGINE2_RETRIEVAL_MASK"
            self.save()
            return result
        self.wrappers = dict(pool_window=pool_window, build_index=build_index, molecule_channels=molecule_channels,
                             compute_channels=compute_channels, make_submissions=make_submissions)
        self.namespace.update(self.wrappers)
        self.namespace["_r68_engine2_mask"] = self
        self._installed = True
        self.report["status"] = "INSTALLED_NOT_YET_FULLY_AUDITED"
        self.save()

    def save(self) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_path.write_text(json.dumps(self.report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def restore_functions(self) -> None:
        """Restore callable bindings only; a compacted library cannot be unmasked."""
        if not self._installed:
            return
        if any(self.namespace[name] is not fn for name, fn in self.wrappers.items()):
            raise RuntimeError("Engine2 callbacks changed concurrently")
        self.namespace.update(self.originals)
        self.namespace.pop("_r68_engine2_mask", None)
        self._installed = False


def install_engine2_mask(namespace: dict[str, Any], library: dict[str, Any], pool: dict[str, Any],
                         *, payload: str | Path | None = None, audit_path: str | Path,
                         identity_mask: Any | None = None) -> tuple[dict[str, Any], Engine2Mask]:
    """Return (compacted_library,guard); call before build_index.

    Adapter insertion immediately before del L['ik'], L['smi']:
        from engine2_mask import install_engine2_mask
        L, _guard = install_engine2_mask(globals(),L,POOL,payload=PAYLOAD,audit_path=PATH)
    """
    from legacy_mask import compact_arrays
    if identity_mask is None:
        if payload is None:
            raise ValueError("Provide the frozen aggregated identity mask payload")
        from component_mask import RetrievalMask
        identity_mask = RetrievalMask(payload)
    guard = Engine2Mask(namespace, library, pool, identity_mask, audit_path, compact_arrays)
    return guard.masked_library, guard


def audit_engine2_coverage(scope: dict[str, Any],
                           receipt_path: str | Path = "/kaggle/working/r68_engine2_mask.json") -> dict[str, Any]:
    """Allow only audited zero-candidate queries, never silently missing queries.

    Public compute_channels appends exactly one record per group even if its
    mass window is empty. Public eng_runner omits such records from ENG. This
    validation-only adaptation preserves that absence (no invented list/ID).
    Invalid masses or missing records remain fatal.
    """
    report=json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    assert report["status"]=="PASS_ENGINE2_RETRIEVAL_MASK", "Engine2 did not complete its audit"
    expected=set(scope["te"].molecule_id.astype(str))
    records=report["record_checks"]
    ids=[r["query_id"] for r in records]
    assert len(ids)==len(set(ids))==len(expected) and set(ids)==expected, "Engine2 query records missing/duplicated"
    for record in records:
        assert record["remaining_forbidden"]==0
        assert isinstance(record["candidates"],int) and record["candidates"]>=0
        assert record.get("neutral_mass_valid") is True, "Engine2 missing or invalid neutral mass"
        mass=record.get("target_mass")
        assert mass is not None and np.isfinite(mass) and mass>0, "Engine2 invalid target mass"
    nonempty={r["query_id"] for r in records if r["candidates"]>0}
    exported=set(map(str,scope["ENG"]))
    assert exported==nonempty, "Engine2 exported IDs differ from audited nonempty records"
    return dict(status="PASS_ENGINE2_QUERY_COVERAGE",queries=len(expected),
                queries_with_candidates=len(nonempty),audited_empty_queries=sorted(expected-nonempty),
                predictions_modified=False,missing_or_failed_queries_accepted=False)


def patch_validation_cell48(code: str) -> str:
    """Apply AFTER PubChem patch (which validates the original cell SHA)."""
    anchor="assert _active <= set(map(str, ENG)), 'Engine 2 did not cover all active molecules'"
    assert code.count(anchor)==1, "Cell48 coverage validation anchor drift"
    replacement=("from engine2_mask import audit_engine2_coverage as _r68_e2_coverage\n"
                 "_r68_engine2_coverage = _r68_e2_coverage(globals())")
    result=code.replace(anchor,replacement)
    compile(result,"r68_cell48_validation_only","exec")
    return result


def patch_engine_cell(code: str, *, payload_env: str = "R68_PAYLOAD",
                      audit_path: str = "/kaggle/working/r68_engine2_mask.json") -> str:
    """Adapt exact frozen cell32, without executing its embedded source here."""
    tree = ast.parse(code)
    assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "ENG_FILES" for t in n.targets))
    files = ast.literal_eval(assignment.value)
    body = files["casmi_engine.py"]
    functions = {n.name:n for n in ast.parse(body).body if isinstance(n, ast.FunctionDef)}
    for name, pin in FUNCTION_PINS.items():
        digest = hashlib.sha256(_canonical_ast(functions[name]).encode()).hexdigest()
        if digest != pin:
            raise ValueError(f"Cell32 Engine2 source differs: {name}")
    old = '    del L["ik"], L["smi"]'
    if body.count(old) != 1:
        raise ValueError("Expected one hook after Engine2 pool/row_p construction")
    insertion = ('    from engine2_mask import install_engine2_mask\n'
                 '    L, _r68_guard = install_engine2_mask(globals(), L, POOL, '
                 f'payload=os.environ[{payload_env!r}], audit_path={audit_path!r})\n' + old)
    marker = 'for _n, _src in ENG_FILES.items():'
    if code.count(marker) != 1 or code.count('workers=os.cpu_count()') != 1:
        raise ValueError("Unexpected frozen Engine2 emit/worker launch structure")
    adapter = (f"_r68_old = {old!r}\n_r68_new = {insertion!r}\n"
               "assert ENG_FILES['casmi_engine.py'].count(_r68_old)==1\n"
               "ENG_FILES['casmi_engine.py']=ENG_FILES['casmi_engine.py'].replace(_r68_old,_r68_new)\n")
    result = (f"assert not os.path.exists({audit_path!r}), 'Refusing a stale Engine2 mask receipt'\n" +
              code.replace(marker, adapter + marker).replace('workers=os.cpu_count()', 'workers=1'))
    # The public cell catches subprocess errors and continues with ENG={}. A full
    # comparison must instead stop if this masked channel did not finish.
    result += ("\nassert ENG, 'R68 Engine2 channel failed or returned no lists'\n"
               f"_r68_e2_receipt = json.load(open({audit_path!r}))\n"
               "assert _r68_e2_receipt['status']=='PASS_ENGINE2_RETRIEVAL_MASK'\n"
               "assert sum(r['candidates']>0 for r in _r68_e2_receipt['record_checks'])==len(ENG), 'Engine2 output/mask count differs'\n")
    compile(result, "r68_frozen_cell32_masked", "exec")
    return result
