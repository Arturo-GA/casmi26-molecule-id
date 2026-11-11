"""Seed-only, reversible mass-feasibility selection; no answers or ranking changes."""
from __future__ import annotations

import hashlib
import inspect
import json
import math
from pathlib import Path
from typing import Any, Literal

Mode = Literal["mass_feasible", "original_top6"]
DERIVE_SHA256 = "7c1e8c3afb4c17a3ae58fbc6c36fd4cfc552da97b9129c9b46cca3cdc6ee4892"


class MassFeasibleParents:
    """Nest INSIDE GenerationPatch(..., 'baseline_observer').

    This wraps E.generate only. E._last_an and the analogs supplied to E.run's
    features remain untouched. Selection is from the original ordering, never
    from returned products or a known target identity.
    """

    def __init__(self, engine: Any, derive: Any, mode: Mode = "mass_feasible") -> None:
        if mode not in ("mass_feasible", "original_top6"):
            raise ValueError("Unsupported seed-selection mode")
        self.engine, self.derive, self.mode = engine, derive, mode
        self.original_generate = engine.generate
        owner = getattr(self.original_generate, "__self__", None)
        if getattr(owner, "mode", None) != "baseline_observer" or getattr(owner, "engine", None) is not engine:
            raise ValueError("Nest inside GenerationPatch(E,hooks,'baseline_observer')")
        source = Path(inspect.getsourcefile(derive.matching_transforms))
        if hashlib.sha256(source.read_bytes()).hexdigest() != DERIVE_SHA256:
            raise ValueError("Original derive.py source hash differs")
        if derive._TRANSFORMS["carboxyl_CH3"][1] != {"O": 2}:
            raise ValueError("Mass correction must NOT be active in this seed-only experiment")
        self.source_pin = {"path": str(source), "sha256": DERIVE_SHA256}
        self._query_id: str | None = None
        self.last_audit: dict[str, Any] | None = None
        self._installed = False
        self._wrapper = self.generate
        self._check_budget()

    def _check_budget(self) -> None:
        cfg = self.engine.cfg
        if (cfg.gen_n_analog, cfg.gen_max_per_parent, cfg.gen_max_total) != (6, 60, 150):
            raise ValueError("Keep original6 parents/60 raw products/150 accepted budgets")
        if cfg.gen_min_sim != .3 or cfg.ppm_win != 10 or cfg.gen_tol_da != .004:
            raise ValueError("Keep original similarity threshold and mass tolerances")

    @property
    def query_id(self) -> str | None:
        return self._query_id

    @query_id.setter
    def query_id(self, value: str | None) -> None:
        self._query_id = value
        self.last_audit = None

    def generate(self, analogs: Any, target: float, exclude_keys: set[str]) -> Any:
        self._check_budget()
        cfg, library = self.engine.cfg, self.engine.L
        target = float(target)
        if not math.isfinite(target) or target <= 0:
            raise ValueError("Target must be positive observed neutral mass")
        tol = max(float(cfg.gen_tol_da), target * float(cfg.ppm_win) * 1e-6)
        rows: list[dict[str, Any]] = []
        chosen, original_chosen = [], []
        # Original engine returns a list; reject one-shot iterators to avoid
        # exhausting or changing the object passed to the baseline control.
        if not isinstance(analogs, (list, tuple)):
            raise TypeError("Expected the original list/tuple of spectral analogs")
        if len(analogs) > 100:
            raise ValueError("Original analog channel must remain capped at100")
        captured_analogs = getattr(self.engine, "_last_an", None)
        captured_before = list(captured_analogs) if captured_analogs is not None else None
        for rank, item in enumerate(analogs, 1):
            sid, sim, shift, is_np = item
            sid, sim = int(sid), float(sim)
            mass = float(library.struct_mass[sid])
            if not math.isfinite(mass) or mass <= 0 or not math.isfinite(sim):
                raise ValueError("Invalid public parent metadata")
            delta = target - mass
            combos = self.derive.matching_transforms(delta, tol=tol, max_steps=2)
            eligible = sim >= cfg.gen_min_sim
            old = eligible and len(original_chosen) < cfg.gen_n_analog
            if old:
                original_chosen.append(item)
            feasible = eligible and bool(combos)
            selected = old if self.mode == "original_top6" else feasible and len(chosen) < cfg.gen_n_analog
            if selected:
                chosen.append(item)
            rows.append(dict(original_rank=rank, sid=sid, smiles=str(library.struct_smiles[sid]),
                             mass=mass, delta=delta, similarity=sim, shift=float(shift),
                             is_np=bool(is_np), matching_combo_count=len(combos),
                             above_similarity_threshold=eligible, mass_feasible=feasible,
                             original_top6=old, selected=bool(selected)))
        audit = dict(schema=1, query_id=self.query_id, mode=self.mode, target_mass=target,
                     tolerance_da=tol, analog_count=len(rows), selected_count=len(chosen),
                     mass_feasible_eligible_count=sum(r["mass_feasible"] for r in rows),
                     parents=rows, original_selected_sids=[int(x[0]) for x in original_chosen],
                     selected_sids=[int(x[0]) for x in chosen],
                     source_pin=self.source_pin, original_grammar=True,
                     full_analog_channel_preserved=False, audit_complete=False,
                     labels_loaded=False, generation_exception=None)
        self.last_audit = audit
        try:
            # Control passes the identical original analog object. Treated arm
            # passes only selected seeds; it never modifies analogs in place.
            result = self.original_generate(analogs if self.mode == "original_top6" else chosen,
                                            target, exclude_keys)
        except BaseException as exc:
            audit["generation_exception"] = f"{type(exc).__name__}: {exc}"
            raise
        else:
            audit["generated_accepted_count"] = len(result)
            audit["full_analog_channel_preserved"] = (
                getattr(self.engine, "_last_an", None) is captured_analogs and
                (captured_before is None or list(captured_analogs) == captured_before))
            if not audit["full_analog_channel_preserved"]:
                raise RuntimeError("The original analog feature channel changed")
            audit["audit_complete"] = True
            return result

    def __enter__(self) -> "MassFeasibleParents":
        if self._installed or self.engine.generate is not self.original_generate:
            raise RuntimeError("Generator already changed by another wrapper")
        self.engine.generate = self._wrapper
        self._installed = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.engine.generate is not self._wrapper:
            raise RuntimeError("Generator changed concurrently; refusing to overwrite it")
        self.engine.generate = self.original_generate
        self._installed = False

    def write_last_audit(self, path: str | Path) -> None:
        if self.last_audit is None:
            raise RuntimeError("No generation call finished for this query")
        Path(path).write_text(json.dumps(self.last_audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
