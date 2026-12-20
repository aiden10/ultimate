#!/usr/bin/env python3
"""Probe SSBU v13.0.5 fighter-kind constants and legal-stage bounds and write src/constants.py.

The probe starts the built ssbu.exe once per legal stage in parallel (no IPC bridge needed) with
the runtime's SSBU_PROBE_CONSTANTS hook, resolves FIGHTER_KIND_* Lua constants from the game's
own table, and reads the stage camera range and blast zones from sv_camera_manager. Stage ledge
coordinates are the measured walk-off x positions (verified against the game with an OVERRIDE
walk-off probe) and are combined with the live-probed blast zones.

Usage:
    python tools/probe_constants.py [--out PATH] [--timeout SECONDS] [--jobs N]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parent.parent
ROOT = AI_ROOT.parent
DEFAULT_SSBU_ROOT = Path(os.environ.get("SSBU_ROOT", ROOT / "OpenSmash-Ultimate"))
DEFAULT_OUT = AI_ROOT / "src" / "constants.py"

LEGAL_STAGE_SPECS = {
    "battle_field": {"display": "Battlefield", "debug": "battle_field", "edge": 80.0},
    "battle_field_s": {"display": "Small Battlefield", "debug": "battle_field_s", "edge": 80.0},
    "end": {"display": "Final Destination", "debug": "end", "edge": 80.0},
    "poke_stadium2": {"display": "Pokemon Stadium 2", "debug": "poke_stadium2", "edge": 94.0},
    "animal_village": {"display": "Smashville", "debug": "animal_village", "edge": 70.5},
}

# Measured with tools/probe_geometry_live.py and walk-off probes (last x with on_ground=1).
MEASURED_EDGES = {
    "battle_field": 79.4,
    "battle_field_s": 78.8,
    "end": 79.1,
    "poke_stadium2": 93.7,
    "animal_village": 70.2,
}

# Measured with tools/probe_geometry_live.py on Battlefield (stage_id=0).
MEASURED_PLATFORMS = {
    "battle_field": [
        {"name": "left",  "y": 24.13, "x_left": -58.87, "x_right": -25.35},
        {"name": "right", "y": 24.13, "x_left":  25.35, "x_right":  58.87},
        {"name": "top",   "y": 47.2,  "x_left": -16.7,  "x_right":  16.7},
    ],
    "end": [],
}

_COMMON_ALIASES = {
    "battlefield": "battle_field",
    "small_battlefield": "battle_field_s",
    "battle_field_small": "battle_field_s",
    "final_destination": "end",
    "fd": "end",
    "pokemon_stadium_2": "poke_stadium2",
    "ps2": "poke_stadium2",
    "smashville": "animal_village",
}


def _fighter_names(ssbu_root: Path) -> list[str]:
    names = []
    nro_dir = ssbu_root / "dump" / "nro"
    if nro_dir.is_dir():
        for p in sorted(nro_dir.glob("lua2cpp_*.nro")):
            name = p.stem[len("lua2cpp_"):]
            if name not in ("common", "item"):
                names.append(name)
    if not names:
        names = ["mario", "fox", "lucina", "wolf", "captain", "kirby", "link", "boss"]
    return names


def _prepare_worker_save(worker_root: Path, ssbu_root: Path) -> None:
    src = ssbu_root / "save"
    dst = worker_root / "save"
    if src.is_dir():
        shutil.copytree(src, dst)
    else:
        (dst / "0123456789abcdeffedcba9876543210" / "save_data").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(AI_ROOT))
    from libultimate.save import complete_worker_save
    complete_worker_save(worker_root)


def _run_stage_probe(ssbu_root: Path, stage_key: str, names_path: Path, tmp_dir: Path, timeout: float) -> dict:
    sys.path.insert(0, str(AI_ROOT))
    from libultimate.console import build_debug_match, default_menu_sequence

    exe = ssbu_root / "build" / "ssbu.exe"
    worker_root = tmp_dir / f"probe_{stage_key}"
    worker_root.mkdir(parents=True, exist_ok=True)
    _prepare_worker_save(worker_root, ssbu_root)
    debug_match = build_debug_match(
        "fox", "mario", p1_type="cpu", p2_type="cpu", cpu=9,
        stage=LEGAL_STAGE_SPECS[stage_key]["debug"], stock=1, items="off", hazards="off",
        time_minutes=7, extra={"seed": "111"},
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("SSBU_")}
    env.update({
        "SSBU_DATA_ROOT": str(worker_root),
        "SSBU_HEADLESS": "1",
        "SSBU_FFW": "1",
        "SSBU_SPEED": "0",
        "SSBU_VOLUME": "0",
        "SSBU_RENDERER": "null",
        "SSBU_ERROR_DIALOG": "0",
        "SSBU_SKIP_MOVIES": "30",
        "SSBU_DISPLAY": str(ssbu_root / "config" / "display.ini"),
        "SSBU_CONTROLLERS": str(ssbu_root / "config" / "controllers.ini"),
        "SSBU_SEQ": default_menu_sequence(),
        "SSBU_DEBUG_MATCH": debug_match,
        "SSBU_DEBUG_END": "80",
        "SSBU_PROBE_CONSTANTS": "1",
        "SSBU_PROBE_NAMES": str(names_path),
    })
    log_path = tmp_dir / f"probe_{stage_key}.log"
    with open(log_path, "wb") as logf:
        proc = subprocess.Popen([str(exe), "dump\\modules"], cwd=str(ssbu_root), env=env,
                                stdout=logf, stderr=subprocess.STDOUT)
        t0 = time.monotonic()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            rc = -9
        elapsed = time.monotonic() - t0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    consts: dict[str, int] = {}
    bounds: Counter = Counter()
    stage_ids: Counter = Counter()
    for line in text.splitlines():
        m = re.match(r"\[probe\] const (\S+) (\d+) (-?\d+)", line)
        if m and m.group(2) == "1":
            consts[m.group(1)] = int(m.group(3))
        m = re.match(r"\[probe\] bounds ([0-9a-fA-F]+) (.*)", line)
        if m:
            vals = tuple(float(x) for x in m.group(2).split())
            if len(vals) == 8:
                bounds[vals] += 1
                stage_ids[int(m.group(1), 16)] += 1
    return {
        "stage": stage_key,
        "rc": rc,
        "elapsed": elapsed,
        "consts": consts,
        "bounds": bounds.most_common(1)[0][0] if bounds else None,
        "stage_id": stage_ids.most_common(1)[0][0] if stage_ids else None,
        "log": str(log_path),
    }


def probe(ssbu_root: Path = DEFAULT_SSBU_ROOT, *, timeout: float = 75.0, jobs: int = 5) -> tuple[dict, dict]:
    if not (ssbu_root / "build" / "ssbu.exe").is_file():
        raise FileNotFoundError(f"ssbu.exe not found under {ssbu_root / 'build'}")
    names = _fighter_names(ssbu_root)
    with tempfile.TemporaryDirectory(prefix="ssbu_probe_") as td:
        tmp = Path(td)
        names_path = tmp / "fighter_const_names.txt"
        names_path.write_text("".join(f"FIGHTER_KIND_{n.upper()}\n" for n in names), encoding="utf-8")
        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(jobs, len(LEGAL_STAGE_SPECS)))) as ex:
            futs = {
                ex.submit(_run_stage_probe, ssbu_root, key, names_path, tmp, timeout): key
                for key in LEGAL_STAGE_SPECS
            }
            for fut in concurrent.futures.as_completed(futs):
                key = futs[fut]
                try:
                    results[key] = fut.result()
                except Exception as e:
                    results[key] = {"stage": key, "rc": -1, "consts": {}, "bounds": None,
                                    "stage_id": None, "error": f"{type(e).__name__}: {e}", "log": ""}
        consts: dict[str, int] = {}
        for key in LEGAL_STAGE_SPECS:
            consts.update(results[key].get("consts") or {})
        fighter_ids: dict[int, str] = {}
        for const, value in consts.items():
            if not const.startswith("FIGHTER_KIND_"):
                continue
            name = const[len("FIGHTER_KIND_"):].lower()
            if value >= 0 and value not in fighter_ids:
                fighter_ids[value] = name
        missing = [k for k in LEGAL_STAGE_SPECS if results[k].get("bounds") is None]
        if missing:
            details = "; ".join(f"{k}: rc={results[k].get('rc')} {results[k].get('error','') or results[k].get('log')}"
                                for k in missing)
            raise RuntimeError(f"stage probe failed for {missing}: {details}")
        return results, fighter_ids


def render_constants(results: dict, fighter_ids: dict[int, str]) -> str:
    stages = {}
    for key, spec in LEGAL_STAGE_SPECS.items():
        r = results[key]
        rg = r["bounds"][:4]
        bz = r["bounds"][4:]
        edge = MEASURED_EDGES.get(key, spec["edge"])
        stages[key] = {
            "name": key,
            "display_name": spec["display"],
            "debug_name": spec["debug"],
            "stage_id": int(r["stage_id"]) if r["stage_id"] is not None else None,
            "edge_x": edge,
            "left_edge": -edge,
            "right_edge": edge,
            "floor_y": 0.0,
            "stage_y": 0.0,
            "left_blast": bz[0],
            "right_blast": bz[1],
            "top_blast": bz[2],
            "bottom_blast": bz[3],
            "camera_range": list(rg),
            "blastzones": list(bz),
            "platforms": MEASURED_PLATFORMS.get(key, []),
        }
    fighter_names = {int(k): v for k, v in sorted(fighter_ids.items())}
    lines = []
    lines.append('"""Generated by tools/probe_constants.py from SSBU v13.0.5 runtime memory.')
    lines.append("")
    lines.append("Do not edit by hand; re-run the probe to refresh fighter IDs and stage blast zones.")
    lines.append('"""')
    lines.append("from __future__ import annotations")
    lines.append("")
    lines.append("from typing import Any, Mapping")
    lines.append("")
    lines.append("LEGAL_STAGES: dict[str, dict[str, Any]] = {")
    for key, st in stages.items():
        lines.append(f"    {key!r}: {{")
        for k in ("name", "display_name", "debug_name", "stage_id", "edge_x", "left_edge", "right_edge",
                  "floor_y", "stage_y", "left_blast", "right_blast", "top_blast", "bottom_blast"):
            lines.append(f"        {k!r}: {st[k]!r},")
        lines.append(f"        'camera_range': {st['camera_range']!r},")
        lines.append(f"        'blastzones': {st['blastzones']!r},")
        lines.append(f"        'platforms': {st['platforms']!r},")
        lines.append("    },")
    lines.append("}")
    lines.append("")
    lines.append(f"FIGHTER_ID_TO_NAME: dict[int, str] = {fighter_names!r}")
    lines.append("FIGHTER_NAME_TO_ID: dict[str, int] = {name: fid for fid, name in FIGHTER_ID_TO_NAME.items()}")
    lines.append("")
    lines.append("STAGE_ALIASES: dict[str, str] = {")
    lines.append("    'battle_field': 'battle_field',")
    lines.append("    'battlefield': 'battle_field',")
    lines.append("    'battle_field_s': 'battle_field_s',")
    lines.append("    'small_battlefield': 'battle_field_s',")
    lines.append("    'battle_field_small': 'battle_field_s',")
    lines.append("    'end': 'end',")
    lines.append("    'final_destination': 'end',")
    lines.append("    'fd': 'end',")
    lines.append("    'poke_stadium2': 'poke_stadium2',")
    lines.append("    'pokemon_stadium_2': 'poke_stadium2',")
    lines.append("    'ps2': 'poke_stadium2',")
    lines.append("    'animal_village': 'animal_village',")
    lines.append("    'smashville': 'animal_village',")
    lines.append("}")
    lines.append("STAGE_NAME_BY_ID: dict[int, str] = {st['stage_id']: name for name, st in LEGAL_STAGES.items()}")
    lines.append("STAGE_ID_MAP: dict[str, int] = {name: st['stage_id'] for name, st in LEGAL_STAGES.items()}")
    lines.append("")
    lines.append("")
    lines.append("def resolve_stage(stage: Any) -> str | None:")
    lines.append('    """Normalize a stage name, alias, stage id, or object with .stage_id to a LEGAL_STAGES key."""')
    lines.append("    if stage is None:")
    lines.append("        return None")
    lines.append("    if hasattr(stage, 'stage_id'):")
    lines.append("        stage = stage.stage_id")
    lines.append("    if hasattr(stage, 'value'):")
    lines.append("        stage = stage.value")
    lines.append("    if isinstance(stage, str):")
    lines.append("        return STAGE_ALIASES.get(stage.lower(), stage if stage in LEGAL_STAGES else None)")
    lines.append("    if isinstance(stage, int):")
    lines.append("        return STAGE_NAME_BY_ID.get(stage)")
    lines.append("    return None")
    lines.append("")
    lines.append("")
    lines.append("def get_stage_bounds(stage: Any) -> dict[str, Any]:")
    lines.append("    key = resolve_stage(stage)")
    lines.append("    if key is None:")
    lines.append("        raise KeyError(f'unknown stage: {stage!r}')")
    lines.append("    return LEGAL_STAGES[key]")
    lines.append("")
    lines.append("")
    lines.append("def compute_is_offstage(*args, **kwargs) -> bool:")
    lines.append('    """Return True when a fighter is airborne off the stage edge or below stage floor.')
    lines.append("")
    lines.append("    Accepts either (x, y, stage=..., on_ground=False) or (player, stage), where player")
    lines.append("    exposes .x, .y and .on_ground; stage may be a name, alias, raw stage id, or Stage.")
    lines.append('    """')
    lines.append("    stage = kwargs.pop('stage', kwargs.pop('stage_id', None))")
    lines.append("    on_ground = bool(kwargs.pop('on_ground', kwargs.pop('grounded', False)))")
    lines.append("    edge_margin = float(kwargs.pop('edge_margin', 0.0))")
    lines.append("    floor_margin = float(kwargs.pop('floor_margin', 4.0))")
    lines.append("    if kwargs:")
    lines.append("        raise TypeError(f'unexpected keyword arguments: {sorted(kwargs)}')")
    lines.append("    if len(args) == 2 and hasattr(args[0], 'x') and hasattr(args[0], 'y'):")
    lines.append("        player, stage = args")
    lines.append("        x, y = float(player.x), float(player.y)")
    lines.append("        on_ground = bool(getattr(player, 'on_ground', on_ground))")
    lines.append("    elif len(args) >= 2:")
    lines.append("        x, y = float(args[0]), float(args[1])")
    lines.append("        rest = list(args[2:])")
    lines.append("        if stage is None and rest:")
    lines.append("            stage = rest.pop(0)")
    lines.append("        if rest:")
    lines.append("            on_ground = bool(rest.pop(0))")
    lines.append("        if rest:")
    lines.append("            raise TypeError('too many positional arguments')")
    lines.append("    else:")
    lines.append("        raise TypeError('compute_is_offstage expects (x, y, stage, on_ground) or (player, stage)')")
    lines.append("    bounds = get_stage_bounds(stage)")
    lines.append("    if on_ground:")
    lines.append("        return False")
    lines.append("    if x < bounds['left_edge'] - edge_margin or x > bounds['right_edge'] + edge_margin:")
    lines.append("        return True")
    lines.append("    floor = float(bounds.get('stage_y', 0.0))")
    lines.append("    if y < floor - floor_margin:")
    lines.append("        return True")
    lines.append("    if y <= bounds['bottom_blast']:")
    lines.append("        return True")
    lines.append("    return False")
    lines.append("")
    lines.append("")
    lines.append("__all__ = [")
    lines.append("    'LEGAL_STAGES', 'FIGHTER_ID_TO_NAME', 'FIGHTER_NAME_TO_ID',")
    lines.append("    'STAGE_ALIASES', 'STAGE_NAME_BY_ID', 'STAGE_ID_MAP',")
    lines.append("    'resolve_stage', 'get_stage_bounds', 'compute_is_offstage',")
    lines.append("]")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ssbu-root", type=Path, default=DEFAULT_SSBU_ROOT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--timeout", type=float, default=75.0)
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args(argv)
    results, fighter_ids = probe(args.ssbu_root, timeout=args.timeout, jobs=args.jobs)
    if len(fighter_ids) < 10:
        raise RuntimeError(f"probe resolved too few fighter kinds: {len(fighter_ids)}")
    content = render_constants(results, fighter_ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(content, encoding="utf-8")
    print(f"wrote {args.out} ({len(fighter_ids)} fighters, {len(LEGAL_STAGE_SPECS)} stages)")
    for key in LEGAL_STAGE_SPECS:
        r = results[key]
        bz = r["bounds"][4:]
        print(f"  {key}: stage_id={r['stage_id']} blast={bz} elapsed={r['elapsed']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
