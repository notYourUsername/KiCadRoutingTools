#!/usr/bin/env python3
"""Unit and end-to-end tests for 1+N+1 HDI blind microvia and buried core via support.

Covers:
1. kicad_parser + kicad_writer round-trip for (via micro ...), (via blind ...),
   and legacy (via ...) through-vias (numeric and KiCad 10 net-name dialects).
2. check_drc.py layer-span isolation and true collision detection for microvias
   and buried core vias.
3. Rust GridObstacleMap HDI mode, span independence, static_via_bitmap non-leak,
   and subset buried_mask with 255 sentinels.
4. End-to-end route.py --hdi-1n1 on synthetic 10-layer boards:
   - Case 1: Full 10-layer stackup (F.Cu..B.Cu), 2 nets over dense B.Cu pads,
     emitting both microvias and buried vias with 0 check_drc and 0 kicad-cli DRC.
   - Case 2: Subset inner routing layers (F.Cu In2.Cu In3.Cu In6.Cu In7.Cu B.Cu)
     transitioning In2.Cu <-> In3.Cu over foreign F.Cu + B.Cu pads, emitting
     (via blind ... (layers "In1.Cu" "In8.Cu")) with 0 check_drc and 0 kicad-cli DRC.
   - Case 3: Legacy default without --hdi-1n1 emits through-vias (via_type="through",
     layers=["F.Cu", "B.Cu"]).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

try:
    import pytest as _pytest
except ImportError:
    _pytest = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "py_router"), os.path.join(ROOT, "py_tools"),
           os.path.join(ROOT, "rust_router")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kicad_parser import (
    Via,
    parse_kicad_pcb,
    via_layer_span,
    via_spans_share_dielectric,
)
from kicad_writer import generate_via_sexpr
from check_drc import run_drc
from grid_router import GridObstacleMap


TEN_COPPER_LAYERS = [
    "F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu",
    "In5.Cu", "In6.Cu", "In7.Cu", "In8.Cu", "B.Cu",
]

TEN_LAYER_BLOCK = """  (layers
    (0 "F.Cu" signal)
    (1 "In1.Cu" signal)
    (2 "In2.Cu" signal)
    (3 "In3.Cu" signal)
    (4 "In4.Cu" signal)
    (5 "In5.Cu" signal)
    (6 "In6.Cu" signal)
    (7 "In7.Cu" signal)
    (8 "In8.Cu" signal)
    (31 "B.Cu" signal)
    (36 "B.SilkS" user "B.Silkscreen")
    (37 "F.SilkS" user "F.Silkscreen")
    (38 "B.Mask" user)
    (39 "F.Mask" user)
    (44 "Edge.Cuts" user)
  )"""


def _uid() -> str:
    return str(uuid.uuid4())


def _make_10l_board(nets: list, body: str, width: float = 30.0, height: float = 20.0) -> str:
    """Build a valid KiCad 9 10-layer PCB S-expression with Edge.Cuts outline."""
    net_lines = ['  (net 0 "")'] + [f'  (net {nid} "{name}")' for nid, name in nets]
    nets_str = "\n".join(net_lines)
    return f"""(kicad_pcb
  (version 20241229)
  (generator "pcbnew")
  (generator_version "9.0")
  (general
    (thickness 1.6)
    (legacy_teardrops no)
  )
  (paper "A4")
{TEN_LAYER_BLOCK}
  (setup
    (pad_to_mask_clearance 0)
    (allow_soldermask_bridges_in_footprints no)
  )
{nets_str}
  (gr_rect (start 0 0) (end {width} {height})
    (stroke (width 0.1) (type default))
    (fill none)
    (layer "Edge.Cuts")
    (uuid "{_uid()}")
  )
{body}
)
"""


def _write_hdi_kicad_pro(pcb_path: Path) -> Path:
    """Write a sibling .kicad_pro configured for 1+N+1 HDI rules."""
    pro_path = pcb_path.with_suffix(".kicad_pro")
    pro = {
        "board": {
            "design_settings": {
                "meta": {"version": 2},
                "rules": {
                    "allow_blind_buried_vias": True,
                    "allow_microvias": True,
                    "max_error": 0.005,
                    "min_clearance": 0.075,
                    "min_connection": 0.0,
                    "min_copper_edge_clearance": 0.2,
                    "min_groove_width": 0.0,
                    "min_hole_clearance": 0.075,
                    "min_hole_to_hole": 0.20,
                    "min_microvia_diameter": 0.20,
                    "min_microvia_drill": 0.08,
                    "min_resolved_spokes": 2,
                    "min_silk_clearance": 0.0,
                    "min_text_height": 0.8,
                    "min_text_thickness": 0.08,
                    "min_through_hole_diameter": 0.15,
                    "min_track_width": 0.075,
                    "min_via_annular_width": 0.05,
                    "min_via_diameter": 0.25,
                    "solder_mask_to_copper_clearance": 0.0,
                    "use_height_for_length_calcs": True,
                },
                "rule_severities": {
                    "annular_width": "error",
                    "clearance": "error",
                    "copper_edge_clearance": "error",
                    "drill_out_of_range": "error",
                    "hole_clearance": "error",
                    "hole_to_hole": "error",
                    "holes_co_located": "error",
                    "items_not_allowed": "error",
                    "microvia_drill_out_of_range": "error",
                    "shorting_items": "error",
                    "tracks_crossing": "error",
                    "unconnected_items": "error",
                    "via_dangling": "warning",
                    "track_dangling": "warning",
                    "solder_mask_bridge": "ignore",
                    "lib_footprint_mismatch": "ignore",
                    "missing_courtyard": "ignore",
                    "courtyards_overlap": "ignore",
                },
            }
        },
        "meta": {"filename": pro_path.name, "version": 3},
        "net_settings": {
            "classes": [
                {
                    "bus_width": 12,
                    "clearance": 0.0762,
                    "diff_pair_gap": 0.1,
                    "diff_pair_via_gap": 0.25,
                    "diff_pair_width": 0.1,
                    "line_style": 0,
                    "microvia_diameter": 0.25,
                    "microvia_drill": 0.10,
                    "name": "Default",
                    "pcb_color": "rgba(0, 0, 0, 0.000)",
                    "priority": 2147483647,
                    "schematic_color": "rgba(0, 0, 0, 0.000)",
                    "track_width": 0.08,
                    "via_diameter": 0.30,
                    "via_drill": 0.15,
                    "wire_width": 6,
                }
            ],
            "meta": {"version": 4},
            "net_colors": None,
            "netclass_assignments": None,
            "netclass_patterns": [],
        },
    }
    pro_path.write_text(json.dumps(pro, indent=2), encoding="utf-8")
    return pro_path


def _smd_fp(ref: str, x: float, y: float, layer: str, net_id: int, net_name: str,
            sx: float = 0.4, sy: float = 0.4) -> str:
    return f"""  (footprint "Test:Pad"
    (layer "{layer}")
    (uuid "{_uid()}")
    (at {x:.4f} {y:.4f})
    (property "Reference" "{ref}" (at 0 -1 0) (layer "F.SilkS") (hide yes) (uuid "{_uid()}")
      (effects (font (size 0.5 0.5) (thickness 0.1)))
    )
    (pad "1" smd rect (at 0 0) (size {sx:.4f} {sy:.4f}) (layers "{layer}")
      (net {net_id} "{net_name}") (uuid "{_uid()}")
    )
  )"""


def _seg(x1: float, y1: float, x2: float, y2: float, width: float, layer: str, net_id: int) -> str:
    return (
        f'  (segment (start {x1:.4f} {y1:.4f}) (end {x2:.4f} {y2:.4f}) '
        f'(width {width:.4f}) (layer "{layer}") (net {net_id}) (uuid "{_uid()}"))'
    )


@contextmanager
def _ensure_tmp_path(tmp_path):
    if tmp_path is not None:
        yield Path(tmp_path)
    else:
        with tempfile.TemporaryDirectory(prefix="hdi_test_") as d:
            yield Path(d)


def _approx(actual: float, expected: float, tol: float = 1e-6) -> bool:
    return abs(actual - expected) <= tol


def _run_kicad_cli_drc(pcb_path: Path):
    """Run kicad-cli pcb drc --severity-all --format json and return parsed JSON."""
    kicad_cli = shutil.which("kicad-cli")
    if not kicad_cli:
        if _pytest is not None:
            _pytest.skip("kicad-cli not found in PATH")
        return None
    report_path = pcb_path.with_suffix(".drc.json")
    proc = subprocess.run(
        [
            kicad_cli, "pcb", "drc",
            "--severity-all",
            "--format", "json",
            "--output", str(report_path),
            str(pcb_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert report_path.exists(), (
        f"kicad-cli pcb drc failed to produce report (rc={proc.returncode}): "
        f"{proc.stdout}\n{proc.stderr}"
    )
    return json.loads(report_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. kicad_parser + kicad_writer round-trip
# ---------------------------------------------------------------------------

def test_via_parser_writer_roundtrip(tmp_path=None):
    """(via micro ...), (via blind ...), and (via ...) serialize and re-parse cleanly."""
    with _ensure_tmp_path(tmp_path) as tmp:
        v_micro_top = generate_via_sexpr(
            10.0, 5.0, 0.25, 0.10, ["F.Cu", "In1.Cu"], net_id=1, via_type="micro"
        )
        v_buried = generate_via_sexpr(
            10.25, 5.25, 0.30, 0.15, ["In1.Cu", "In8.Cu"], net_id=1, via_type="blind"
        )
        v_micro_bot = generate_via_sexpr(
            10.5, 5.5, 0.25, 0.10, ["In8.Cu", "B.Cu"], net_id=2, via_type="micro"
        )
        v_through = generate_via_sexpr(
            12.0, 6.0, 0.40, 0.20, ["F.Cu", "B.Cu"], net_id=2, via_type="through"
        )

        assert "(via micro" in v_micro_top
        assert "(via blind" in v_buried
        assert "(via micro" in v_micro_bot
        assert "(via\n" in v_through or "(via\r\n" in v_through

        pcb_text = _make_10l_board(
            [(1, "/SIG1"), (2, "/SIG2")],
            "\n".join([v_micro_top, v_buried, v_micro_bot, v_through]),
        )
        pcb_path = tmp / "roundtrip.kicad_pcb"
        pcb_path.write_text(pcb_text, encoding="utf-8")

        pcb = parse_kicad_pcb(str(pcb_path))
        assert len(pcb.vias) == 4

        by_xy = {(round(v.x, 3), round(v.y, 3)): v for v in pcb.vias}

        m_top = by_xy[(10.0, 5.0)]
        assert m_top.via_type == "micro"
        assert m_top.layers == ["F.Cu", "In1.Cu"]
        assert _approx(m_top.size, 0.25)
        assert _approx(m_top.drill, 0.10)
        assert m_top.net_id == 1

        buried = by_xy[(10.25, 5.25)]
        assert buried.via_type == "blind"
        assert buried.layers == ["In1.Cu", "In8.Cu"]
        assert _approx(buried.size, 0.30)
        assert _approx(buried.drill, 0.15)
        assert buried.net_id == 1

        m_bot = by_xy[(10.5, 5.5)]
        assert m_bot.via_type == "micro"
        assert m_bot.layers == ["In8.Cu", "B.Cu"]
        assert _approx(m_bot.size, 0.25)
        assert _approx(m_bot.drill, 0.10)
        assert m_bot.net_id == 2

        thru = by_xy[(12.0, 6.0)]
        assert thru.via_type == "through"
        assert thru.layers == ["F.Cu", "B.Cu"]
        assert _approx(thru.size, 0.40)
        assert _approx(thru.drill, 0.20)
        assert thru.net_id == 2

        # Verify helper functions on parsed vias
        assert via_layer_span(m_top, TEN_COPPER_LAYERS) == {"F.Cu", "In1.Cu"}
        assert via_layer_span(buried, TEN_COPPER_LAYERS) == set(TEN_COPPER_LAYERS[1:-1])
        assert via_layer_span(m_bot, TEN_COPPER_LAYERS) == {"In8.Cu", "B.Cu"}
        assert via_layer_span(thru, TEN_COPPER_LAYERS) == set(TEN_COPPER_LAYERS)

        assert via_spans_share_dielectric(m_top, buried, TEN_COPPER_LAYERS) is False
        assert via_spans_share_dielectric(m_bot, buried, TEN_COPPER_LAYERS) is False
        assert via_spans_share_dielectric(m_top, m_bot, TEN_COPPER_LAYERS) is False
        assert via_spans_share_dielectric(buried, thru, TEN_COPPER_LAYERS) is True
        assert via_spans_share_dielectric(m_top, thru, TEN_COPPER_LAYERS) is True


def test_via_parser_writer_roundtrip_kicad10_named_nets(tmp_path=None):
    """KiCad 10 (net "name") dialect preserves via_type, layers, size, drill."""
    with _ensure_tmp_path(tmp_path) as tmp:
        v_micro = generate_via_sexpr(
            8.0, 8.0, 0.25, 0.10, ["F.Cu", "In1.Cu"], net_id=1, net_name="/SIG1", via_type="micro"
        )
        v_blind = generate_via_sexpr(
            9.0, 8.0, 0.30, 0.15, ["In1.Cu", "In8.Cu"], net_id=2, net_name="/SIG2", via_type="blind"
        )
        pcb_text = _make_10l_board([(1, "/SIG1"), (2, "/SIG2")], f"{v_micro}\n{v_blind}")
        pcb_path = tmp / "roundtrip_v10.kicad_pcb"
        pcb_path.write_text(pcb_text, encoding="utf-8")

        pcb = parse_kicad_pcb(str(pcb_path))
        assert len(pcb.vias) == 2
        by_x = {round(v.x, 3): v for v in pcb.vias}
        assert by_x[8.0].via_type == "micro"
        assert by_x[8.0].layers == ["F.Cu", "In1.Cu"]
        assert by_x[8.0].net_id == 1
        assert by_x[9.0].via_type == "blind"
        assert by_x[9.0].layers == ["In1.Cu", "In8.Cu"]
        assert by_x[9.0].net_id == 2


# ---------------------------------------------------------------------------
# 2. check_drc.py layer-span isolation & true collision cases
# ---------------------------------------------------------------------------

def _run_hdi_drc(tmp_path: Path, name: str, body: str):
    pcb_path = tmp_path / f"{name}.kicad_pcb"
    pcb_path.write_text(_make_10l_board([(1, "/A"), (2, "/B")], body), encoding="utf-8")
    return run_drc(
        str(pcb_path),
        clearance=0.0762,
        hole_to_hole_clearance=0.20,
        min_track_width=0.0762,
        min_via_diameter=0.25,
        min_via_drill=0.10,
        quiet=True,
    )


def test_check_drc_hdi_isolation(tmp_path=None):
    """Non-overlapping layer spans produce 0 DRC violations."""
    with _ensure_tmp_path(tmp_path) as tmp:
        # (a) Top microvia F.Cu-In1.Cu (0.25/0.10) directly over different-net B.Cu SMD pad
        body_top_over_bot = "\n".join([
            _smd_fp("U_BOT", 10.0, 10.0, "B.Cu", 2, "/B", sx=0.6, sy=0.6),
            generate_via_sexpr(10.0, 10.0, 0.25, 0.10, ["F.Cu", "In1.Cu"], net_id=1, via_type="micro"),
        ])
        v = _run_hdi_drc(tmp, "iso_micro_over_bot", body_top_over_bot)
        assert len(v) == 0, f"Unexpected violations: {v}"

        # (b) Buried core via In1.Cu-In8.Cu (0.30/0.15) directly between F.Cu and B.Cu SMD pads
        body_buried_between_outer = "\n".join([
            _smd_fp("U_TOP", 10.0, 10.0, "F.Cu", 2, "/B", sx=0.6, sy=0.6),
            _smd_fp("U_BOT", 10.0, 10.0, "B.Cu", 2, "/B", sx=0.6, sy=0.6),
            generate_via_sexpr(10.0, 10.0, 0.30, 0.15, ["In1.Cu", "In8.Cu"], net_id=1, via_type="blind"),
        ])
        v = _run_hdi_drc(tmp, "iso_buried_between_outer", body_buried_between_outer)
        assert len(v) == 0, f"Unexpected violations: {v}"

        # (c) Staggered 0.25/0.10 microvia + 0.30/0.15 buried via at (+0.25, +0.25)
        #     (0.35355 mm c-to-c) on different nets -> 0 violations at clr=0.0762, h2h=0.20
        body_staggered = "\n".join([
            generate_via_sexpr(10.0, 10.0, 0.25, 0.10, ["F.Cu", "In1.Cu"], net_id=1, via_type="micro"),
            generate_via_sexpr(10.25, 10.25, 0.30, 0.15, ["In1.Cu", "In8.Cu"], net_id=2, via_type="blind"),
        ])
        v = _run_hdi_drc(tmp, "iso_staggered_micro_buried", body_staggered)
        assert len(v) == 0, f"Unexpected violations: {v}"


def test_check_drc_hdi_true_collisions(tmp_path=None):
    """True collisions on shared copper layers are still caught by check_drc."""
    with _ensure_tmp_path(tmp_path) as tmp:
        # (a) Same-layer F.Cu pad vs F.Cu-In1.Cu microvia
        body_pad_micro = "\n".join([
            _smd_fp("U_TOP", 10.0, 10.0, "F.Cu", 2, "/B", sx=0.6, sy=0.6),
            generate_via_sexpr(10.0, 10.0, 0.25, 0.10, ["F.Cu", "In1.Cu"], net_id=1, via_type="micro"),
        ])
        v = _run_hdi_drc(tmp, "col_pad_micro", body_pad_micro)
        assert any(x["type"] == "pad-via" for x in v), f"Expected pad-via violation, got: {v}"

        # (b) Two overlapping buried In1.Cu-In8.Cu vias
        body_buried_buried = "\n".join([
            generate_via_sexpr(10.0, 10.0, 0.30, 0.15, ["In1.Cu", "In8.Cu"], net_id=1, via_type="blind"),
            generate_via_sexpr(10.15, 10.0, 0.30, 0.15, ["In1.Cu", "In8.Cu"], net_id=2, via_type="blind"),
        ])
        v = _run_hdi_drc(tmp, "col_buried_buried", body_buried_buried)
        assert any(x["type"] in ("via-via", "via-drill") for x in v), (
            f"Expected via-via/via-drill violation, got: {v}"
        )

        # (c) In2.Cu trace vs buried In1.Cu-In8.Cu via
        body_seg_buried = "\n".join([
            _seg(9.0, 10.0, 11.0, 10.0, 0.08, "In2.Cu", net_id=2),
            generate_via_sexpr(10.0, 10.0, 0.30, 0.15, ["In1.Cu", "In8.Cu"], net_id=1, via_type="blind"),
        ])
        v = _run_hdi_drc(tmp, "col_seg_buried", body_seg_buried)
        assert any(x["type"] == "via-segment" for x in v), f"Expected via-segment violation, got: {v}"


# ---------------------------------------------------------------------------
# 3. Rust GridObstacleMap HDI unit tests
# ---------------------------------------------------------------------------

def test_rust_grid_obstacle_map_hdi_span_isolation_and_no_static_leak():
    """Verify set_hdi_mode, span independence, ref-counting, and static_via_bitmap non-leak."""
    obs = GridObstacleMap(10)
    # 10-layer stack: 0=F.Cu, 1..8=In1..In8, 9=B.Cu
    buried_mask = sum(1 << i for i in range(1, 9))
    obs.set_hdi_mode(True, 0, 1, 8, 9, buried_mask)

    # Block micro_top at (10, 10) -> must NOT block micro_bot or buried
    obs.add_blocked_vias_micro_top_batch(np.array([[10, 10]], dtype=np.int32))
    assert obs.is_micro_top_blocked(10, 10) is True
    assert obs.is_micro_bot_blocked(10, 10) is False
    assert obs.is_buried_blocked(10, 10) is False
    assert obs.is_hdi_transition_blocked(10, 10, 0, 1, 0) is True
    assert obs.is_hdi_transition_blocked(10, 10, 1, 0, 0) is True
    assert obs.is_hdi_transition_blocked(10, 10, 8, 9, 0) is False
    assert obs.is_hdi_transition_blocked(10, 10, 1, 4, 0) is False

    # Block micro_bot at (20, 20)
    obs.add_blocked_vias_micro_bot_batch(np.array([[20, 20]], dtype=np.int32))
    assert obs.is_micro_bot_blocked(20, 20) is True
    assert obs.is_micro_top_blocked(20, 20) is False
    assert obs.is_buried_blocked(20, 20) is False
    assert obs.is_hdi_transition_blocked(20, 20, 8, 9, 0) is True
    assert obs.is_hdi_transition_blocked(20, 20, 9, 8, 0) is True
    assert obs.is_hdi_transition_blocked(20, 20, 0, 1, 0) is False
    assert obs.is_hdi_transition_blocked(20, 20, 2, 7, 0) is False

    # Block buried at (30, 30) with ref-count = 2 and verify ref-counted removal
    pts_buried = np.array([[30, 30]], dtype=np.int32)
    obs.add_blocked_vias_buried_batch(pts_buried)
    obs.add_blocked_vias_buried_batch(pts_buried)
    assert obs.is_buried_blocked(30, 30) is True
    assert obs.is_micro_top_blocked(30, 30) is False
    assert obs.is_micro_bot_blocked(30, 30) is False
    assert obs.is_hdi_transition_blocked(30, 30, 1, 8, 0) is True
    assert obs.is_hdi_transition_blocked(30, 30, 3, 6, 0) is True
    assert obs.is_hdi_transition_blocked(30, 30, 0, 1, 0) is False
    assert obs.is_hdi_transition_blocked(30, 30, 8, 9, 0) is False
    obs.remove_blocked_vias_buried_batch(pts_buried)
    assert obs.is_buried_blocked(30, 30) is True
    obs.remove_blocked_vias_buried_batch(pts_buried)
    assert obs.is_buried_blocked(30, 30) is False

    # static_via_bitmap MUST NOT leak into micro_top, micro_bot, or buried checks
    obs.add_static_blocked_via(40, 40)
    assert obs.is_via_blocked_rung(40, 40, 0) is True
    assert obs.is_micro_top_blocked(40, 40) is False
    assert obs.is_micro_bot_blocked(40, 40) is False
    assert obs.is_buried_blocked(40, 40) is False
    assert obs.is_hdi_transition_blocked(40, 40, 0, 1, 0) is False
    assert obs.is_hdi_transition_blocked(40, 40, 8, 9, 0) is False
    assert obs.is_hdi_transition_blocked(40, 40, 2, 5, 0) is False
    # Direct outer-to-outer (0 -> 9) is a through-via transition and MUST see static_via_bitmap
    assert obs.is_hdi_transition_blocked(40, 40, 0, 9, 0) is True


def test_rust_grid_obstacle_map_hdi_subset_sentinels():
    """Subset inner layers with 255 sentinels for missing In1/In8 route buried transitions cleanly."""
    # Subset: [F.Cu(0), In2.Cu(1), In3.Cu(2), In6.Cu(3), In7.Cu(4), B.Cu(5)]
    obs = GridObstacleMap(6)
    buried_mask = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
    obs.set_hdi_mode(True, 0, 255, 255, 5, buried_mask)

    obs.add_static_blocked_via(50, 50)
    # In2 <-> In3 (1 <-> 2) is in buried_mask -> uses buried map (unblocked)
    assert obs.is_hdi_transition_blocked(50, 50, 1, 2, 0) is False
    assert obs.is_hdi_transition_blocked(50, 50, 2, 4, 0) is False
    # F.Cu <-> In2 (0 <-> 1) is NOT a microvia (in_top_idx == 255) -> falls back to through-via map (blocked)
    assert obs.is_hdi_transition_blocked(50, 50, 0, 1, 0) is True
    # Blocking buried at (50, 50) blocks (1 <-> 2)
    obs.add_blocked_vias_buried_batch(np.array([[50, 50]], dtype=np.int32))
    assert obs.is_hdi_transition_blocked(50, 50, 1, 2, 0) is True


# ---------------------------------------------------------------------------
# 4. End-to-end route.py --hdi-1n1 tests
# ---------------------------------------------------------------------------

def _run_route_cli(input_pcb: Path, output_pcb: Path, extra_args: list, env_overrides=None):
    cmd = [
        sys.executable,
        os.path.join(ROOT, "py_router", "route.py"),
        str(input_pcb),
        str(output_pcb),
    ] + extra_args
    env = None
    if env_overrides:
        env = dict(os.environ)
        env.update(env_overrides)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
    assert proc.returncode == 0, (
        f"route.py failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return proc


def _anchored_inner_wall(tag: str, x: float, layer: str, net_id: int, net_name: str,
                         y_top: float = 0.5, y_bot: float = 19.5, width: float = 0.30) -> str:
    """Create a DRC-clean inner-layer barrier segment anchored at both ends by pads+vias."""
    return "\n".join([
        _smd_fp(f"U_{tag}T", x, y_top, "F.Cu", net_id, net_name, sx=0.35, sy=0.35),
        _smd_fp(f"U_{tag}B", x, y_bot, "F.Cu", net_id, net_name, sx=0.35, sy=0.35),
        generate_via_sexpr(x, y_top, 0.30, 0.15, ["F.Cu", "B.Cu"], net_id=net_id, via_type="through"),
        generate_via_sexpr(x, y_bot, 0.30, 0.15, ["F.Cu", "B.Cu"], net_id=net_id, via_type="through"),
        _seg(x, y_top, x, y_bot, width, layer, net_id),
    ])


def test_e2e_hdi_full_10l_micro_and_buried(tmp_path=None):
    """Case 1: 10-layer HDI routing over dense foreign B.Cu pads emits micro + buried vias, 0 DRC."""
    with _ensure_tmp_path(tmp_path) as tmp:
        items = [
            _smd_fp("U_S1A", 5.0, 8.0, "F.Cu", 1, "/SIG1", sx=0.4, sy=0.4),
            _smd_fp("U_S1B", 21.0, 8.0, "F.Cu", 1, "/SIG1", sx=0.4, sy=0.4),
            _smd_fp("U_S2A", 5.0, 12.0, "F.Cu", 2, "/SIG2", sx=0.4, sy=0.4),
            _smd_fp("U_S2B", 21.0, 12.0, "F.Cu", 2, "/SIG2", sx=0.4, sy=0.4),
            # Dense B.Cu blocker field under the routing corridor (leaves y<2 and y>18 clear for wall anchors)
            _smd_fp("U_BBLK", 13.0, 10.0, "B.Cu", 3, "/BOT_BLK", sx=22.0, sy=16.0),
            # F.Cu crossing wall (single SMD pad, no dangling tracks) + anchored In1.Cu wall
            _smd_fp("U_TOPWALL", 13.0, 10.0, "F.Cu", 4, "/TOP_WALL", sx=0.30, sy=19.2),
            _anchored_inner_wall("IN1W", 13.6, "In1.Cu", 5, "/IN1_WALL"),
        ]
        nets = [
            (1, "/SIG1"), (2, "/SIG2"), (3, "/BOT_BLK"), (4, "/TOP_WALL"), (5, "/IN1_WALL")
        ]
        in_pcb = tmp / "case1_in.kicad_pcb"
        out_pcb = tmp / "case1_out.kicad_pcb"
        in_pcb.write_text(_make_10l_board(nets, "\n".join(items), width=26.0, height=20.0), encoding="utf-8")
        _write_hdi_kicad_pro(in_pcb)
        _write_hdi_kicad_pro(out_pcb)

        _run_route_cli(
            in_pcb,
            out_pcb,
            [
                "--nets", "/SIG1", "/SIG2",
                "--keep-input-copper",
                "--hdi-1n1",
                "--layers", *TEN_COPPER_LAYERS,
                "--via-size", "0.30",
                "--via-drill", "0.15",
                "--microvia-size", "0.25",
                "--microvia-drill", "0.10",
                "--track-width", "0.08",
                "--clearance", "0.0762",
                "--grid-step", "0.05",
                "--hole-to-hole-clearance", "0.20",
                "--board-edge-clearance", "0.20",
            ],
            env_overrides={"KICAD_RIP_PREEXISTING": "0"},
        )

        pcb = parse_kicad_pcb(str(out_pcb))
        routed_vias = [v for v in pcb.vias if v.net_id in (1, 2)]
        micro_vias = [v for v in routed_vias if v.via_type == "micro"]
        buried_vias = [v for v in routed_vias if v.via_type == "blind"]
        through_vias = [v for v in routed_vias if v.via_type == "through"]

        through_over_blk = [
            v for v in through_vias
            if 2.0 <= v.x <= 24.0 and 2.0 <= v.y <= 18.0
        ]
        assert len(micro_vias) >= 2, f"Expected >=2 microvias, got {routed_vias}"
        assert len(buried_vias) >= 2, f"Expected >=2 buried vias, got {routed_vias}"
        assert len(through_over_blk) == 0, (
            f"Expected 0 through-vias over B.Cu blocker, got {through_over_blk}"
        )
        for v in micro_vias:
            assert v.layers == ["F.Cu", "In1.Cu"]
            assert _approx(v.size, 0.25)
            assert _approx(v.drill, 0.10)
        for v in buried_vias:
            assert v.layers == ["In1.Cu", "In8.Cu"]
            assert _approx(v.size, 0.30)
            assert _approx(v.drill, 0.15)

        # Internal check_drc
        drc_v = run_drc(
            str(out_pcb),
            clearance=0.0762,
            hole_to_hole_clearance=0.20,
            min_track_width=0.0762,
            min_via_diameter=0.25,
            min_via_drill=0.10,
            quiet=True,
        )
        assert len(drc_v) == 0, f"check_drc violations: {drc_v}"

        # Authoritative KiCad DRC
        report = _run_kicad_cli_drc(out_pcb)
        if report is not None:
            assert report.get("violations", []) == [], f"kicad-cli violations: {report.get('violations')}"
            assert report.get("unconnected_items", []) == [], (
                f"kicad-cli unconnected items: {report.get('unconnected_items')}"
            )


def test_e2e_hdi_subset_inner_layers_buried_only(tmp_path=None):
    """Case 2: Subset inner layers transition In2.Cu <-> In3.Cu over foreign F.Cu+B.Cu pads."""
    with _ensure_tmp_path(tmp_path) as tmp:
        items = [
            # Left anchor for /INNER_SIG -> lands on In2.Cu at (6, 10)
            _smd_fp("U_L", 2.5, 10.0, "F.Cu", 1, "/INNER_SIG", sx=0.4, sy=0.4),
            _seg(2.5, 10.0, 3.3, 10.0, 0.08, "F.Cu", 1),
            generate_via_sexpr(3.3, 10.0, 0.25, 0.10, ["F.Cu", "In1.Cu"], net_id=1, via_type="micro"),
            _seg(3.3, 10.0, 3.8, 10.0, 0.08, "In1.Cu", 1),
            generate_via_sexpr(3.8, 10.0, 0.30, 0.15, ["In1.Cu", "In8.Cu"], net_id=1, via_type="blind"),
            _seg(3.8, 10.0, 6.0, 10.0, 0.08, "In2.Cu", 1),
            # Right anchor for /INNER_SIG -> lands on In3.Cu at (20, 10)
            _smd_fp("U_R", 23.5, 10.0, "F.Cu", 1, "/INNER_SIG", sx=0.4, sy=0.4),
            _seg(23.5, 10.0, 22.7, 10.0, 0.08, "F.Cu", 1),
            generate_via_sexpr(22.7, 10.0, 0.25, 0.10, ["F.Cu", "In1.Cu"], net_id=1, via_type="micro"),
            _seg(22.7, 10.0, 22.2, 10.0, 0.08, "In1.Cu", 1),
            generate_via_sexpr(22.2, 10.0, 0.30, 0.15, ["In1.Cu", "In8.Cu"], net_id=1, via_type="blind"),
            _seg(22.2, 10.0, 20.0, 10.0, 0.08, "In3.Cu", 1),
            # Foreign F.Cu + B.Cu pads blanketing the entire middle x=5.5..20.5, y=1.5..18.5
            _smd_fp("U_FBLK", 13.0, 10.0, "F.Cu", 2, "/TOP_BLK", sx=15.0, sy=17.0),
            _smd_fp("U_BBLK", 13.0, 10.0, "B.Cu", 3, "/BOT_BLK", sx=15.0, sy=17.0),
            # Full-corridor F.Cu walls isolating U_L and U_R from the middle, and anchored inner-layer
            # walls forcing an In2.Cu -> In3.Cu buried-via transition at x in (11.5, 13.5).
            _smd_fp("U_FWL", 5.0, 10.0, "F.Cu", 8, "/FWL", sx=0.30, sy=19.2),
            _smd_fp("U_FWR", 21.0, 10.0, "F.Cu", 9, "/FWR", sx=0.30, sy=19.2),
            _anchored_inner_wall("W3", 10.0, "In3.Cu", 4, "/IN3_WALL"),
            _anchored_inner_wall("W6", 10.5, "In6.Cu", 6, "/IN6_WALL"),
            _anchored_inner_wall("W7", 11.0, "In7.Cu", 7, "/IN7_WALL"),
            _anchored_inner_wall("W2", 14.0, "In2.Cu", 5, "/IN2_WALL"),
        ]
        nets = [
            (1, "/INNER_SIG"), (2, "/TOP_BLK"), (3, "/BOT_BLK"),
            (4, "/IN3_WALL"), (5, "/IN2_WALL"), (6, "/IN6_WALL"), (7, "/IN7_WALL"),
            (8, "/FWL"), (9, "/FWR"),
        ]
        in_pcb = tmp / "case2_in.kicad_pcb"
        out_pcb = tmp / "case2_out.kicad_pcb"
        in_pcb.write_text(_make_10l_board(nets, "\n".join(items), width=26.0, height=20.0), encoding="utf-8")
        _write_hdi_kicad_pro(in_pcb)
        _write_hdi_kicad_pro(out_pcb)

        _run_route_cli(
            in_pcb,
            out_pcb,
            [
                "--nets", "/INNER_SIG",
                "--keep-input-copper",
                "--hdi-1n1",
                "--layers", "F.Cu", "In2.Cu", "In3.Cu", "In6.Cu", "In7.Cu", "B.Cu",
                "--via-size", "0.30",
                "--via-drill", "0.15",
                "--microvia-size", "0.25",
                "--microvia-drill", "0.10",
                "--track-width", "0.08",
                "--clearance", "0.0762",
                "--grid-step", "0.05",
                "--hole-to-hole-clearance", "0.20",
                "--board-edge-clearance", "0.20",
            ],
        )

        pcb = parse_kicad_pcb(str(out_pcb))
        # New vias placed inside the F.Cu/B.Cu blanket region (x in 5.5..20.5)
        interior_vias = [v for v in pcb.vias if v.net_id == 1 and 5.5 <= v.x <= 20.5]
        assert len(interior_vias) >= 1, f"Expected >=1 buried via inside outer-pad blanket, got {pcb.vias}"
        for v in interior_vias:
            assert v.via_type == "blind", f"Expected blind/buried via, got {v}"
            assert v.layers == ["In1.Cu", "In8.Cu"], f"Expected In1.Cu-In8.Cu span, got {v.layers}"

        drc_v = run_drc(
            str(out_pcb),
            clearance=0.0762,
            hole_to_hole_clearance=0.20,
            min_track_width=0.0762,
            min_via_diameter=0.25,
            min_via_drill=0.10,
            quiet=True,
        )
        assert len(drc_v) == 0, f"check_drc violations: {drc_v}"

        report = _run_kicad_cli_drc(out_pcb)
        if report is not None:
            assert report.get("violations", []) == [], f"kicad-cli violations: {report.get('violations')}"
            assert report.get("unconnected_items", []) == [], (
                f"kicad-cli unconnected items: {report.get('unconnected_items')}"
            )


def test_e2e_legacy_default_without_hdi_flag(tmp_path=None):
    """Case 3: Without --hdi-1n1, route.py keeps legacy through-via behavior."""
    with _ensure_tmp_path(tmp_path) as tmp:
        items = [
            _smd_fp("U_A", 5.0, 10.0, "F.Cu", 1, "/SIG", sx=0.5, sy=0.5),
            _smd_fp("U_B", 21.0, 10.0, "F.Cu", 1, "/SIG", sx=0.5, sy=0.5),
            # Full-corridor F.Cu wall forces a via to another layer and back
            _seg(13.0, 0.45, 13.0, 19.55, 0.40, "F.Cu", net_id=2),
        ]
        nets = [(1, "/SIG"), (2, "/WALL")]
        in_pcb = tmp / "case3_in.kicad_pcb"
        out_pcb = tmp / "case3_out.kicad_pcb"
        in_pcb.write_text(_make_10l_board(nets, "\n".join(items), width=26.0, height=20.0), encoding="utf-8")
        _write_hdi_kicad_pro(in_pcb)
        _write_hdi_kicad_pro(out_pcb)

        _run_route_cli(
            in_pcb,
            out_pcb,
            [
                "--nets", "/SIG",
                "--layers", "F.Cu", "In1.Cu", "In2.Cu", "B.Cu",
                "--via-size", "0.35",
                "--via-drill", "0.20",
                "--track-width", "0.10",
                "--clearance", "0.10",
                "--grid-step", "0.05",
                "--hole-to-hole-clearance", "0.20",
                "--board-edge-clearance", "0.20",
            ],
        )

        pcb = parse_kicad_pcb(str(out_pcb))
        sig_vias = [v for v in pcb.vias if v.net_id == 1]
        assert len(sig_vias) >= 2, f"Expected >=2 through-vias, got {sig_vias}"
        for v in sig_vias:
            assert v.via_type == "through", f"Expected legacy through via, got {v}"
            assert v.layers == ["F.Cu", "B.Cu"], f"Expected F.Cu-B.Cu layers, got {v.layers}"

        drc_v = run_drc(
            str(out_pcb),
            clearance=0.10,
            hole_to_hole_clearance=0.20,
            min_track_width=0.10,
            min_via_diameter=0.35,
            min_via_drill=0.20,
            quiet=True,
        )
        assert len(drc_v) == 0, f"check_drc violations: {drc_v}"


def test_raw_list_obstacle_updates_sync_hdi_maps():
    """Verify sort_copper_layers and raw-list add/remove helpers stay HDI-synced."""
    from kicad_parser import sort_copper_layers, Segment
    from obstacle_map import (
        add_segments_list_as_obstacles,
        remove_segments_list_from_obstacles,
        add_vias_list_as_obstacles,
        remove_vias_list_from_obstacles,
    )
    from routing_config import GridRouteConfig, GridCoord
    from grid_router import GridObstacleMap

    permuted = ["F.Cu", "In2.Cu", "In7.Cu", "B.Cu", "In1.Cu", "In8.Cu"]
    assert sort_copper_layers(permuted) == ["F.Cu", "In1.Cu", "In2.Cu", "In7.Cu", "In8.Cu", "B.Cu"]

    cfg = GridRouteConfig(
        layers=TEN_COPPER_LAYERS,
        track_width=0.08,
        clearance=0.0762,
        via_size=0.30,
        via_drill=0.15,
        grid_step=0.05,
        hole_to_hole_clearance=0.20,
        hdi_1n1=True,
        microvia_size=0.25,
        microvia_drill=0.10,
    )
    coord = GridCoord(cfg.grid_step)
    obs = GridObstacleMap(len(TEN_COPPER_LAYERS))
    obs.set_hdi_mode(True, 0, 1, 8, 9, 0x1FE, 50)

    gx, gy = coord.to_grid(10.0, 10.0)
    seg = Segment(start_x=9.0, start_y=10.0, end_x=11.0, end_y=10.0, width=0.08, layer="In2.Cu", net_id=1)
    add_segments_list_as_obstacles(obs, [seg], cfg)
    assert obs.is_buried_blocked(gx, gy) is True
    assert obs.is_micro_top_blocked(gx, gy) is False
    assert obs.is_micro_bot_blocked(gx, gy) is False
    remove_segments_list_from_obstacles(obs, [seg], cfg)
    assert obs.is_buried_blocked(gx, gy) is False

    vx, vy = coord.to_grid(12.0, 10.0)
    bvia = Via(x=12.0, y=10.0, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=1, via_type="blind")
    add_vias_list_as_obstacles(obs, [bvia], cfg)
    assert obs.is_buried_blocked(vx, vy) is True
    assert obs.is_micro_top_blocked(vx, vy) is True
    assert obs.is_micro_bot_blocked(vx, vy) is True
    remove_vias_list_from_obstacles(obs, [bvia], cfg)
    assert obs.is_buried_blocked(vx, vy) is False
    assert obs.is_micro_top_blocked(vx, vy) is False
    assert obs.is_micro_bot_blocked(vx, vy) is False


def test_permuted_stack_via_span_and_net_obstacle_sync():
    """Verify via_layer_span sorts permuted stacks, add_net_* syncs HDI maps, and free vias exclude partial spans."""
    from types import SimpleNamespace
    from kicad_parser import Segment, Pad, PCBData, BoardInfo
    from obstacle_map import (
        add_net_stubs_as_obstacles,
        add_net_pads_as_obstacles,
        add_net_vias_as_obstacles,
    )
    from routing_context import _add_free_via_positions
    from routing_config import GridRouteConfig, GridCoord
    from grid_router import GridObstacleMap

    permuted = ["F.Cu", "In2.Cu", "In7.Cu", "In3.Cu", "In6.Cu", "B.Cu", "In1.Cu", "In4.Cu", "In5.Cu", "In8.Cu"]
    bvia = Via(x=10.0, y=10.0, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=1, via_type="blind")
    span = via_layer_span(bvia, permuted)
    assert span == {"In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "In5.Cu", "In6.Cu", "In7.Cu", "In8.Cu"}, span

    mvia = Via(x=11.0, y=10.0, size=0.25, drill=0.10, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="micro")
    tvia = Via(x=12.0, y=10.0, size=0.30, drill=0.15, layers=["F.Cu", "B.Cu"], net_id=1, via_type="through")
    pad = Pad(
        global_x=13.0, global_y=10.0, local_x=0.0, local_y=0.0, size_x=0.4, size_y=0.4,
        shape="rect", layers=["F.Cu"], net_id=1, net_name="/N1", component_ref="U1", pad_number="1",
    )
    seg = Segment(start_x=14.0, start_y=10.0, end_x=15.0, end_y=10.0, width=0.08, layer="In2.Cu", net_id=1)

    pcb = PCBData(
        board_info=BoardInfo(layers=list(TEN_COPPER_LAYERS), copper_layers=list(TEN_COPPER_LAYERS)),
        footprints={},
        pads_by_net={1: [pad]},
        segments=[seg],
        vias=[bvia, mvia, tvia],
        nets={1: SimpleNamespace(name="/N1")},
    )
    cfg = GridRouteConfig(
        layers=permuted,
        track_width=0.08,
        clearance=0.0762,
        via_size=0.30,
        via_drill=0.15,
        grid_step=0.05,
        hole_to_hole_clearance=0.20,
        hdi_1n1=True,
        microvia_size=0.25,
        microvia_drill=0.10,
    )
    coord = GridCoord(cfg.grid_step)
    obs = GridObstacleMap(len(permuted))
    obs.set_hdi_mode(True, 0, 6, 9, 5, 0x3DE, 50)

    add_net_stubs_as_obstacles(obs, pcb, 1, cfg)
    add_net_pads_as_obstacles(obs, pcb, 1, cfg)
    add_net_vias_as_obstacles(obs, pcb, 1, cfg)

    assert obs.is_buried_blocked(*coord.to_grid(14.5, 10.0)) is True
    assert obs.is_micro_top_blocked(*coord.to_grid(13.0, 10.0)) is True
    assert obs.is_micro_bot_blocked(*coord.to_grid(13.0, 10.0)) is False
    assert obs.is_buried_blocked(*coord.to_grid(10.0, 10.0)) is True
    assert obs.is_micro_top_blocked(*coord.to_grid(11.0, 10.0)) is True

    obs_fv = GridObstacleMap(len(permuted))
    _add_free_via_positions(obs_fv, pcb, [1], cfg)
    assert obs_fv.is_free_via(*coord.to_grid(10.0, 10.0)) is False
    assert obs_fv.is_free_via(*coord.to_grid(11.0, 10.0)) is False
    assert obs_fv.is_free_via(*coord.to_grid(12.0, 10.0)) is True


def test_hdi_via_endpoints_respect_layer_span():
    """Verify get_net_endpoints, find_connected_groups, and _pad_all_layer_reach honor HDI via spans."""
    from types import SimpleNamespace
    from kicad_parser import Segment, Pad, PCBData, BoardInfo
    from connectivity import find_connected_groups, get_net_endpoints
    from single_ended_routing import _pad_all_layer_reach
    from routing_config import GridRouteConfig

    permuted = ["F.Cu", "In2.Cu", "In7.Cu", "In3.Cu", "In6.Cu", "B.Cu", "In1.Cu", "In4.Cu", "In5.Cu", "In8.Cu"]
    p1 = Pad(global_x=10.0, global_y=10.0, local_x=0.0, local_y=0.0, size_x=0.3, size_y=0.3,
             shape="circle", layers=["F.Cu"], net_id=1, net_name="/H", component_ref="U1", pad_number="1")
    p2 = Pad(global_x=20.0, global_y=10.0, local_x=0.0, local_y=0.0, size_x=0.3, size_y=0.3,
             shape="circle", layers=["F.Cu"], net_id=1, net_name="/H", component_ref="U2", pad_number="1")
    mvia = Via(x=10.0, y=10.0, size=0.25, drill=0.10, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="micro")
    bvia = Via(x=10.25, y=10.25, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=1, via_type="blind")
    tvia = Via(x=20.0, y=10.0, size=0.30, drill=0.15, layers=["F.Cu", "B.Cu"], net_id=1, via_type="through")
    dogbone = Segment(start_x=10.0, start_y=10.0, end_x=10.25, end_y=10.25, width=0.0762, layer="In1.Cu", net_id=1)
    stub_in2 = Segment(start_x=10.25, start_y=10.25, end_x=11.0, end_y=10.25, width=0.08, layer="In2.Cu", net_id=1)
    pcb = PCBData(
        board_info=BoardInfo(layers=list(TEN_COPPER_LAYERS), copper_layers=list(TEN_COPPER_LAYERS)),
        footprints={},
        pads_by_net={1: [p1, p2]},
        segments=[dogbone, stub_in2],
        vias=[mvia, bvia],
        nets={1: SimpleNamespace(name="/H")},
    )
    cfg = GridRouteConfig(layers=permuted, grid_step=0.05, hdi_1n1=True)
    # 1. _pad_all_layer_reach rejects microvia-in-pad, accepts through-via-in-pad
    assert _pad_all_layer_reach(pcb, p1) is False
    pcb.vias.append(tvia)
    assert _pad_all_layer_reach(pcb, p2) is True
    # 2. find_connected_groups does NOT join F.Cu to In2.Cu through an F.Cu-In1.Cu microvia
    seg_f = Segment(start_x=10.0, start_y=10.0, end_x=10.5, end_y=10.0, width=0.08, layer="F.Cu", net_id=1)
    seg_i2 = Segment(start_x=10.0, start_y=10.0, end_x=10.5, end_y=10.0, width=0.08, layer="In2.Cu", net_id=1)
    assert len(find_connected_groups([seg_f, seg_i2], vias=[mvia])) == 2
    # 3. get_net_endpoints never exposes microvia on In2..B.Cu or buried via on F.Cu/B.Cu
    pcb2 = PCBData(
        board_info=BoardInfo(layers=list(TEN_COPPER_LAYERS), copper_layers=list(TEN_COPPER_LAYERS)),
        footprints={},
        pads_by_net={1: [p1, p2]},
        segments=[],
        vias=[mvia],
        nets={1: SimpleNamespace(name="/H")},
    )
    srcs, tgts, err = get_net_endpoints(pcb2, 1, cfg)
    assert err is None
    src_layers = {permuted[s[2]] for s in srcs}
    assert src_layers == {"F.Cu", "In1.Cu"}, f"Microvia leaked onto layers: {src_layers}"
    pcb3 = PCBData(
        board_info=BoardInfo(layers=list(TEN_COPPER_LAYERS), copper_layers=list(TEN_COPPER_LAYERS)),
        footprints={},
        pads_by_net={1: [p1, p2]},
        segments=[dogbone, stub_in2],
        vias=[mvia, bvia],
        nets={1: SimpleNamespace(name="/H")},
    )
    srcs3, _, err3 = get_net_endpoints(pcb3, 1, cfg)
    assert err3 is None
    bvia_layers = {permuted[s[2]] for s in srcs3 if abs(s[3] - 10.25) < 0.01 and abs(s[4] - 10.25) < 0.01}
    assert "F.Cu" not in bvia_layers and "B.Cu" not in bvia_layers, f"Buried via leaked: {bvia_layers}"


def test_hdi_postroute_collision_checks_honor_via_span():
    """Verify _saved_route_colliders, _copper_conflicts, and _seg_foreign_*_dist honor HDI via spans."""
    from types import SimpleNamespace
    from kicad_parser import Segment, Via, PCBData, BoardInfo
    from rip_up_reroute import _saved_route_colliders
    from rip_restore import _copper_conflicts
    from single_ended_routing import _seg_foreign_seg_dist, _seg_foreign_via_dist
    from routing_config import GridRouteConfig

    m_top = Via(x=10.0, y=10.0, size=0.25, drill=0.10, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="micro")
    m_bot = Via(x=10.0, y=10.0, size=0.25, drill=0.10, layers=["In8.Cu", "B.Cu"], net_id=2, via_type="micro")
    buried = Via(x=10.0, y=10.0, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=3, via_type="blind")
    seg_f = Segment(start_x=9.0, start_y=10.0, end_x=11.0, end_y=10.0, width=0.08, layer="F.Cu", net_id=4)
    seg_in2 = Segment(start_x=9.0, start_y=10.0, end_x=11.0, end_y=10.0, width=0.08, layer="In2.Cu", net_id=5)
    pcb = PCBData(
        board_info=BoardInfo(layers=list(TEN_COPPER_LAYERS), copper_layers=list(TEN_COPPER_LAYERS)),
        footprints={},
        pads_by_net={},
        segments=[seg_f, seg_in2],
        vias=[m_top, m_bot, buried],
        nets={i: SimpleNamespace(name=f"/N{i}") for i in range(1, 6)},
    )
    cfg = GridRouteConfig(layers=list(TEN_COPPER_LAYERS), clearance=0.0762, hdi_1n1=True)

    # Disjoint microvias (F.Cu-In1.Cu vs In8.Cu-B.Cu) at same XY do NOT collide
    assert _saved_route_colliders({"new_vias": [m_top]}, pcb, [1, 3, 4], 0.0762) == []
    assert _copper_conflicts(pcb, cfg, {1, 3, 4}, [], [m_top]) is False
    # Shared landing plane In1.Cu between m_top and buried DOES collide
    assert len(_saved_route_colliders({"new_vias": [m_top]}, pcb, [1, 2, 4], 0.0762)) >= 1
    assert _copper_conflicts(pcb, cfg, {1, 2, 4}, [], [m_top]) is True
    # Buried via (In1-In8) does NOT collide with F.Cu segment, DOES collide with In2.Cu segment
    assert _saved_route_colliders({"new_vias": [buried]}, pcb, [1, 2, 3, 5], 0.0762) == []
    assert _copper_conflicts(pcb, cfg, {1, 2, 3, 5}, [], [buried]) is False
    assert len(_saved_route_colliders({"new_vias": [buried]}, pcb, [1, 2, 3, 4], 0.0762)) >= 1
    assert _copper_conflicts(pcb, cfg, {1, 2, 3, 4}, [], [buried]) is True
    # _seg_foreign_seg_dist / _seg_foreign_via_dist: F.Cu segment ignores In8-B.Cu and In1-In8 vias
    pcb_f_only = PCBData(
        board_info=BoardInfo(layers=list(TEN_COPPER_LAYERS), copper_layers=list(TEN_COPPER_LAYERS)),
        footprints={},
        pads_by_net={},
        segments=[],
        vias=[m_bot, buried],
        nets={i: SimpleNamespace(name=f"/N{i}") for i in range(1, 6)},
    )
    assert _seg_foreign_seg_dist(pcb_f_only, 4, 9.0, 10.0, 11.0, 10.0, "F.Cu") > 1e8
    assert _seg_foreign_via_dist(pcb_f_only, 4, 9.0, 10.0, 11.0, 10.0, "F.Cu") > 1e8
    # Same buried via IS visible on In2.Cu
    assert _seg_foreign_seg_dist(pcb_f_only, 5, 9.0, 10.0, 11.0, 10.0, "In2.Cu") < 0.0
    assert _seg_foreign_via_dist(pcb_f_only, 5, 9.0, 10.0, 11.0, 10.0, "In2.Cu") < 0.0
    # Legacy layer=None still sees all vias
    assert _seg_foreign_via_dist(pcb_f_only, 4, 9.0, 10.0, 11.0, 10.0, None) < 0.0


def test_hdi_group_via_terminals_and_inprogress_free_via():
    """Bugs D & E:
    - Case 1 _group_via_terminals must not attach an In1-In8 blind via to an F.Cu segment at same XY.
    - _register_inprogress_via logic must only mark full-stack through-vias as free vias.
    """
    from types import SimpleNamespace
    from kicad_parser import Segment, Via, PCBData, BoardInfo
    from connectivity import get_net_endpoints
    from routing_config import GridRouteConfig

    # Two disconnected groups on net 1:
    # - Group A: F.Cu segment ending at (10.0, 10.0) (same XY as blind In1-In8 via, no microvia!)
    # - Group B: In2.Cu segment starting at (10.0, 10.0) touching the blind In1-In8 via
    # Previously, Group A attached the blind via too, putting (10,10,In2/3/6/7) in BOTH
    # sources and targets so A* returned 0 segments / 0 vias.
    seg_f = Segment(start_x=8.0, start_y=10.0, end_x=10.0, end_y=10.0, width=0.08, layer="F.Cu", net_id=1)
    seg_in2 = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.08, layer="In2.Cu", net_id=1)
    bvia = Via(x=10.0, y=10.0, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=1, via_type="blind")
    pcb = PCBData(
        board_info=BoardInfo(layers=list(TEN_COPPER_LAYERS), copper_layers=list(TEN_COPPER_LAYERS)),
        footprints={},
        pads_by_net={},
        segments=[seg_f, seg_in2],
        vias=[bvia],
        nets={1: SimpleNamespace(name="/BUG_D")},
    )
    cfg = GridRouteConfig(
        layers=list(TEN_COPPER_LAYERS),
        clearance=0.0762,
        grid_step=0.05,
        hdi_1n1=True,
    )
    srcs, tgts, err = get_net_endpoints(pcb, 1, cfg)
    assert err is None, f"Unexpected error: {err}"
    src_set = {(s[0], s[1], s[2]) for s in srcs}
    tgt_set = {(t[0], t[1], t[2]) for t in tgts}
    overlap = src_set & tgt_set
    assert not overlap, f"Blind via leaked across F.Cu/In2.Cu groups: overlap={overlap}"

    # Verify Bug E guard in single_ended_routing.py source logic via the exact predicate
    # plus a quick check of the actual function text so it cannot regress silently.
    import inspect
    import single_ended_routing as ser
    src_text = inspect.getsource(ser)
    idx = src_text.index("def _register_inprogress_via(v):")
    snippet = src_text[idx:idx + 400]
    assert "via_type" in snippet and "F.Cu" in snippet and "B.Cu" in snippet, (
        f"_register_inprogress_via missing through-via span guard:\n{snippet}"
    )


def test_hdi_tap_points_and_through_hole_positions_honor_via_span():
    """Bugs F1 & F2:
    - get_all_segment_tap_points must only expose vias on layers within their physical span.
    - get_same_net_through_hole_positions must exclude micro and blind vias.
    """
    from types import SimpleNamespace
    from kicad_parser import Via, Pad, PCBData, BoardInfo
    from routing_config import GridCoord, GridRouteConfig
    from single_ended_routing import get_all_segment_tap_points
    from obstacle_map import get_same_net_through_hole_positions

    m_bot = Via(x=10.0, y=10.0, size=0.25, drill=0.10, layers=["In8.Cu", "B.Cu"], net_id=1, via_type="micro")
    buried = Via(x=12.0, y=10.0, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=1, via_type="blind")
    thru = Via(x=14.0, y=10.0, size=0.30, drill=0.15, layers=["F.Cu", "B.Cu"], net_id=1, via_type="through")
    th_pad = Pad(
        component_ref="J1", pad_number="1", global_x=16.0, global_y=10.0, local_x=0.0, local_y=0.0,
        size_x=1.0, size_y=1.0, shape="circle", layers=["*.Cu"], net_id=1, net_name="/F2",
        drill=0.5, pad_type="thru_hole",
    )
    layers_subset = ["F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In6.Cu", "In7.Cu", "In8.Cu", "B.Cu"]
    coord = GridCoord(0.05)

    pts = get_all_segment_tap_points([], coord, layers_subset, vias=[m_bot, buried, thru],
                                     copper_layers=list(TEN_COPPER_LAYERS))
    by_xy = {}
    for gx, gy, li, ox, oy in pts:
        by_xy.setdefault((round(ox, 1), round(oy, 1)), set()).add(layers_subset[li])

    assert by_xy[(10.0, 10.0)] == {"In8.Cu", "B.Cu"}, f"micro via span leaked: {by_xy[(10.0, 10.0)]}"
    assert by_xy[(12.0, 10.0)] == {"In1.Cu", "In2.Cu", "In3.Cu", "In6.Cu", "In7.Cu", "In8.Cu"}, (
        f"blind via span leaked: {by_xy[(12.0, 10.0)]}"
    )
    assert by_xy[(14.0, 10.0)] == set(layers_subset), f"through via missing layers: {by_xy[(14.0, 10.0)]}"

    pcb = PCBData(
        board_info=BoardInfo(layers=list(TEN_COPPER_LAYERS), copper_layers=list(TEN_COPPER_LAYERS)),
        footprints={},
        pads_by_net={1: [th_pad]},
        segments=[],
        vias=[m_bot, buried, thru],
        nets={1: SimpleNamespace(name="/F2")},
    )
    cfg = GridRouteConfig(layers=layers_subset, grid_step=0.05, hdi_1n1=True)
    holes = get_same_net_through_hole_positions(pcb, 1, cfg)
    assert coord.to_grid(10.0, 10.0) not in holes, "micro via leaked into through_hole_positions"
    assert coord.to_grid(12.0, 10.0) not in holes, "blind via leaked into through_hole_positions"
    assert coord.to_grid(14.0, 10.0) in holes, "through via missing from through_hole_positions"
    assert coord.to_grid(16.0, 10.0) in holes, "plated TH pad missing from through_hole_positions"


def test_hdi_plane_obstacle_builder_blind_via_reaches_inner_planes():
    """Verify _smd_pad_reaches_layer expands blind (In1.Cu, In8.Cu) via spans to In4/In5."""
    from types import SimpleNamespace
    from kicad_parser import Pad, Segment, Via, PCBData, BoardInfo
    from plane_obstacle_builder import _smd_pad_reaches_layer

    pad = Pad(
        component_ref="U1", pad_number="A1", global_x=10.0, global_y=10.0, local_x=0.0, local_y=0.0,
        size_x=0.25, size_y=0.25, shape="circle", layers=["F.Cu"], net_id=1, net_name="+VDD_SOC",
        drill=0.0, pad_type="smd",
    )
    mvia = Via(x=10.0, y=10.0, size=0.25, drill=0.10, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="micro")
    seg_in1 = Segment(start_x=10.0, start_y=10.0, end_x=10.25, end_y=10.25, width=0.08, layer="In1.Cu", net_id=1)
    bvia = Via(x=10.25, y=10.25, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=1, via_type="blind")
    pcb = PCBData(
        board_info=BoardInfo(layers=list(TEN_COPPER_LAYERS), copper_layers=list(TEN_COPPER_LAYERS)),
        footprints={},
        pads_by_net={1: [pad]},
        segments=[seg_in1],
        vias=[mvia, bvia],
        nets={1: SimpleNamespace(name="+VDD_SOC")},
    )
    assert _smd_pad_reaches_layer(pad, "In4.Cu", 1, pcb) is True, "blind via did not reach In4.Cu"
    assert _smd_pad_reaches_layer(pad, "In5.Cu", 1, pcb) is True, "blind via did not reach In5.Cu"
    assert _smd_pad_reaches_layer(pad, "B.Cu", 1, pcb) is False, "blind via leaked to B.Cu"


def main() -> int:
    tests = [
        test_via_parser_writer_roundtrip,
        test_via_parser_writer_roundtrip_kicad10_named_nets,
        test_check_drc_hdi_isolation,
        test_check_drc_hdi_true_collisions,
        test_rust_grid_obstacle_map_hdi_span_isolation_and_no_static_leak,
        test_rust_grid_obstacle_map_hdi_subset_sentinels,
        test_raw_list_obstacle_updates_sync_hdi_maps,
        test_permuted_stack_via_span_and_net_obstacle_sync,
        test_hdi_via_endpoints_respect_layer_span,
        test_hdi_postroute_collision_checks_honor_via_span,
        test_hdi_group_via_terminals_and_inprogress_free_via,
        test_hdi_tap_points_and_through_hole_positions_honor_via_span,
        test_hdi_plane_obstacle_builder_blind_via_reaches_inner_planes,
        test_e2e_hdi_full_10l_micro_and_buried,
        test_e2e_hdi_subset_inner_layers_buried_only,
        test_e2e_legacy_default_without_hdi_flag,
    ]
    passed = 0
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as exc:
            print(f"  FAIL  {fn.__name__}: {exc}")
            failed += 1
    print(f"\n{passed}/{len(tests)} tests passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
