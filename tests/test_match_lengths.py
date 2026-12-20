"""Synthetic pcbnew unit tests for py_router/match_lengths.py.

Run with:
    $KICAD_PY -m pytest tools/KiCadRoutingTools/tests/test_match_lengths.py
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pcbnew
import pytest

PY_ROUTER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "py_router"))
if PY_ROUTER_DIR not in sys.path:
    sys.path.insert(0, PY_ROUTER_DIR)

import match_lengths as ml

MM = pcbnew.FromMM
TO_MM = pcbnew.ToMM


def _add_net(board: pcbnew.BOARD, name: str) -> pcbnew.NETINFO_ITEM:
    existing = board.FindNet(name)
    if existing is not None:
        return existing
    net = pcbnew.NETINFO_ITEM(board, name, board.GetNetCount() + 1)
    board.Add(net)
    return board.FindNet(name)


def _add_board_outline(board: pcbnew.BOARD, x1: float, y1: float, x2: float, y2: float) -> None:
    rect = pcbnew.PCB_SHAPE(board)
    rect.SetShape(pcbnew.SHAPE_T_RECT)
    rect.SetLayer(board.GetLayerID("Edge.Cuts"))
    rect.SetStart(pcbnew.VECTOR2I(MM(x1), MM(y1)))
    rect.SetEnd(pcbnew.VECTOR2I(MM(x2), MM(y2)))
    board.Add(rect)


def _add_track(
    board: pcbnew.BOARD,
    net_name: str,
    layer_name: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width_mm: float = 0.12,
) -> pcbnew.PCB_TRACK:
    net = _add_net(board, net_name)
    tr = pcbnew.PCB_TRACK(board)
    tr.SetNet(net)
    tr.SetLayer(board.GetLayerID(layer_name))
    tr.SetWidth(MM(width_mm))
    tr.SetStart(pcbnew.VECTOR2I(MM(x1), MM(y1)))
    tr.SetEnd(pcbnew.VECTOR2I(MM(x2), MM(y2)))
    board.Add(tr)
    return tr


def _add_via(
    board: pcbnew.BOARD,
    net_name: str,
    x: float,
    y: float,
    dia_mm: float = 0.40,
    drill_mm: float = 0.20,
    top_layer: str = "F.Cu",
    bot_layer: str = "B.Cu",
) -> pcbnew.PCB_VIA:
    net = _add_net(board, net_name)
    v = pcbnew.PCB_VIA(board)
    v.SetNet(net)
    v.SetPosition(pcbnew.VECTOR2I(MM(x), MM(y)))
    v.SetWidth(MM(dia_mm))
    v.SetDrill(MM(drill_mm))
    v.SetLayerPair(board.GetLayerID(top_layer), board.GetLayerID(bot_layer))
    board.Add(v)
    return v


def _add_zone(
    board: pcbnew.BOARD,
    net_name: str,
    layer_name: str,
    pts: list[tuple[float, float]],
    fill: bool = True,
) -> pcbnew.ZONE:
    net = _add_net(board, net_name)
    z = pcbnew.ZONE(board)
    z.SetNet(net)
    z.SetLayer(board.GetLayerID(layer_name))
    ol = z.Outline()
    ol.NewOutline()
    for x, y in pts:
        ol.Append(MM(x), MM(y))
    board.Add(z)
    if fill:
        pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    return z


def _net_total_len_mm(board: pcbnew.BOARD, net_name: str) -> float:
    tot = 0.0
    for item in board.GetTracks():
        if isinstance(item, pcbnew.PCB_VIA):
            continue
        if isinstance(item, pcbnew.PCB_TRACK) and item.GetNetname() == net_name:
            tot += TO_MM(item.GetLength())
    return tot


def _net_y_extents(board: pcbnew.BOARD, net_name: str) -> tuple[float, float]:
    ys = []
    for item in board.GetTracks():
        if isinstance(item, pcbnew.PCB_VIA):
            continue
        if isinstance(item, pcbnew.PCB_TRACK) and item.GetNetname() == net_name:
            ys.append(TO_MM(item.GetStart().y))
            ys.append(TO_MM(item.GetEnd().y))
    return min(ys), max(ys)


def test_trombone_straight_segment_and_accuracy():
    b = pcbnew.BOARD()
    b.SetCopperLayerCount(4)
    _add_board_outline(b, 0.0, 0.0, 30.0, 20.0)
    _add_track(b, "SIG_A", "F.Cu", 5.0, 10.0, 20.0, 10.0, width_mm=0.10)

    before = _net_total_len_mm(b, "SIG_A")
    assert math.isclose(before, 15.0, abs_tol=1e-3)

    spec = {"targets": [{"net": "SIG_A", "add_mm": 1.50}], "clr_mm": 0.082}
    summary = ml.match_lengths_board(b, spec=spec, verbose=False)

    after = _net_total_len_mm(b, "SIG_A")
    gain = after - before
    assert summary["matched_count"] == 1
    assert abs(gain - 1.50) <= 0.18, f"expected ~+1.50 mm gain, got +{gain:.3f} mm"
    assert math.isclose(summary["results"][0]["added_mm"], gain, abs_tol=0.02)


def test_obstacle_avoidance_flips_side_and_blocks_when_boxed():
    # Obstacle on +Y side forces trombone onto -Y side
    b = pcbnew.BOARD()
    b.SetCopperLayerCount(4)
    _add_board_outline(b, 0.0, 0.0, 30.0, 20.0)
    _add_track(b, "SIG_T", "F.Cu", 5.0, 10.0, 20.0, 10.0, width_mm=0.10)
    # Parallel blocker track on +Y side (y = 10.25)
    _add_track(b, "BLOCK_POS", "F.Cu", 4.0, 10.25, 21.0, 10.25, width_mm=0.12)

    spec = {"targets": [{"net": "SIG_T", "add_mm": 1.00}], "clr_mm": 0.082}
    summary = ml.match_lengths_board(b, spec=spec, verbose=False)
    assert summary["results"][0]["added_mm"] >= 0.85

    ymin, ymax = _net_y_extents(b, "SIG_T")
    assert ymax <= 10.001, f"trombone crossed into +Y obstacle: ymax={ymax}"
    assert ymin < 9.90, f"expected trombone to bulge into -Y side: ymin={ymin}"

    # Now box BOTH sides tightly -> matcher must refuse and leave track untouched
    b2 = pcbnew.BOARD()
    b2.SetCopperLayerCount(4)
    _add_board_outline(b2, 0.0, 0.0, 30.0, 20.0)
    _add_track(b2, "SIG_BOXED", "F.Cu", 5.0, 10.0, 20.0, 10.0, width_mm=0.10)
    _add_track(b2, "BLK_TOP", "F.Cu", 4.0, 10.22, 21.0, 10.22, width_mm=0.12)
    _add_track(b2, "BLK_BOT", "F.Cu", 4.0, 9.78, 21.0, 9.78, width_mm=0.12)

    summary2 = ml.match_lengths_board(
        b2, spec={"targets": [{"net": "SIG_BOXED", "add_mm": 1.00}], "clr_mm": 0.082}, verbose=False
    )
    assert summary2["results"][0]["added_mm"] == 0.0
    assert math.isclose(_net_total_len_mm(b2, "SIG_BOXED"), 15.0, abs_tol=1e-3)


def test_protect_power_zones_avoids_foreign_pour():
    b = pcbnew.BOARD()
    b.SetCopperLayerCount(4)
    _add_board_outline(b, 0.0, 0.0, 30.0, 20.0)
    _add_track(b, "SIG_Z", "F.Cu", 5.0, 10.0, 20.0, 10.0, width_mm=0.10)
    # Protected power zone covering the +Y side right above SIG_Z
    _add_zone(b, "SW2_LX", "F.Cu", [(4.0, 10.22), (21.0, 10.22), (21.0, 16.0), (4.0, 16.0)], fill=True)

    plan = {
        "current": {"nets": [{"net": "SW2_LX", "amps": 4.0}]},
        "skew_groups": {
            "hs": [
                {"type": "pair", "name": "TEST_PR", "p": "SIG_REF", "n": "SIG_Z", "max_skew_mm": 0.15}
            ]
        },
    }
    _add_track(b, "SIG_REF", "F.Cu", 5.0, 3.0, 21.2, 3.0, width_mm=0.10)  # 16.2 mm vs 15.0 mm

    summary = ml.match_lengths_board(
        b, plan=plan, stage="hs", clr_mm=0.082, protect_power_zones=True, verbose=False
    )
    assert summary["matched_count"] == 1
    assert summary["results"][0]["added_mm"] >= 1.0
    ymin, ymax = _net_y_extents(b, "SIG_Z")
    assert ymax <= 10.001, f"serpentine entered protected SW2_LX zone on +Y: ymax={ymax}"
    assert ymin < 9.90


def test_plan_skew_groups_e2e_pair_and_match_group():
    b = pcbnew.BOARD()
    b.SetCopperLayerCount(4)
    _add_board_outline(b, 0.0, 0.0, 40.0, 30.0)

    # e2e_pair: P = P1 (5mm) + P2 (10mm) = 15mm; N = N1 (4mm) + N2 (9.5mm) = 13.5mm -> needs +1.5mm on N2
    _add_track(b, "P1", "F.Cu", 2.0, 4.0, 7.0, 4.0)
    _add_track(b, "P2", "F.Cu", 10.0, 4.0, 20.0, 4.0)
    _add_track(b, "N1", "F.Cu", 2.0, 8.0, 6.0, 8.0)
    _add_track(b, "N2", "F.Cu", 10.0, 8.0, 19.5, 8.0)

    # match_group: CLK = 16mm, D0 = 14mm (needs +2mm), D1 = 15.5mm (within tol 1.0mm -> skipped)
    _add_track(b, "CLK", "B.Cu", 5.0, 14.0, 21.0, 14.0)
    _add_track(b, "D0", "B.Cu", 5.0, 19.0, 19.0, 19.0)
    _add_track(b, "D1", "B.Cu", 5.0, 24.0, 20.5, 24.0)

    plan = {
        "skew_groups": {
            "ddr": [
                {
                    "type": "e2e_pair",
                    "name": "PCIE_TX0",
                    "p_nets": ["P1", "P2"],
                    "n_nets": ["N1", "N2"],
                    "max_skew_mm": 0.15,
                },
                {
                    "type": "match_group",
                    "name": "BYTE0",
                    "ref_net": "CLK",
                    "nets": ["D0", "D1"],
                    "max_skew_mm": 1.0,
                },
            ],
            "other_stage": [
                {"type": "pair", "name": "IGNORED", "p": "CLK", "n": "D1", "max_skew_mm": 0.01}
            ],
        }
    }

    summary = ml.match_lengths_board(b, plan=plan, stage="ddr", clr_mm=0.082, verbose=False)
    assert summary["matched_count"] == 2  # PCIE_TX0 and D0 (D1 within tol, other_stage filtered out)

    lp = _net_total_len_mm(b, "P1") + _net_total_len_mm(b, "P2")
    ln = _net_total_len_mm(b, "N1") + _net_total_len_mm(b, "N2")
    assert abs(lp - ln) <= 0.18, f"e2e_pair skew still too large: lp={lp:.3f}, ln={ln:.3f}"

    lclk = _net_total_len_mm(b, "CLK")
    ld0 = _net_total_len_mm(b, "D0")
    assert abs(lclk - ld0) <= 0.25, f"match_group D0 skew still too large: lclk={lclk:.3f}, ld0={ld0:.3f}"


def test_cli_inplace_and_out_file(tmp_path):
    in_pcb = str(tmp_path / "board.kicad_pcb")
    spec_path = str(tmp_path / "spec.json")
    json_out = str(tmp_path / "report.json")

    b = pcbnew.BOARD()
    b.SetCopperLayerCount(4)
    _add_board_outline(b, 0.0, 0.0, 30.0, 20.0)
    _add_track(b, "DP_P", "F.Cu", 5.0, 6.0, 21.0, 6.0)
    _add_track(b, "DP_N", "F.Cu", 5.0, 12.0, 19.8, 12.0)
    b.Save(in_pcb)

    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump({"pairs": [{"p": "DP_P", "n": "DP_N", "tol_mm": 0.15}]}, f)

    script = os.path.join(PY_ROUTER_DIR, "match_lengths.py")
    # Test in-place (in_pcb == out_pcb)
    proc = subprocess.run(
        [sys.executable, script, in_pcb, in_pcb, "--spec", spec_path, "--json", json_out],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    with open(json_out, "r", encoding="utf-8") as f:
        rep = json.load(f)
    assert rep["matched_count"] == 1
    assert rep["results"][0]["added_mm"] >= 1.0


def _add_arc(
    board: pcbnew.BOARD,
    net_name: str,
    layer_name: str,
    x1: float,
    y1: float,
    xm: float,
    ym: float,
    x2: float,
    y2: float,
    width_mm: float = 0.12,
) -> pcbnew.PCB_ARC:
    net = _add_net(board, net_name)
    arc = pcbnew.PCB_ARC(board)
    arc.SetNet(net)
    arc.SetLayer(board.GetLayerID(layer_name))
    arc.SetWidth(MM(width_mm))
    arc.SetStart(pcbnew.VECTOR2I(MM(x1), MM(y1)))
    arc.SetMid(pcbnew.VECTOR2I(MM(xm), MM(ym)))
    arc.SetEnd(pcbnew.VECTOR2I(MM(x2), MM(y2)))
    board.Add(arc)
    return arc


def test_arc_obstacle_avoidance():
    b = pcbnew.BOARD()
    b.SetCopperLayerCount(4)
    _add_board_outline(b, 0.0, 0.0, 30.0, 20.0)
    _add_track(b, "SIG_ARC", "F.Cu", 5.0, 10.0, 20.0, 10.0, width_mm=0.10)
    # Curved foreign PCB_ARC whose straight start-end chord sits far away at y=11.5,
    # but whose midpoint bows down to y=10.22 right above SIG_ARC's +Y side.
    _add_arc(b, "BLK_ARC", "F.Cu", 6.0, 11.5, 12.5, 10.22, 19.0, 11.5, width_mm=0.12)

    spec = {"targets": [{"net": "SIG_ARC", "add_mm": 1.00}], "clr_mm": 0.082}
    summary = ml.match_lengths_board(b, spec=spec, verbose=False)
    assert summary["results"][0]["added_mm"] >= 0.85

    ymin, ymax = _net_y_extents(b, "SIG_ARC")
    assert ymax <= 10.001, f"serpentine collided with curved PCB_ARC on +Y: ymax={ymax}"
    assert ymin < 9.90, f"expected serpentine to flip onto -Y side: ymin={ymin}"


def test_same_net_non_adjacent_segment_avoidance():
    b = pcbnew.BOARD()
    b.SetCopperLayerCount(4)
    _add_board_outline(b, 0.0, 0.0, 30.0, 20.0)
    # Main target leg (15 mm) + adjacent feeder leg (shares (5, 10))
    _add_track(b, "SIG_SN", "F.Cu", 2.0, 10.0, 5.0, 10.0, width_mm=0.10)
    _add_track(b, "SIG_SN", "F.Cu", 5.0, 10.0, 20.0, 10.0, width_mm=0.10)
    # Non-adjacent parallel same-net leg at y=10.25 (shorter, so 15 mm leg is chosen)
    _add_track(b, "SIG_SN", "F.Cu", 5.5, 10.25, 19.5, 10.25, width_mm=0.10)

    spec = {"targets": [{"net": "SIG_SN", "add_mm": 1.00}], "clr_mm": 0.082}
    summary = ml.match_lengths_board(b, spec=spec, verbose=False)
    assert summary["results"][0]["added_mm"] >= 0.85

    # Inspect all segments of SIG_SN that are NOT the parallel leg at y=10.25
    non_parallel_ys = []
    for item in b.GetTracks():
        if isinstance(item, pcbnew.PCB_VIA):
            continue
        if isinstance(item, pcbnew.PCB_TRACK) and item.GetNetname() == "SIG_SN":
            y1 = TO_MM(item.GetStart().y)
            y2 = TO_MM(item.GetEnd().y)
            if math.isclose(y1, 10.25, abs_tol=1e-3) and math.isclose(y2, 10.25, abs_tol=1e-3):
                continue
            non_parallel_ys.extend([y1, y2])
    assert max(non_parallel_ys) <= 10.001, (
        f"serpentine encroached on non-adjacent same-net leg at y=10.25: max_y={max(non_parallel_ys)}"
    )
    assert min(non_parallel_ys) < 9.90, (
        f"expected serpentine to flip onto -Y side: min_y={min(non_parallel_ys)}"
    )
