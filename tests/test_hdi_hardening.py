#!/usr/bin/env python3
"""Unit tests for HDI & staged-routing hardening in KiCadRoutingTools.

Covers:
1. Zone-aware power-pour protection (`add_power_zone_keepout_obstacles`,
   `resolve_power_zone_patterns`, `count_matching_power_zones`).
2. Concentric HDI microvia snapping (`snap_concentric_hdi_microvias`).
3. Safer defaults for staged & HDI routing (`route._resolve_rip_preexisting`,
   `route_diff._resolve_diff_enable_layer_switch`, `GridRouteConfig.hdi_1n1` default).
4. `hdi_bga_fanout.py` `--bus-layer-map` parsing & layer preference ordering,
   and `sync_sibling_kicad_pro(..., clamp_netclass_clearances=False)` verbatim copy.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (
    ROOT,
    os.path.join(ROOT, "py_router"),
    os.path.join(ROOT, "py_tools"),
    os.path.join(ROOT, "rust_router"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kicad_parser import BoardInfo, PCBData, Pad, Segment, Via, Zone
from routing_config import GridCoord, GridRouteConfig
from obstacle_map import (
    add_power_zone_keepout_obstacles,
    add_segments_list_as_obstacles,
    add_vias_list_as_obstacles,
    build_base_obstacle_map,
    count_matching_power_zones,
    populate_hdi_via_maps,
    remove_segments_list_from_obstacles,
    remove_vias_list_from_obstacles,
    resolve_power_zone_patterns,
)
from grid_router import GridObstacleMap
from hdi_snap import snap_concentric_hdi_microvias
import diff_pair_routing as diff_routing_mod
import route as route_mod
import route_diff as route_diff_mod
import hdi_bga_fanout as hdi_fanout


TEN_LAYERS = [
    "F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu",
    "In5.Cu", "In6.Cu", "In7.Cu", "In8.Cu", "B.Cu",
]


def _make_pcb_with_zone(
    zone_net_id: int = 10,
    zone_net_name: str = "+3V3",
    zone_layer: str = "In4.Cu",
    segments=None,
    pads_by_net=None,
) -> PCBData:
    board_info = BoardInfo(
        layers={0: "F.Cu", 1: "In4.Cu", 2: "B.Cu"},
        board_bounds=(0.0, 0.0, 20.0, 20.0),
        copper_layers=["F.Cu", "In4.Cu", "B.Cu"],
    )
    zone = Zone(
        net_id=zone_net_id,
        net_name=zone_net_name,
        layer=zone_layer,
        polygon=[(5.0, 5.0), (15.0, 5.0), (15.0, 15.0), (5.0, 15.0)],
    )
    pcb = PCBData(
        board_info=board_info,
        nets={},
        footprints={},
        vias=[],
        zones=[zone],
        segments=list(segments or []),
        pads_by_net=dict(pads_by_net or {}),
    )
    return pcb


# ---------------------------------------------------------------------------
# 1. Zone-aware power-pour protection
# ---------------------------------------------------------------------------

def test_power_zone_keepout_blocks_tracks_not_vias():
    pcb = _make_pcb_with_zone(zone_net_id=10, zone_net_name="+3V3", zone_layer="In4.Cu")
    cfg = GridRouteConfig(
        layers=["F.Cu", "In4.Cu", "B.Cu"],
        grid_step=0.1,
        track_width=0.1,
        clearance=0.1,
        protect_power_zones=["+3V*"],
        protect_power_zones_margin=0.07,
    )
    obs = GridObstacleMap(len(cfg.layers))
    matched = add_power_zone_keepout_obstacles(obs, pcb, cfg)
    assert matched == 1

    coord = GridCoord(cfg.grid_step)
    gx_in, gy_in = coord.to_grid(10.0, 10.0)
    gx_out, gy_out = coord.to_grid(1.0, 1.0)

    # Track blocked on In4.Cu (layer idx 1), NOT on F.Cu (0) or B.Cu (2)
    assert obs.is_blocked(gx_in, gy_in, 1) is True
    assert obs.is_blocked(gx_in, gy_in, 0) is False
    assert obs.is_blocked(gx_in, gy_in, 2) is False
    assert obs.is_blocked(gx_out, gy_out, 1) is False

    # Vias MUST NOT be blocked by track-only power zone keepout
    assert obs.is_via_blocked(gx_in, gy_in) is False


def test_power_zone_keepout_carves_out_preexisting_segments_and_pads():
    stub_seg = Segment(
        start_x=8.0, start_y=10.0, end_x=9.0, end_y=10.0,
        width=0.1, layer="In4.Cu", net_id=42,
    )
    pad_inside = Pad(
        component_ref="J1", pad_number="1",
        global_x=12.0, global_y=10.0,
        local_x=0.0, local_y=0.0,
        size_x=0.4, size_y=0.4,
        shape="circle", layers=["*.Cu"], net_id=43, net_name="SIG_A",
    )
    pcb = _make_pcb_with_zone(
        zone_net_id=10, zone_net_name="+3V3", zone_layer="In4.Cu",
        segments=[stub_seg],
        pads_by_net={43: [pad_inside]},
    )
    cfg = GridRouteConfig(
        layers=["F.Cu", "In4.Cu", "B.Cu"],
        grid_step=0.1,
        track_width=0.1,
        clearance=0.1,
        protect_power_zones=["+3V3"],
        protect_power_zones_margin=0.07,
    )
    obs = GridObstacleMap(len(cfg.layers))
    matched = add_power_zone_keepout_obstacles(obs, pcb, cfg)
    assert matched == 1

    coord = GridCoord(cfg.grid_step)
    # Cells on the pre-existing segment and pad MUST be unblocked (not caged)
    gx_seg, gy_seg = coord.to_grid(8.5, 10.0)
    gx_pad, gy_pad = coord.to_grid(12.0, 10.0)
    assert obs.is_blocked(gx_seg, gy_seg, 1) is False
    assert obs.is_blocked(gx_pad, gy_pad, 1) is False

    # Cells far from segment/pad but still inside the zone MUST remain blocked
    gx_far, gy_far = coord.to_grid(10.0, 13.0)
    assert obs.is_blocked(gx_far, gy_far, 1) is True


def test_power_zone_keepout_respects_exclude_net_ids_and_empty_noop():
    pcb = _make_pcb_with_zone(zone_net_id=10, zone_net_name="+3V3", zone_layer="In4.Cu")
    cfg = GridRouteConfig(
        layers=["F.Cu", "In4.Cu", "B.Cu"],
        grid_step=0.1,
        track_width=0.1,
        clearance=0.1,
        protect_power_zones=["+3V3"],
    )
    coord = GridCoord(cfg.grid_step)
    gx_in, gy_in = coord.to_grid(10.0, 10.0)

    # Excluded net_id -> zone NOT blocked
    obs_exc = GridObstacleMap(len(cfg.layers))
    matched_exc = add_power_zone_keepout_obstacles(obs_exc, pcb, cfg, exclude_net_ids={10})
    assert matched_exc == 0
    assert obs_exc.is_blocked(gx_in, gy_in, 1) is False

    # build_base_obstacle_map passes nets_to_route as exclude_net_ids
    base_exc = build_base_obstacle_map(pcb, cfg, nets_to_route=[10])
    assert base_exc.is_blocked(gx_in, gy_in, 1) is False

    base_inc = build_base_obstacle_map(pcb, cfg, nets_to_route=[99])
    assert base_inc.is_blocked(gx_in, gy_in, 1) is True
    assert base_inc.is_via_blocked(gx_in, gy_in) is False

    # Empty protect_power_zones -> complete no-op
    cfg_empty = GridRouteConfig(
        layers=["F.Cu", "In4.Cu", "B.Cu"],
        grid_step=0.1,
        protect_power_zones=[],
    )
    obs_empty = GridObstacleMap(len(cfg_empty.layers))
    assert add_power_zone_keepout_obstacles(obs_empty, pcb, cfg_empty) == 0
    assert obs_empty.is_blocked(gx_in, gy_in, 1) is False
    assert count_matching_power_zones(pcb, []) == 0


def test_resolve_power_zone_patterns_dict_list_and_missing():
    with tempfile.TemporaryDirectory() as td:
        # Dict form of current.nets
        p_dict = os.path.join(td, "plan_dict.json")
        with open(p_dict, "w", encoding="utf-8") as f:
            json.dump({"current": {"nets": {"+3V3": {"amps": 2.0}, "+1V8": {"amps": 1.0}}}}, f)
        pats = resolve_power_zone_patterns(["+5V", "+3V3"], p_dict)
        assert pats == ["+5V", "+3V3", "+1V8"]

        # List-of-strings form
        p_list = os.path.join(td, "plan_list.json")
        with open(p_list, "w", encoding="utf-8") as f:
            json.dump({"current": {"nets": ["+1V2", "+3V3"]}}, f)
        assert resolve_power_zone_patterns(None, p_list) == ["+1V2", "+3V3"]

        # List-of-dicts form
        p_dicts = os.path.join(td, "plan_dicts.json")
        with open(p_dicts, "w", encoding="utf-8") as f:
            json.dump({"current": {"nets": [{"name": "VDD_CORE"}, {"net": "VDD_IO"}]}}, f)
        assert resolve_power_zone_patterns(None, p_dicts) == ["VDD_CORE", "VDD_IO"]

        # Missing file raises FileNotFoundError
        raised = False
        try:
            resolve_power_zone_patterns(None, os.path.join(td, "does_not_exist.json"))
        except FileNotFoundError:
            raised = True
        assert raised, "Expected FileNotFoundError for missing plan.json"


# ---------------------------------------------------------------------------
# 2. Concentric HDI microvia snapping
# ---------------------------------------------------------------------------

def test_snap_concentric_hdi_microvias():
    # Buried core vias on net 1 at distinct sites (avoiding double-sided stack at same XY)
    bv_top_site = Via(x=10.0, y=20.0, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=1, via_type="blind")
    bv_bot_site = Via(x=15.0, y=20.0, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=1, via_type="blind")
    bv_exact_site = Via(x=20.0, y=20.0, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=1, via_type="blind")
    # Off-center top microvia on net 1 at +0.025 mm (within tol_mm=0.06)
    mv_snap = Via(x=10.025, y=20.0, size=0.25, drill=0.10, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="micro")
    # Bottom microvia on net 1 at (15.0, 20.03) -> should also snap to bv_bot_site
    mv_bot = Via(x=15.0, y=20.03, size=0.25, drill=0.10, layers=["In8.Cu", "B.Cu"], net_id=1, via_type="micro")
    # Different-net microvia at +0.02 mm from bv_exact_site -> MUST NOT snap (wrong net)
    mv_other_net = Via(x=20.02, y=20.0, size=0.25, drill=0.10, layers=["F.Cu", "In1.Cu"], net_id=2, via_type="micro")
    # Far same-net staggered microvia at +0.35 mm (> tol_mm=0.06) -> MUST NOT snap
    mv_far = Via(x=10.35, y=20.0, size=0.25, drill=0.10, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="micro")
    # Already concentric same-net microvia (<= 0.001 mm) -> untouched
    mv_exact = Via(x=20.0, y=20.0, size=0.25, drill=0.10, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="micro")

    # Segments attached to mv_snap on F.Cu and mv_bot on B.Cu
    seg_top = Segment(start_x=9.0, start_y=20.0, end_x=10.025, end_y=20.0, width=0.08, layer="F.Cu", net_id=1)
    seg_bot = Segment(start_x=15.0, start_y=20.03, end_x=16.0, end_y=20.03, width=0.08, layer="B.Cu", net_id=1)
    # Segment on inner layer In2.Cu passing near (10.025, 20.0) -> not in microvia span, untouched
    seg_inner = Segment(start_x=10.025, start_y=20.0, end_x=12.0, end_y=20.0, width=0.08, layer="In2.Cu", net_id=1)
    # Segment on different net -> untouched
    seg_other = Segment(start_x=20.02, start_y=20.0, end_x=21.0, end_y=20.0, width=0.08, layer="F.Cu", net_id=2)

    vias = [bv_top_site, bv_bot_site, bv_exact_site, mv_snap, mv_bot, mv_other_net, mv_far, mv_exact]
    segs = [seg_top, seg_bot, seg_inner, seg_other]
    stats = snap_concentric_hdi_microvias(vias, segs, TEN_LAYERS, tol_mm=0.06, seg_tol_mm=0.005)

    assert stats == {"snapped_vias": 2, "moved_endpoints": 2}
    assert math.isclose(mv_snap.x, 10.0) and math.isclose(mv_snap.y, 20.0)
    assert math.isclose(mv_bot.x, 15.0) and math.isclose(mv_bot.y, 20.0)
    assert math.isclose(seg_top.end_x, 10.0) and math.isclose(seg_top.end_y, 20.0)
    assert math.isclose(seg_bot.start_x, 15.0) and math.isclose(seg_bot.start_y, 20.0)

    # Untouched vias & segments
    assert math.isclose(mv_other_net.x, 20.02)
    assert math.isclose(mv_far.x, 10.35)
    assert math.isclose(seg_inner.start_x, 10.025)
    assert math.isclose(seg_other.start_x, 20.02)


def test_snap_concentric_hdi_microvias_diagonal_and_guards():
    # 1. Default tol_mm=0.08 catches 0.05*sqrt(2) = 0.0707 mm diagonal grid-step offset
    bv_diag = Via(x=10.0, y=10.0, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=1, via_type="blind")
    mv_diag = Via(x=10.05, y=10.05, size=0.25, drill=0.10, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="micro")
    seg_diag = Segment(start_x=9.0, start_y=10.05, end_x=10.05, end_y=10.05, width=0.08, layer="F.Cu", net_id=1)

    # 2. Double-sided-stack guard: opposite-side microvia already at (20.0, 10.0) refuses snap
    bv_stack = Via(x=20.0, y=10.0, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=2, via_type="blind")
    mv_top_existing = Via(x=20.0, y=10.0, size=0.25, drill=0.10, layers=["F.Cu", "In1.Cu"], net_id=2, via_type="micro")
    mv_bot_blocked = Via(x=20.03, y=10.0, size=0.25, drill=0.10, layers=["In8.Cu", "B.Cu"], net_id=2, via_type="micro")

    # 3. Foreign-via copper clash guard: foreign top microvia within 0.5*(0.25+0.25)+0.0762 = 0.3262 mm
    bv_clash = Via(x=30.0, y=10.0, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=3, via_type="blind")
    mv_clash = Via(x=30.05, y=10.0, size=0.25, drill=0.10, layers=["F.Cu", "In1.Cu"], net_id=3, via_type="micro")
    mv_foreign = Via(x=29.75, y=10.0, size=0.25, drill=0.10, layers=["F.Cu", "In1.Cu"], net_id=99, via_type="micro")

    vias = [bv_diag, mv_diag, bv_stack, mv_top_existing, mv_bot_blocked, bv_clash, mv_clash, mv_foreign]
    stats = snap_concentric_hdi_microvias(vias, [seg_diag], TEN_LAYERS)

    assert stats == {"snapped_vias": 1, "moved_endpoints": 1}
    assert math.isclose(mv_diag.x, 10.0) and math.isclose(mv_diag.y, 10.0)
    assert math.isclose(seg_diag.end_x, 10.0) and math.isclose(seg_diag.end_y, 10.0)
    # Double-sided stack refused
    assert math.isclose(mv_bot_blocked.x, 20.03)
    # Foreign-via copper clash refused
    assert math.isclose(mv_clash.x, 30.05)


def test_subset_layer_10l_hdi_diff_pair_and_obstacle_map():
    subset_layers = ["In2.Cu", "In3.Cu", "In6.Cu", "In7.Cu"]
    cfg = GridRouteConfig(
        layers=subset_layers,
        board_copper_layers=list(TEN_LAYERS),
        hdi_1n1=True,
        grid_step=0.1,
        track_width=0.1,
        clearance=0.1,
        via_size=0.30,
        via_drill=0.15,
        microvia_size=0.25,
        microvia_drill=0.10,
    )
    board_info = BoardInfo(
        layers={i: name for i, name in enumerate(TEN_LAYERS)},
        board_bounds=(0.0, 0.0, 20.0, 20.0),
        copper_layers=list(TEN_LAYERS),
    )
    pcb = PCBData(
        board_info=board_info,
        nets={},
        footprints={},
        vias=[],
        zones=[],
        segments=[],
        pads_by_net={},
    )

    # 1. _float_path_to_geometry must emit In1.Cu-In8.Cu buried vias (NOT In2-In3 microvia or F.Cu-B.Cu through-via)
    float_path = [(2.0, 5.0, 0), (5.0, 5.0, 0), (5.0, 5.0, 1), (8.0, 5.0, 1), (8.0, 5.0, 3), (11.0, 5.0, 3)]
    for pass_pcb in (pcb, None):
        _, vias, _ = diff_routing_mod._float_path_to_geometry(
            float_path, 7, None, None, 1, (1, 0), (-1, 0), 0.0, 0.0,
            cfg, subset_layers, omit_connectors=True, pcb_data=pass_pcb,
        )
        assert len(vias) == 2
        for v in vias:
            assert v.via_type == "blind", f"Expected buried blind via, got {v.via_type} ({v.layers})"
            assert v.layers == ["In1.Cu", "In8.Cu"], f"Expected ['In1.Cu', 'In8.Cu'], got {v.layers}"

    # 2. Obstacle map dynamic add/remove with subset layers on 10L board
    obs = GridObstacleMap(len(subset_layers))
    coord = GridCoord(cfg.grid_step)
    populate_hdi_via_maps(obs, pcb, cfg, coord)
    assert getattr(obs, "hdi_enabled", False) is True

    buried_via = Via(x=5.0, y=5.0, size=0.30, drill=0.15, layers=["In1.Cu", "In8.Cu"], net_id=7, via_type="blind")
    gx_v, gy_v = coord.to_grid(5.0, 5.0)

    add_vias_list_as_obstacles(obs, [buried_via], cfg)
    for li in range(len(subset_layers)):
        assert obs.is_blocked(gx_v, gy_v, li) is True, f"Buried via failed to block {subset_layers[li]}"
    assert obs.is_hdi_transition_blocked(gx_v, gy_v, 0, 1, 0) is True

    remove_vias_list_from_obstacles(obs, [buried_via], cfg)
    for li in range(len(subset_layers)):
        assert obs.is_blocked(gx_v, gy_v, li) is False, f"Buried via failed to unblock {subset_layers[li]}"
    assert obs.is_hdi_transition_blocked(gx_v, gy_v, 0, 1, 0) is False

    # 3. Newly placed In2.Cu / In7.Cu segments must be classified as inner_set (blocking buried vias)
    seg_in2 = Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.1, layer="In2.Cu", net_id=8)
    seg_in7 = Segment(start_x=10.0, start_y=14.0, end_x=12.0, end_y=14.0, width=0.1, layer="In7.Cu", net_id=9)
    gx_2, gy_2 = coord.to_grid(11.0, 10.0)
    gx_7, gy_7 = coord.to_grid(11.0, 14.0)

    add_segments_list_as_obstacles(obs, [seg_in2, seg_in7], cfg)
    assert obs.is_hdi_transition_blocked(gx_2, gy_2, 0, 1, 0) is True, "In2.Cu segment must block buried transition"
    assert obs.is_hdi_transition_blocked(gx_7, gy_7, 2, 3, 0) is True, "In7.Cu segment must block buried transition"

    remove_segments_list_from_obstacles(obs, [seg_in2, seg_in7], cfg)
    assert obs.is_hdi_transition_blocked(gx_2, gy_2, 0, 1, 0) is False
    assert obs.is_hdi_transition_blocked(gx_7, gy_7, 2, 3, 0) is False


def test_power_zone_keepout_extra_clearance():
    pcb = _make_pcb_with_zone(zone_net_id=10, zone_net_name="+3V3", zone_layer="In4.Cu")
    cfg = GridRouteConfig(
        layers=["F.Cu", "In4.Cu", "B.Cu"],
        grid_step=0.1,
        track_width=0.1,
        clearance=0.1,
        protect_power_zones=["+3V3"],
        protect_power_zones_margin=0.05,
    )
    coord = GridCoord(cfg.grid_step)
    # Zone is [5..15, 5..15]; with margin=0.05 + tw/2=0.05 = 0.10, (4.7, 10.0) is outside.
    # With extra_clearance=0.25, margin=0.35 so (4.7, 10.0) (0.30 mm outside edge) IS blocked.
    gx_edge, gy_edge = coord.to_grid(4.7, 10.0)

    obs_base = GridObstacleMap(len(cfg.layers))
    add_power_zone_keepout_obstacles(obs_base, pcb, cfg, extra_clearance=0.0)
    assert obs_base.is_blocked(gx_edge, gy_edge, 1) is False

    obs_diff = GridObstacleMap(len(cfg.layers))
    add_power_zone_keepout_obstacles(obs_diff, pcb, cfg, extra_clearance=0.25)
    assert obs_diff.is_blocked(gx_edge, gy_edge, 1) is True


# ---------------------------------------------------------------------------
# 3. Safer defaults for staged & HDI routing
# ---------------------------------------------------------------------------

def test_hdi_1n1_default_remains_false():
    assert GridRouteConfig().hdi_1n1 is False


def test_route_keep_input_copper_rip_preexisting_default():
    # keep_input_copper=True + env unset -> False with clear message
    do_rip, msg = route_mod._resolve_rip_preexisting(None, keep_input_copper=True, environ={})
    assert do_rip is False
    assert msg is not None and "KICAD_RIP_PREEXISTING=0" in msg

    # Explicit env override KICAD_RIP_PREEXISTING=1 -> True
    do_rip, msg = route_mod._resolve_rip_preexisting(
        None, keep_input_copper=True, environ={"KICAD_RIP_PREEXISTING": "1"}
    )
    assert do_rip is True
    assert msg is None

    # keep_input_copper=False + env unset -> True (legacy unchanged)
    do_rip, msg = route_mod._resolve_rip_preexisting(None, keep_input_copper=False, environ={})
    assert do_rip is True
    assert msg is None

    # Explicit rip_preexisting parameter wins
    do_rip, msg = route_mod._resolve_rip_preexisting(True, keep_input_copper=True, environ={})
    assert do_rip is True
    assert msg is None


def test_route_diff_hdi_stub_layer_swap_default():
    # hdi_1n1=True without --allow-stub-layer-swap -> False + message
    en, msg = route_diff_mod._resolve_diff_enable_layer_switch(hdi_1n1=True)
    assert en is False
    assert msg is not None and "--allow-stub-layer-swap" in msg

    # hdi_1n1=True with --allow-stub-layer-swap -> True
    en, msg = route_diff_mod._resolve_diff_enable_layer_switch(
        hdi_1n1=True, allow_stub_layer_swap=True
    )
    assert en is True
    assert msg is None

    # hdi_1n1=False legacy default -> True
    en, msg = route_diff_mod._resolve_diff_enable_layer_switch(hdi_1n1=False)
    assert en is True
    assert msg is None

    # hdi_1n1=False with --no-stub-layer-swap -> False
    en, msg = route_diff_mod._resolve_diff_enable_layer_switch(
        hdi_1n1=False, no_stub_layer_swap=True
    )
    assert en is False
    assert msg is None


# ---------------------------------------------------------------------------
# 4. hdi_bga_fanout.py: --bus-layer-map & sync_sibling_kicad_pro verbatim copy
# ---------------------------------------------------------------------------

def test_hdi_bga_fanout_bus_layer_map_and_ordering():
    routing_layers = ["In2.Cu", "In3.Cu", "In6.Cu", "In7.Cu"]
    hs_set = {"In3.Cu", "In6.Cu"}
    load = {"In2.Cu": 0, "In3.Cu": 0, "In6.Cu": 5, "In7.Cu": 0}

    maps = hdi_fanout.parse_bus_layer_maps(
        ["DRAM_=In6.Cu,In2.Cu,In99.Cu", "PCIE_=In7.Cu"],
        available_layers=routing_layers,
    )
    assert len(maps) == 2
    assert maps[0][1] == ["In6.Cu", "In2.Cu"]
    assert maps[1][1] == ["In7.Cu"]

    # Matching DRAM net tries In6.Cu then In2.Cu FIRST (even though In6.Cu has load=5)
    ordered_dram = hdi_fanout._order_candidate_layers_for_net(
        "DRAM_DQ0", routing_layers, hs_set, is_hs=True, layer_load=load, bus_layer_maps=maps
    )
    assert ordered_dram[:2] == ["In6.Cu", "In2.Cu"]
    assert set(ordered_dram) == set(routing_layers)

    # Unmatched net keeps legacy HS + lowest-load ordering (In3.Cu first)
    ordered_other = hdi_fanout._order_candidate_layers_for_net(
        "SPI_CLK", routing_layers, hs_set, is_hs=True, layer_load=load, bus_layer_maps=maps
    )
    assert ordered_other[0] == "In3.Cu"

    # CLI parser accepts repeatable --bus-layer-map
    args = hdi_fanout.parse_args([
        "--input", "in.kicad_pcb",
        "--output", "out.kicad_pcb",
        "--components", "U1",
        "--bus-layer-map", "DRAM_=In6.Cu,In2.Cu",
        "--bus-layer-map", "PCIE_=In3.Cu",
    ])
    assert args.bus_layer_map == ["DRAM_=In6.Cu,In2.Cu", "PCIE_=In3.Cu"]


def test_sync_sibling_kicad_pro_no_fix_drc_verbatim():
    with tempfile.TemporaryDirectory() as td:
        in_pcb = os.path.join(td, "in.kicad_pcb")
        out_pcb = os.path.join(td, "out.kicad_pcb")
        in_pro = os.path.join(td, "in.kicad_pro")
        out_pro = os.path.join(td, "out.kicad_pro")
        open(in_pcb, "w", encoding="utf-8").close()

        orig_proj = {
            "board": {
                "design_settings": {
                    "rules": {
                        "min_clearance": 0.2,
                        "min_hole_clearance": 0.25,
                    }
                }
            },
            "net_settings": {
                "classes": [
                    {"name": "Default", "clearance": 0.2},
                    {"name": "POWER", "clearance": 0.35},
                ]
            },
        }
        orig_text = json.dumps(orig_proj, indent=2) + "\n"
        with open(in_pro, "w", encoding="utf-8") as f:
            f.write(orig_text)

        # clamp_netclass_clearances=False -> verbatim copy, zero modifications
        res_path = hdi_fanout.sync_sibling_kicad_pro(
            in_pcb, out_pcb, clearance=0.0762, clamp_netclass_clearances=False
        )
        assert res_path == out_pro
        with open(out_pro, "r", encoding="utf-8") as f:
            assert f.read() == orig_text

        # clamp_netclass_clearances=True -> clamps clearances down to 0.0762
        out_pcb2 = os.path.join(td, "out2.kicad_pcb")
        out_pro2 = os.path.join(td, "out2.kicad_pro")
        hdi_fanout.sync_sibling_kicad_pro(
            in_pcb, out_pcb2, clearance=0.0762, clamp_netclass_clearances=True
        )
        with open(out_pro2, "r", encoding="utf-8") as f:
            clamped = json.load(f)
        assert math.isclose(clamped["board"]["design_settings"]["rules"]["min_clearance"], 0.0762)
        assert math.isclose(clamped["net_settings"]["classes"][1]["clearance"], 0.0762)


if __name__ == "__main__":
    tests = [
        fn for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {exc}")
            import traceback
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed, {failed} failed")
    sys.exit(1 if failed else 0)
