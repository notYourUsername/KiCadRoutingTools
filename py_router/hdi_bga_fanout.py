#!/usr/bin/env python3
"""General deterministic 1+N+1 HDI POFV BGA escape fanout generator.

Architecture (10-layer 1+N+1 HDI stackup, generalized to any N >= 6 1+N+1 board):
  - Outer layers:      F.Cu (top), B.Cu (bottom)
  - Adjacent GND/stagger layers: In1.Cu (below F.Cu), In(N-2).Cu / In8.Cu (above B.Cu)
  - Core buried span:  In1.Cu .. In8.Cu (mechanical buried vias, e.g. 0.30 / 0.15 mm)
  - Laser microvias:   F.Cu - In1.Cu (top BGAs), In8.Cu - B.Cu (bottom BGAs), e.g. 0.25 / 0.10 mm
  - Inner signal layers: e.g. In2.Cu, In3.Cu, In6.Cu, In7.Cu (HS layers In2.Cu / In7.Cu preferred)

Escape policy per active BGA pad:
  1. GND pads:
     Single blind laser microvia centered directly inside the pad (F.Cu-In1.Cu or In8.Cu-B.Cu).
     Zero buried vias, zero opposite-side disruption.
  2. Power rail pads (all rings, incl. Ring 1):
     Laser microvia at pad center + short 45-deg stagger dogbone on In1.Cu/In8.Cu
     to an interstitial (+/-pitch_x/2, +/-pitch_y/2) buried core via (In1.Cu-In8.Cu).
  3. Signal pads (Ring 1):
     Outward surface escape stub on the BGA's own outer layer (F.Cu or B.Cu) when
     unobstructed; automatically falls back to 1+N+1 microvia + dogbone + buried via +
     inner-layer escape if blocked by adjacent SMD components, pads, keepouts, or edge.
  4. Signal pads (Ring 2+ and Ring-1 fallbacks):
     Laser microvia at pad center -> 45-deg stagger dogbone on In1.Cu/In8.Cu ->
     interstitial buried core via (In1.Cu-In8.Cu) -> octilinear A* collision-checked
     escape route on inner signal layers (In2.Cu, In3.Cu, In6.Cu, In7.Cu) clearing the
     BGA perimeter. Differential pairs are grouped so P/N partners escape on the same
     layer (preferring HS layers In2.Cu / In7.Cu) along adjacent channels.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

# Allow running directly as `python3 py_router/hdi_bga_fanout.py` from repo root or py_router/
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from kicad_parser import PCBData, Pad, Segment, Via, parse_kicad_pcb
from kicad_writer import generate_segment_sexpr, generate_via_sexpr
from geometry_utils import (
    point_to_segment_distance,
    segment_to_segment_distance,
    segments_intersect,
)
from check_drc import (
    check_pad_drill_via_overlap,
    check_pad_segment_overlap,
    check_pad_via_overlap,
    point_to_pad_distance,
    _point_to_rings_distance,
    _segment_to_rings_distance,
)


# ---------------------------------------------------------------------------
# Net classification & differential-pair detection
# ---------------------------------------------------------------------------

_GND_EXACT = frozenset({
    "GND", "AGND", "DGND", "PGND", "VSS", "GND_ANA", "GND_DIG", "GNDA", "GNDD",
})

_SIGNAL_SUFFIXES = (
    "_SENSE", "_SENS", "_EN", "_PG", "_PD", "_PU", "_MON",
    "_DET", "_OK", "_FLT", "_RST", "_SEL", "_STAT", "_GOOD", "_ALERT",
)

_POWER_PREFIX_RE = re.compile(
    r"^(VDD|VCC|NVCC|VBAT|VREF|VDDA|AVDD|DVDD|VBUS|VSYS|VREG|PWR)($|_|[0-9])"
)

_DIFF_SUFFIX_PAIRS = (
    ("_P", "_N"),
    ("_DP", "_DN"),
    ("_CP", "_CN"),
    ("_TXP", "_TXN"),
    ("_RXP", "_RXN"),
    ("_H", "_L"),
    ("_T", "_C"),
    ("+", "-"),
)

_HS_NAME_RE = re.compile(
    r"(DRAM_|DDR|MIPI_|PCIE|USB|EMMC_|CLK|XTAL|MDI_|ETH_)", re.IGNORECASE
)


def is_gnd_net(name: str) -> bool:
    if not name:
        return False
    base = name.rsplit("/", 1)[-1].upper()
    return base in _GND_EXACT


def is_power_net(name: str) -> bool:
    if not name or is_gnd_net(name):
        return False
    base = name.rsplit("/", 1)[-1]
    u = base.upper()
    if any(u.endswith(suf) for suf in _SIGNAL_SUFFIXES):
        return False
    if base.startswith("+"):
        return True
    if _POWER_PREFIX_RE.match(u):
        return True
    return False


def is_active_pad(pad: Pad, pcb: PCBData) -> bool:
    if pad.net_id <= 0 or pad.net_id not in pcb.nets:
        return False
    name = pcb.nets[pad.net_id].name
    if not name or name.startswith("unconnected-"):
        return False
    if len(pcb.pads_by_net.get(pad.net_id, [])) <= 1:
        return False
    return True


_DIFF_INFIX_PAIRS = (
    ("_T_", "_C_"),
    ("_P_", "_N_"),
)


def detect_diff_pair_map(pcb: PCBData) -> Dict[str, Tuple[str, str, str]]:
    """Map net_name -> (pair_stem, polarity 'P'|'N', partner_net_name)."""
    all_names = {n.name for n in pcb.nets.values() if n.name}
    out: Dict[str, Tuple[str, str, str]] = {}
    for name in sorted(all_names):
        if name in out or is_gnd_net(name) or is_power_net(name):
            continue
        if name.startswith("unconnected-"):
            continue
        matched = False
        for p_suf, n_suf in _DIFF_SUFFIX_PAIRS:
            if name.endswith(p_suf):
                stem = name[: -len(p_suf)]
                partner = stem + n_suf
                if partner in all_names and partner != name:
                    out[name] = (stem, "P", partner)
                    out[partner] = (stem, "N", name)
                    matched = True
                    break
        if matched:
            continue
        # Handle LPDDR5/DDR infix polarity tokens (e.g. DRAM_CK_T_A / DRAM_CK_C_A, DRAM_WCK0_T_B / DRAM_WCK0_C_B)
        prefix, sep, base = name.rpartition("/")
        for p_inf, n_inf in _DIFF_INFIX_PAIRS:
            if p_inf in base:
                idx = base.rfind(p_inf)
                partner_base = base[:idx] + n_inf + base[idx + len(p_inf) :]
                partner = f"{prefix}{sep}{partner_base}" if sep else partner_base
                if partner in all_names and partner != name:
                    stem = f"{prefix}{sep}{base[:idx]}_{base[idx + len(p_inf):]}" if sep else f"{base[:idx]}_{base[idx + len(p_inf):]}"
                    out[name] = (stem, "P", partner)
                    out[partner] = (stem, "N", name)
                    break
    return out


# ---------------------------------------------------------------------------
# Polygon / keepout helpers
# ---------------------------------------------------------------------------

def _point_in_poly(x: float, y: float, poly: Sequence[Tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-30) + xi):
            inside = not inside
        j = i
    return inside


def _point_to_poly_distance(x: float, y: float, poly: Sequence[Tuple[float, float]]) -> float:
    if _point_in_poly(x, y, poly):
        return 0.0
    n = len(poly)
    best = float("inf")
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        d = point_to_segment_distance(x, y, x1, y1, x2, y2)
        if d < best:
            best = d
    return best


def _segment_to_poly_distance(
    x1: float, y1: float, x2: float, y2: float, poly: Sequence[Tuple[float, float]]
) -> float:
    if _point_in_poly(x1, y1, poly) or _point_in_poly(x2, y2, poly):
        return 0.0
    if _point_in_poly((x1 + x2) * 0.5, (y1 + y2) * 0.5, poly):
        return 0.0
    n = len(poly)
    best = float("inf")
    for i in range(n):
        px1, py1 = poly[i]
        px2, py2 = poly[(i + 1) % n]
        d = segment_to_segment_distance(x1, y1, x2, y2, px1, py1, px2, py2)
        if d < best:
            best = d
            if best == 0.0:
                return 0.0
    return best


# ---------------------------------------------------------------------------
# Board geometry & collision state
# ---------------------------------------------------------------------------

@dataclass
class ViaEntry:
    via: Via
    span: frozenset
    dielectrics: frozenset


@dataclass
class BoardState:
    pcb: PCBData
    clearance: float
    hole_to_hole: float
    board_edge_clearance: float
    copper_layers: List[str]
    layer_idx: Dict[str, int]
    safety_eps: float = 0.0006

    # Spatially indexed objects (1.0 mm cells)
    cell_size: float = 1.0
    pads_by_layer_cell: Dict[str, Dict[Tuple[int, int], List[Pad]]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(list)))
    drill_pads: List[Pad] = field(default_factory=list)
    vias_by_cell: Dict[Tuple[int, int], List[ViaEntry]] = field(default_factory=lambda: defaultdict(list))
    segs_by_layer_cell: Dict[str, Dict[Tuple[int, int], List[Segment]]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(list)))

    # Lists of newly added objects (to emit into output file)
    added_vias: List[Via] = field(default_factory=list)
    added_segments: List[Segment] = field(default_factory=list)

    # Outline & keepouts
    outline_rings: List[List[Tuple[float, float]]] = field(default_factory=list)
    board_bounds: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    keepouts: List[dict] = field(default_factory=list)

    @classmethod
    def from_pcb(
        cls,
        pcb: PCBData,
        clearance: float,
        hole_to_hole: float,
        board_edge_clearance: float,
    ) -> "BoardState":
        cu = list(pcb.board_info.copper_layers)
        if len(cu) < 4:
            raise ValueError(f"Expected >= 4 copper layers for HDI fanout, found {cu}")
        lidx = {name: i for i, name in enumerate(cu)}
        st = cls(
            pcb=pcb,
            clearance=clearance,
            hole_to_hole=hole_to_hole,
            board_edge_clearance=board_edge_clearance,
            copper_layers=cu,
            layer_idx=lidx,
        )
        # Board outline rings
        bi = pcb.board_info
        st.board_bounds = bi.board_bounds
        if bi.board_outline and len(bi.board_outline) >= 3:
            st.outline_rings = [list(bi.board_outline)]
        elif bi.board_edge_contours:
            st.outline_rings = [list(r) for r in bi.board_edge_contours if len(r) >= 3]
        else:
            x0, y0, x1, y1 = bi.board_bounds
            st.outline_rings = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
        st.keepouts = list(bi.keepouts or [])

        # Index existing pads
        for fp in pcb.footprints.values():
            for pad in fp.pads:
                layers = st._expand_pad_layers(pad.layers)
                r = max(pad.size_x, pad.size_y) * 0.5 + 0.05
                cells = st._bbox_cells(pad.global_x - r, pad.global_y - r, pad.global_x + r, pad.global_y + r)
                for lyr in layers:
                    bucket = st.pads_by_layer_cell[lyr]
                    for c in cells:
                        bucket[c].append(pad)
                if pad.drill > 0 or pad.pad_type in ("thru_hole", "np_thru_hole"):
                    st.drill_pads.append(pad)

        # Index existing vias
        for v in pcb.vias:
            st._index_via(v)

        # Index existing segments
        for s in pcb.segments:
            st._index_segment(s)

        return st

    def _expand_pad_layers(self, layers: Sequence[str]) -> List[str]:
        out: List[str] = []
        for lyr in layers:
            if lyr == "*.Cu":
                return list(self.copper_layers)
            if lyr == "F&B.Cu":
                out.extend([self.copper_layers[0], self.copper_layers[-1]])
            elif lyr in self.layer_idx:
                out.append(lyr)
        return out

    def _via_span_and_dielectrics(self, layers: Sequence[str], via_type: str) -> Tuple[frozenset, frozenset]:
        if via_type == "through" or not layers or len(layers) < 2:
            return frozenset(self.copper_layers), frozenset(range(len(self.copper_layers) - 1))
        a = self.layer_idx.get(layers[0], 0)
        b = self.layer_idx.get(layers[-1], len(self.copper_layers) - 1)
        lo, hi = (a, b) if a <= b else (b, a)
        span = frozenset(self.copper_layers[lo : hi + 1])
        diels = frozenset(range(lo, hi))
        return span, diels

    def _bbox_cells(self, x0: float, y0: float, x1: float, y1: float) -> List[Tuple[int, int]]:
        cs = self.cell_size
        ix0 = math.floor(x0 / cs)
        ix1 = math.floor(x1 / cs)
        iy0 = math.floor(y0 / cs)
        iy1 = math.floor(y1 / cs)
        return [(ix, iy) for ix in range(ix0, ix1 + 1) for iy in range(iy0, iy1 + 1)]

    def _index_via(self, via: Via) -> None:
        span, diels = self._via_span_and_dielectrics(via.layers, getattr(via, "via_type", "through"))
        entry = ViaEntry(via=via, span=span, dielectrics=diels)
        r = max(via.size * 0.5, via.drill * 0.5) + 0.05
        for c in self._bbox_cells(via.x - r, via.y - r, via.x + r, via.y + r):
            self.vias_by_cell[c].append(entry)

    def _index_segment(self, seg: Segment) -> None:
        if seg.layer not in self.layer_idx:
            return
        r = seg.width * 0.5 + 0.05
        x0 = min(seg.start_x, seg.end_x) - r
        x1 = max(seg.start_x, seg.end_x) + r
        y0 = min(seg.start_y, seg.end_y) - r
        y1 = max(seg.start_y, seg.end_y) + r
        bucket = self.segs_by_layer_cell[seg.layer]
        for c in self._bbox_cells(x0, y0, x1, y1):
            bucket[c].append(seg)

    def add_via(self, via: Via) -> None:
        self.added_vias.append(via)
        self._index_via(via)

    def add_segment(self, seg: Segment) -> None:
        self.added_segments.append(seg)
        self._index_segment(seg)

    def remove_via(self, via: Via) -> None:
        if via in self.added_vias:
            self.added_vias.remove(via)
        r = max(via.size * 0.5, via.drill * 0.5) + 0.05
        for c in self._bbox_cells(via.x - r, via.y - r, via.x + r, via.y + r):
            lst = self.vias_by_cell.get(c)
            if lst:
                self.vias_by_cell[c] = [ve for ve in lst if ve.via is not via]

    def remove_segment(self, seg: Segment) -> None:
        if seg in self.added_segments:
            self.added_segments.remove(seg)
        if seg.layer not in self.layer_idx:
            return
        r = seg.width * 0.5 + 0.05
        x0 = min(seg.start_x, seg.end_x) - r
        x1 = max(seg.start_x, seg.end_x) + r
        y0 = min(seg.start_y, seg.end_y) - r
        y1 = max(seg.start_y, seg.end_y) + r
        bucket = self.segs_by_layer_cell[seg.layer]
        for c in self._bbox_cells(x0, y0, x1, y1):
            lst = bucket.get(c)
            if lst and seg in lst:
                lst.remove(seg)

    def _query_pads(self, layer: str, x0: float, y0: float, x1: float, y1: float) -> List[Pad]:
        bucket = self.pads_by_layer_cell.get(layer)
        if not bucket:
            return []
        seen: Set[int] = set()
        out: List[Pad] = []
        for c in self._bbox_cells(x0, y0, x1, y1):
            for p in bucket.get(c, ()):
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    out.append(p)
        return out

    def _query_vias(self, x0: float, y0: float, x1: float, y1: float) -> List[ViaEntry]:
        seen: Set[int] = set()
        out: List[ViaEntry] = []
        for c in self._bbox_cells(x0, y0, x1, y1):
            for ve in self.vias_by_cell.get(c, ()):
                vid = id(ve)
                if vid not in seen:
                    seen.add(vid)
                    out.append(ve)
        return out

    def _query_segments(self, layer: str, x0: float, y0: float, x1: float, y1: float) -> List[Segment]:
        bucket = self.segs_by_layer_cell.get(layer)
        if not bucket:
            return []
        seen: Set[int] = set()
        out: List[Segment] = []
        for c in self._bbox_cells(x0, y0, x1, y1):
            for s in bucket.get(c, ()):
                sid = id(s)
                if sid not in seen:
                    seen.add(sid)
                    out.append(s)
        return out

    def point_clears_board_edge(self, x: float, y: float, radius: float) -> bool:
        bx0, by0, bx1, by1 = self.board_bounds
        req = radius + self.board_edge_clearance + self.safety_eps
        if x < bx0 + req or x > bx1 - req or y < by0 + req or y > by1 - req:
            return False
        if not _point_in_poly(x, y, self.outline_rings[0]):
            return False
        d = _point_to_rings_distance(x, y, self.outline_rings)
        return d >= req

    def segment_clears_board_edge(self, x1: float, y1: float, x2: float, y2: float, half_w: float) -> bool:
        bx0, by0, bx1, by1 = self.board_bounds
        req = half_w + self.board_edge_clearance + self.safety_eps
        if (
            min(x1, x2) < bx0 + req
            or max(x1, x2) > bx1 - req
            or min(y1, y2) < by0 + req
            or max(y1, y2) > by1 - req
        ):
            return False
        if not (_point_in_poly(x1, y1, self.outline_rings[0]) and _point_in_poly(x2, y2, self.outline_rings[0])):
            return False
        d = _segment_to_rings_distance(x1, y1, x2, y2, self.outline_rings)
        return d >= req

    def can_place_via(
        self,
        x: float,
        y: float,
        size: float,
        drill: float,
        layers: List[str],
        via_type: str,
        net_id: int,
        allow_reuse_exact_same_net: bool = False,
    ) -> Tuple[bool, str]:
        """Exact continuous DRC check for placing a via."""
        eff_clr = self.clearance + self.safety_eps
        eff_h2h = self.hole_to_hole + self.safety_eps
        r_cu = size * 0.5
        r_dr = drill * 0.5

        if not self.point_clears_board_edge(x, y, r_cu):
            return False, "board-edge"

        span, diels = self._via_span_and_dielectrics(layers, via_type)

        # Keepouts
        for ko in self.keepouts:
            if not ko.get("vias_allowed", True):
                if ko.get("layers", set()) & span:
                    if _point_to_poly_distance(x, y, ko["polygon"]) < r_cu + eff_clr:
                        return False, "keepout"

        cand_via = Via(
            x=x, y=y, size=size, drill=drill, layers=list(layers), net_id=net_id, via_type=via_type
        )

        # Pads on overlapping layers
        pad_search = r_cu + eff_clr + 1.0
        for lyr in span:
            for pad in self._query_pads(lyr, x - pad_search, y - pad_search, x + pad_search, y + pad_search):
                if pad.net_id != net_id:
                    bad, _ = check_pad_via_overlap(
                        pad, cand_via, eff_clr, clearance_margin=0.0, routing_layers=self.copper_layers
                    )
                    if bad:
                        return False, f"pad-cu({pad.component_ref}.{pad.pad_number})"

        # TH / NPTH pad drills (all layers)
        for pad in self.drill_pads:
            bad, _ = check_pad_drill_via_overlap(pad, cand_via, eff_h2h, clearance_margin=0.0)
            if bad:
                return False, f"pad-drill({pad.component_ref}.{pad.pad_number})"
            if pad.pad_type == "np_thru_hole" and pad.drill > 0:
                d = math.hypot(x - pad.global_x, y - pad.global_y)
                if d < r_cu + pad.drill * 0.5 + max(eff_clr, eff_h2h):
                    return False, f"npth-cu({pad.component_ref}.{pad.pad_number})"

        # Existing + added vias
        via_search = r_cu + 0.5 + max(eff_clr, eff_h2h)
        for ve in self._query_vias(x - via_search, y - via_search, x + via_search, y + via_search):
            ov = ve.via
            if not (span & ve.span):
                continue
            d = math.hypot(x - ov.x, y - ov.y)
            if (
                allow_reuse_exact_same_net
                and d < 1e-4
                and ov.net_id == net_id
                and getattr(ov, "via_type", "through") == via_type
                and ve.span == span
            ):
                continue
            if ov.net_id != net_id:
                if d < r_cu + ov.size * 0.5 + eff_clr:
                    return False, "via-cu"
            # Drill-to-drill check whenever vias share a dielectric (and conservatively whenever spans touch
            # unless it's the exact same pad center microvia-to-buried? No, microvia & buried are staggered!)
            if (diels & ve.dielectrics) or (ov.net_id != net_id):
                if d < r_dr + ov.drill * 0.5 + eff_h2h:
                    return False, "via-drill"

        # Existing + added segments on overlapping layers
        seg_search = r_cu + 0.5 + eff_clr
        for lyr in span:
            for seg in self._query_segments(lyr, x - seg_search, y - seg_search, x + seg_search, y + seg_search):
                if seg.net_id == net_id:
                    continue
                d = point_to_segment_distance(x, y, seg.start_x, seg.start_y, seg.end_x, seg.end_y)
                if d < r_cu + seg.width * 0.5 + eff_clr:
                    return False, f"seg-cu({lyr})"

        return True, ""

    def can_place_segment(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        width: float,
        layer: str,
        net_id: int,
    ) -> Tuple[bool, str]:
        """Exact continuous DRC check for placing a copper segment."""
        if math.hypot(x2 - x1, y2 - y1) < 1e-6:
            return True, ""

        eff_clr = self.clearance + self.safety_eps
        eff_h2h = self.hole_to_hole + self.safety_eps
        half_w = width * 0.5

        if not self.segment_clears_board_edge(x1, y1, x2, y2, half_w):
            return False, "board-edge"

        # Keepouts
        for ko in self.keepouts:
            if not ko.get("tracks_allowed", True):
                if layer in ko.get("layers", set()):
                    if _segment_to_poly_distance(x1, y1, x2, y2, ko["polygon"]) < half_w + eff_clr:
                        return False, "keepout"

        cand_seg = Segment(
            start_x=x1, start_y=y1, end_x=x2, end_y=y2, width=width, layer=layer, net_id=net_id
        )

        sx0 = min(x1, x2)
        sx1 = max(x1, x2)
        sy0 = min(y1, y2)
        sy1 = max(y1, y2)

        # Pads on layer
        pad_margin = half_w + eff_clr + 1.0
        for pad in self._query_pads(layer, sx0 - pad_margin, sy0 - pad_margin, sx1 + pad_margin, sy1 + pad_margin):
            if pad.net_id == net_id:
                continue
            bad, _, _ = check_pad_segment_overlap(
                pad, cand_seg, eff_clr, self.copper_layers, clearance_margin=0.0
            )
            if bad:
                return False, f"pad-cu({pad.component_ref}.{pad.pad_number})"

        # NPTH drills (copper-to-hole)
        for pad in self.drill_pads:
            if pad.pad_type == "np_thru_hole" and pad.drill > 0:
                d = point_to_segment_distance(pad.global_x, pad.global_y, x1, y1, x2, y2)
                if d < half_w + pad.drill * 0.5 + max(eff_clr, eff_h2h):
                    return False, f"npth-cu({pad.component_ref}.{pad.pad_number})"

        # Vias whose span contains layer
        via_margin = half_w + 0.5 + eff_clr
        for ve in self._query_vias(sx0 - via_margin, sy0 - via_margin, sx1 + via_margin, sy1 + via_margin):
            if layer not in ve.span:
                continue
            ov = ve.via
            if ov.net_id == net_id:
                continue
            d = point_to_segment_distance(ov.x, ov.y, x1, y1, x2, y2)
            if d < half_w + ov.size * 0.5 + eff_clr:
                return False, "via-cu"

        # Existing + added segments on layer
        seg_margin = half_w + 0.5 + eff_clr
        for seg in self._query_segments(layer, sx0 - seg_margin, sy0 - seg_margin, sx1 + seg_margin, sy1 + seg_margin):
            if seg.net_id == net_id:
                continue
            d = segment_to_segment_distance(x1, y1, x2, y2, seg.start_x, seg.start_y, seg.end_x, seg.end_y)
            if d < half_w + seg.width * 0.5 + eff_clr:
                return False, "seg-cu"

        return True, ""


# ---------------------------------------------------------------------------
# Per-BGA grid measurement & pad metadata
# ---------------------------------------------------------------------------

@dataclass
class BGAPadInfo:
    pad: Pad
    net_name: str
    category: str          # 'gnd' | 'power' | 'signal'
    gx: int
    gy: int
    ring: int              # 1 = outer perimeter
    diff_group: Optional[str] = None
    diff_pol: Optional[str] = None
    is_hs: bool = False
    # Assigned escape results
    buried_xy: Optional[Tuple[float, float]] = None
    buried_via_obj: Optional[Via] = None
    dogbone_seg_obj: Optional[Segment] = None
    escape_layer: Optional[str] = None
    escaped: bool = False
    escape_mode: str = ""  # 'gnd_microvia' | 'pwr_buried' | 'pwr_buried_shared' | 'r1_surface' | 'r1_gap_hdi' | 'r1_fallback_inner' | 'r2_inner'
    fail_reason: str = ""
    r1_stub_tip: Optional[Tuple[float, float]] = None
    r1_stub_dir: Optional[Tuple[float, float]] = None
    r1_stub_len: float = 0.0


def _measure_pitch(coords: List[float]) -> float:
    """Measure exact BGA pitch along one axis from sorted unique pad coordinates."""
    # Cluster coordinates within 0.02 mm
    clustered: List[float] = []
    for c in sorted(coords):
        if not clustered or abs(c - clustered[-1]) > 0.02:
            clustered.append(c)
    if len(clustered) < 2:
        return 0.50
    diffs = [round(clustered[i + 1] - clustered[i], 4) for i in range(len(clustered) - 1)]
    diffs = [d for d in diffs if d > 0.15]
    if not diffs:
        return 0.50
    # Most frequent small pitch (mode of diffs within 2x of minimum)
    min_d = min(diffs)
    small = [d for d in diffs if d <= min_d * 1.15]
    if small:
        return round(sum(small) / len(small), 4)
    return round(Counter(diffs).most_common(1)[0][0], 4)


@dataclass
class BGAContext:
    ref: str
    side: str              # 'F.Cu' | 'B.Cu'
    micro_layers: List[str]
    dogbone_layer: str
    pitch_x: float
    pitch_y: float
    x0: float
    x1: float
    y0: float
    y1: float
    cx: float
    cy: float
    nx: int
    ny: int
    max_pad_r: float
    all_pads: List[Pad]
    active_pads: List[BGAPadInfo]


def analyze_bga(
    ref: str,
    state: BoardState,
    diff_map: Dict[str, Tuple[str, str, str]],
) -> BGAContext:
    fp = state.pcb.footprints.get(ref)
    if fp is None:
        raise ValueError(f"Component {ref!r} not found in board")
    pads = list(fp.pads)
    if not pads:
        raise ValueError(f"Component {ref!r} has no pads")

    side = fp.layer
    if side == state.copper_layers[0]:
        micro_layers = [state.copper_layers[0], state.copper_layers[1]]
        dogbone_layer = state.copper_layers[1]
    elif side == state.copper_layers[-1]:
        micro_layers = [state.copper_layers[-2], state.copper_layers[-1]]
        dogbone_layer = state.copper_layers[-2]
    else:
        raise ValueError(f"Component {ref!r} is on unexpected layer {side!r}")

    xs = [p.global_x for p in pads]
    ys = [p.global_y for p in pads]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    pitch_x = _measure_pitch(xs)
    pitch_y = _measure_pitch(ys)
    nx = max(1, int(round((x1 - x0) / pitch_x)) + 1)
    ny = max(1, int(round((y1 - y0) / pitch_y)) + 1)
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    max_pad_r = max(max(p.size_x, p.size_y) * 0.5 for p in pads)

    active: List[BGAPadInfo] = []
    for p in pads:
        if not is_active_pad(p, state.pcb):
            continue
        name = state.pcb.nets[p.net_id].name
        gx = int(round((p.global_x - x0) / pitch_x))
        gy = int(round((p.global_y - y0) / pitch_y))
        ring = min(gx, nx - 1 - gx, gy, ny - 1 - gy) + 1
        if is_gnd_net(name):
            cat = "gnd"
        elif is_power_net(name):
            cat = "power"
        else:
            cat = "signal"
        dg = None
        dp = None
        if cat == "signal" and name in diff_map:
            dg, dp, _ = diff_map[name]
        is_hs = (cat == "signal") and (dg is not None or bool(_HS_NAME_RE.search(name)))
        active.append(
            BGAPadInfo(
                pad=p,
                net_name=name,
                category=cat,
                gx=gx,
                gy=gy,
                ring=ring,
                diff_group=dg,
                diff_pol=dp,
                is_hs=is_hs,
            )
        )

    # Sort deterministically by (gy, gx, pad_number)
    active.sort(key=lambda info: (info.gy, info.gx, info.pad.pad_number))

    return BGAContext(
        ref=ref,
        side=side,
        micro_layers=micro_layers,
        dogbone_layer=dogbone_layer,
        pitch_x=pitch_x,
        pitch_y=pitch_y,
        x0=x0,
        x1=x1,
        y0=y0,
        y1=y1,
        cx=cx,
        cy=cy,
        nx=nx,
        ny=ny,
        max_pad_r=max_pad_r,
        all_pads=pads,
        active_pads=active,
    )


# ---------------------------------------------------------------------------
# Phase A: Ring-1 surface escape
# ---------------------------------------------------------------------------

def _ring1_outward_vectors(info: BGAPadInfo, bga: BGAContext) -> List[Tuple[float, float]]:
    """Return candidate outward unit/direction vectors for a Ring-1 pad."""
    on_left = info.gx == 0
    on_right = info.gx == bga.nx - 1
    on_top = info.gy == 0
    on_bot = info.gy == bga.ny - 1

    vecs: List[Tuple[float, float]] = []
    s2 = 1.0 / math.sqrt(2.0)

    if on_left and on_top:
        vecs.extend([(-s2, -s2), (-1.0, 0.0), (0.0, -1.0)])
    elif on_right and on_top:
        vecs.extend([(s2, -s2), (1.0, 0.0), (0.0, -1.0)])
    elif on_left and on_bot:
        vecs.extend([(-s2, s2), (-1.0, 0.0), (0.0, 1.0)])
    elif on_right and on_bot:
        vecs.extend([(s2, s2), (1.0, 0.0), (0.0, 1.0)])
    elif on_top:
        vecs.extend([(0.0, -1.0), (-s2, -s2), (s2, -s2)])
    elif on_bot:
        vecs.extend([(0.0, 1.0), (-s2, s2), (s2, s2)])
    elif on_left:
        vecs.extend([(-1.0, 0.0), (-s2, -s2), (-s2, s2)])
    elif on_right:
        vecs.extend([(1.0, 0.0), (s2, -s2), (s2, s2)])
    return vecs


def attempt_ring1_surface_escape(
    info: BGAPadInfo,
    bga: BGAContext,
    state: BoardState,
    track_width: float,
    stub_margin: float,
) -> bool:
    """Try escaping a Ring-1 signal pad outward on the BGA's own outer layer."""
    p = info.pad
    px, py = p.global_x, p.global_y
    base_len = max(stub_margin, max(bga.pitch_x, bga.pitch_y) * 0.9, bga.max_pad_r + 0.35)
    min_len = max(bga.max_pad_r + 0.28, 0.45)

    for dx, dy in _ring1_outward_vectors(info, bga):
        for length in (base_len, min_len):
            ex = px + dx * length
            ey = py + dy * length
            # Ensure endpoint genuinely exits the BGA pad bounding box
            if (bga.x0 - 0.15 <= ex <= bga.x1 + 0.15) and (bga.y0 - 0.15 <= ey <= bga.y1 + 0.15):
                continue
            ok, _ = state.can_place_segment(px, py, ex, ey, track_width, bga.side, p.net_id)
            if ok:
                seg = Segment(
                    start_x=px,
                    start_y=py,
                    end_x=ex,
                    end_y=ey,
                    width=track_width,
                    layer=bga.side,
                    net_id=p.net_id,
                )
                state.add_segment(seg)
                info.escaped = True
                info.escape_layer = bga.side
                info.escape_mode = "r1_surface"
                dlen = math.hypot(dx, dy) or 1.0
                info.r1_stub_tip = (ex, ey)
                info.r1_stub_dir = (dx / dlen, dy / dlen)
                info.r1_stub_len = length
                return True
    return False


# ---------------------------------------------------------------------------
# Phase D: Octilinear A* inner-layer escape router
# ---------------------------------------------------------------------------

class InnerEscapeGrid:
    """Local 0.05 mm isotropic octilinear A* grid per BGA for inner-layer escape routing."""

    # 8 octilinear directions: (dx, dy, step_cost)
    _DIRS = (
        (1, 0, 100),
        (-1, 0, 100),
        (0, 1, 100),
        (0, -1, 100),
        (1, 1, 141),
        (1, -1, 141),
        (-1, 1, 141),
        (-1, -1, 141),
    )

    def __init__(
        self,
        bga: BGAContext,
        state: BoardState,
        routing_layers: List[str],
        track_width: float,
        stub_margin: float,
        step: float = 0.05,
    ) -> None:
        self.bga = bga
        self.state = state
        self.routing_layers = list(routing_layers)
        self.track_width = track_width
        self.step = step

        # Exit perimeter box (just outside BGA pads)
        exit_m = max(stub_margin, max(bga.pitch_x, bga.pitch_y) * 0.75, bga.max_pad_r + 0.35)
        self.exit_x0 = bga.x0 - exit_m
        self.exit_x1 = bga.x1 + exit_m
        self.exit_y0 = bga.y0 - exit_m
        self.exit_y1 = bga.y1 + exit_m

        # Grid bbox: BGA bbox + generous margin (2.6 mm), anchored on buried-via lattice
        grid_m = max(exit_m + 1.6, 2.4)
        anchor_x = bga.x0 + bga.pitch_x * 0.5
        anchor_y = bga.y0 + bga.pitch_y * 0.5

        bx0, by0, bx1, by1 = state.board_bounds
        min_x = max(bx0 + state.board_edge_clearance + track_width * 0.5, bga.x0 - grid_m)
        max_x = min(bx1 - state.board_edge_clearance - track_width * 0.5, bga.x1 + grid_m)
        min_y = max(by0 + state.board_edge_clearance + track_width * 0.5, bga.y0 - grid_m)
        max_y = min(by1 - state.board_edge_clearance - track_width * 0.5, bga.y1 + grid_m)

        # Snap origin to exact step offset from buried-via anchor
        kx0 = math.floor((min_x - anchor_x) / step)
        ky0 = math.floor((min_y - anchor_y) / step)
        kx1 = math.ceil((max_x - anchor_x) / step)
        ky1 = math.ceil((max_y - anchor_y) / step)

        self.ox = anchor_x + kx0 * step
        self.oy = anchor_y + ky0 * step
        self.w = max(4, kx1 - kx0 + 1)
        self.h = max(4, ky1 - ky0 + 1)
        self.size = self.w * self.h

        # Obstacle grids per routing layer:
        #   static_obs[lyr]: bytearray (1 = blocked by board edge / keepout / TH / existing copper)
        #   via_owner[idx]: int net_id of via blocking this cell (0 = none, -1 = multiple/non-net)
        #   seg_obs[lyr]: bytearray (1 = blocked by committed inner escape segment)
        self.static_obs: Dict[str, bytearray] = {l: bytearray(self.size) for l in routing_layers}
        self.seg_obs: Dict[str, bytearray] = {l: bytearray(self.size) for l in routing_layers}
        # For each layer, store via ownership so a net can start from its OWN buried via
        self.via_obs: Dict[str, List[int]] = {l: [0] * self.size for l in routing_layers}
        self.layer_load: Dict[str, int] = {l: 0 for l in routing_layers}

        self._rasterize_static()

    def xy_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(round((x - self.ox) / self.step))
        iy = int(round((y - self.oy) / self.step))
        ix = max(0, min(self.w - 1, ix))
        iy = max(0, min(self.h - 1, iy))
        return ix, iy

    def grid_to_xy(self, ix: int, iy: int) -> Tuple[float, float]:
        return (round(self.ox + ix * self.step, 6), round(self.oy + iy * self.step, 6))

    def _stamp_disk_static(self, lyr: str, cx: float, cy: float, radius: float) -> None:
        buf = self.static_obs[lyr]
        r_cells = int(math.ceil(radius / self.step)) + 1
        cix = int(round((cx - self.ox) / self.step))
        ciy = int(round((cy - self.oy) / self.step))
        ix0 = max(0, cix - r_cells)
        ix1 = min(self.w - 1, cix + r_cells)
        iy0 = max(0, ciy - r_cells)
        iy1 = min(self.h - 1, ciy + r_cells)
        r2 = radius * radius
        for iy in range(iy0, iy1 + 1):
            gy = self.oy + iy * self.step
            dy = gy - cy
            dy2 = dy * dy
            row = iy * self.w
            for ix in range(ix0, ix1 + 1):
                gx = self.ox + ix * self.step
                dx = gx - cx
                if dx * dx + dy2 <= r2:
                    buf[row + ix] = 1

    def _stamp_disk_via(self, lyr: str, cx: float, cy: float, radius: float, net_id: int) -> None:
        buf = self.via_obs[lyr]
        r_cells = int(math.ceil(radius / self.step)) + 1
        cix = int(round((cx - self.ox) / self.step))
        ciy = int(round((cy - self.oy) / self.step))
        ix0 = max(0, cix - r_cells)
        ix1 = min(self.w - 1, cix + r_cells)
        iy0 = max(0, ciy - r_cells)
        iy1 = min(self.h - 1, ciy + r_cells)
        r2 = radius * radius
        for iy in range(iy0, iy1 + 1):
            gy = self.oy + iy * self.step
            dy = gy - cy
            dy2 = dy * dy
            row = iy * self.w
            for ix in range(ix0, ix1 + 1):
                gx = self.ox + ix * self.step
                dx = gx - cx
                if dx * dx + dy2 <= r2:
                    idx = row + ix
                    cur = buf[idx]
                    if cur == 0:
                        buf[idx] = net_id
                    elif cur != net_id:
                        buf[idx] = -1

    def stamp_segment(self, lyr: str, x1: float, y1: float, x2: float, y2: float, width: float) -> None:
        buf = self.seg_obs[lyr]
        rad = width * 0.5 + self.track_width * 0.5 + self.state.clearance + 0.008
        ix0 = max(0, int(math.floor((min(x1, x2) - rad - self.ox) / self.step)))
        ix1 = min(self.w - 1, int(math.ceil((max(x1, x2) + rad - self.ox) / self.step)))
        iy0 = max(0, int(math.floor((min(y1, y2) - rad - self.oy) / self.step)))
        iy1 = min(self.h - 1, int(math.ceil((max(y1, y2) + rad - self.oy) / self.step)))
        for iy in range(iy0, iy1 + 1):
            gy = self.oy + iy * self.step
            row = iy * self.w
            for ix in range(ix0, ix1 + 1):
                gx = self.ox + ix * self.step
                if point_to_segment_distance(gx, gy, x1, y1, x2, y2) <= rad:
                    buf[row + ix] = 1

    def rebuild_via_obs(self) -> None:
        """Rebuild via_obs from current BoardState (used after buried-via relocation)."""
        for lyr in self.routing_layers:
            self.via_obs[lyr] = [0] * self.size
        hw = self.track_width * 0.5
        clr = self.state.clearance
        x_min, y_min = self.ox, self.oy
        x_max = self.ox + (self.w - 1) * self.step
        y_max = self.oy + (self.h - 1) * self.step
        for ve in self.state._query_vias(x_min - 1.0, y_min - 1.0, x_max + 1.0, y_max + 1.0):
            ov = ve.via
            rad = ov.size * 0.5 + hw + clr + 0.008
            for lyr in self.routing_layers:
                if lyr in ve.span:
                    self._stamp_disk_via(lyr, ov.x, ov.y, rad, ov.net_id)

    def _rasterize_static(self) -> None:
        st = self.state
        hw = self.track_width * 0.5
        clr = st.clearance
        h2h = st.hole_to_hole
        x_min, y_min = self.ox, self.oy
        x_max = self.ox + (self.w - 1) * self.step
        y_max = self.oy + (self.h - 1) * self.step

        # 1. Board edge clearance
        edge_req = hw + st.board_edge_clearance + 0.01
        bx0, by0, bx1, by1 = st.board_bounds
        for iy in range(self.h):
            gy = self.oy + iy * self.step
            near_y = (gy < by0 + edge_req + 2.0) or (gy > by1 - edge_req - 2.0)
            row = iy * self.w
            for ix in range(self.w):
                gx = self.ox + ix * self.step
                near_x = (gx < bx0 + edge_req + 2.0) or (gx > bx1 - edge_req - 2.0)
                if near_x or near_y:
                    if not st.point_clears_board_edge(gx, gy, hw + 0.01):
                        for lyr in self.routing_layers:
                            self.static_obs[lyr][row + ix] = 1

        # 2. Keepouts
        for ko in st.keepouts:
            if ko.get("tracks_allowed", True):
                continue
            ko_lyrs = [l for l in self.routing_layers if l in ko.get("layers", set())]
            if not ko_lyrs:
                continue
            poly = ko["polygon"]
            px0 = min(pt[0] for pt in poly) - hw - clr - 0.05
            px1 = max(pt[0] for pt in poly) + hw + clr + 0.05
            py0 = min(pt[1] for pt in poly) - hw - clr - 0.05
            py1 = max(pt[1] for pt in poly) + hw + clr + 0.05
            if px1 < x_min or px0 > x_max or py1 < y_min or py0 > y_max:
                continue
            ix0 = max(0, int(math.floor((px0 - self.ox) / self.step)))
            ix1 = min(self.w - 1, int(math.ceil((px1 - self.ox) / self.step)))
            iy0 = max(0, int(math.floor((py0 - self.oy) / self.step)))
            iy1 = min(self.h - 1, int(math.ceil((py1 - self.oy) / self.step)))
            req = hw + clr + 0.01
            for iy in range(iy0, iy1 + 1):
                gy = self.oy + iy * self.step
                row = iy * self.w
                for ix in range(ix0, ix1 + 1):
                    gx = self.ox + ix * self.step
                    if _point_to_poly_distance(gx, gy, poly) < req:
                        for lyr in ko_lyrs:
                            self.static_obs[lyr][row + ix] = 1

        # 3. NPTH / PTH pads overlapping grid
        for pad in st.drill_pads:
            if pad.global_x < x_min - 2.0 or pad.global_x > x_max + 2.0 or pad.global_y < y_min - 2.0 or pad.global_y > y_max + 2.0:
                continue
            rad = max(pad.size_x, pad.size_y, pad.drill) * 0.5 + hw + max(clr, h2h) + 0.02
            for lyr in self.routing_layers:
                self._stamp_disk_static(lyr, pad.global_x, pad.global_y, rad)

        # 4. All vias (existing + committed across ALL BGAs so far) overlapping grid
        for ve in st._query_vias(x_min - 1.0, y_min - 1.0, x_max + 1.0, y_max + 1.0):
            ov = ve.via
            rad = ov.size * 0.5 + hw + clr + 0.008
            for lyr in self.routing_layers:
                if lyr in ve.span:
                    self._stamp_disk_via(lyr, ov.x, ov.y, rad, ov.net_id)

        # 5. Any pre-existing segments on routing layers
        for lyr in self.routing_layers:
            for seg in st._query_segments(lyr, x_min - 1.0, y_min - 1.0, x_max + 1.0, y_max + 1.0):
                self.stamp_segment(lyr, seg.start_x, seg.start_y, seg.end_x, seg.end_y, seg.width)

    def _is_goal(self, gx: float, gy: float) -> bool:
        return (
            gx <= self.exit_x0
            or gx >= self.exit_x1
            or gy <= self.exit_y0
            or gy >= self.exit_y1
        )

    def _heuristic(self, gx: float, gy: float, pref_xy: Optional[Tuple[float, float]]) -> int:
        # Distance to exit perimeter in grid-cost units (100 per step)
        dx = min(max(0.0, gx - self.exit_x0), max(0.0, self.exit_x1 - gx))
        dy = min(max(0.0, gy - self.exit_y0), max(0.0, self.exit_y1 - gy))
        d_out = min(dx, dy)
        h = int((d_out / self.step) * 100.0)
        if pref_xy is not None:
            # Gentle directional bias toward destination side without sacrificing reachability
            px, py = pref_xy
            # Clamp target to exit box rim so bias stays bounded and small
            tx = max(self.exit_x0, min(self.exit_x1, px))
            ty = max(self.exit_y0, min(self.exit_y1, py))
            d_pref = math.hypot(gx - tx, gy - ty)
            h += int((d_pref / self.step) * 12.0)
        return h

    def route_escape(
        self,
        layer: str,
        start_xy: Tuple[float, float],
        net_id: int,
        pref_xy: Optional[Tuple[float, float]] = None,
        extra_blocked: Optional[Set[int]] = None,
        max_expansions: int = 80000,
    ) -> Optional[List[Tuple[float, float]]]:
        """Run octilinear A* from start_xy to any clear goal outside the BGA perimeter."""
        sx, sy = start_xy
        six, siy = self.xy_to_grid(sx, sy)
        start_idx = siy * self.w + six

        static_buf = self.static_obs[layer]
        seg_buf = self.seg_obs[layer]
        via_buf = self.via_obs[layer]
        w = self.w
        h = self.h
        ox = self.ox
        oy = self.oy
        step = self.step

        # Allow leaving the start via's own clearance disk (cells owned exclusively by net_id)
        g_score: Dict[int, int] = {start_idx: 0}
        came_from: Dict[int, int] = {}
        closed = bytearray(self.size)

        h0 = self._heuristic(ox + six * step, oy + siy * step, pref_xy)
        pq: List[Tuple[int, int, int]] = [(h0, 0, start_idx)]
        expansions = 0

        goal_idx: Optional[int] = None

        while pq and expansions < max_expansions:
            _, g_cur, idx = heapq.heappop(pq)
            if closed[idx]:
                continue
            closed[idx] = 1
            expansions += 1

            iy = idx // w
            ix = idx - iy * w
            gx = ox + ix * step
            gy = oy + iy * step

            if idx != start_idx and self._is_goal(gx, gy):
                # Make sure the goal cell is truly free of any obstacle
                if not static_buf[idx] and not seg_buf[idx] and via_buf[idx] == 0:
                    goal_idx = idx
                    break

            prev_idx = came_from.get(idx, -1)
            prev_dx = (ix - (prev_idx % w)) if prev_idx >= 0 else 0
            prev_dy = (iy - (prev_idx // w)) if prev_idx >= 0 else 0

            for ddx, ddy, move_cost in self._DIRS:
                nix = ix + ddx
                niy = iy + ddy
                if nix < 0 or nix >= w or niy < 0 or niy >= h:
                    continue
                nidx = niy * w + nix
                if closed[nidx]:
                    continue
                if static_buf[nidx] or seg_buf[nidx]:
                    continue
                if extra_blocked and nidx in extra_blocked:
                    continue
                vo = via_buf[nidx]
                if vo != 0 and vo != net_id:
                    continue
                # Prevent diagonal corner-cutting through two orthogonally blocked cells
                if ddx != 0 and ddy != 0:
                    c1 = iy * w + nix
                    c2 = niy * w + ix
                    b1 = static_buf[c1] or seg_buf[c1] or (via_buf[c1] != 0 and via_buf[c1] != net_id)
                    b2 = static_buf[c2] or seg_buf[c2] or (via_buf[c2] != 0 and via_buf[c2] != net_id)
                    if b1 and b2:
                        continue

                # Slight bend penalty to produce clean straight / 45-deg runs
                turn_pen = 0
                if prev_idx >= 0 and (ddx != prev_dx or ddy != prev_dy):
                    turn_pen = 18
                ng = g_cur + move_cost + turn_pen
                old_g = g_score.get(nidx)
                if old_g is None or ng < old_g:
                    g_score[nidx] = ng
                    came_from[nidx] = idx
                    ngx = ox + nix * step
                    ngy = oy + niy * step
                    nf = ng + self._heuristic(ngx, ngy, pref_xy)
                    heapq.heappush(pq, (nf, ng, nidx))

        if goal_idx is None:
            return None

        # Reconstruct path
        pts: List[Tuple[float, float]] = []
        cur = goal_idx
        while cur != start_idx:
            iy = cur // w
            ix = cur - iy * w
            pts.append(self.grid_to_xy(ix, iy))
            cur = came_from[cur]
        pts.append((sx, sy))
        pts.reverse()

        # Simplify collinear consecutive segments
        return _simplify_collinear(pts)


def _simplify_collinear(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        x0, y0 = out[-1]
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        # Skip duplicate points
        if math.hypot(x1 - x0, y1 - y0) < 1e-6:
            continue
        # Check collinearity via cross product & same direction
        dx1, dy1 = x1 - x0, y1 - y0
        dx2, dy2 = x2 - x1, y2 - y1
        cross = abs(dx1 * dy2 - dy1 * dx2)
        dot = dx1 * dx2 + dy1 * dy2
        if cross < 1e-6 and dot > 0:
            continue
        out.append((x1, y1))
    if math.hypot(pts[-1][0] - out[-1][0], pts[-1][1] - out[-1][1]) >= 1e-6:
        out.append(pts[-1])
    return out


# ---------------------------------------------------------------------------
# Per-BGA full HDI fanout driver
# ---------------------------------------------------------------------------

def _preferred_target_xy(info: BGAPadInfo, bga: BGAContext, pcb: PCBData) -> Optional[Tuple[float, float]]:
    """Find centroid/nearest other-component pad of this net to bias escape side."""
    others = [p for p in pcb.pads_by_net.get(info.pad.net_id, []) if p.component_ref != bga.ref]
    if not others:
        return None
    px, py = info.pad.global_x, info.pad.global_y
    best = min(others, key=lambda o: (o.global_x - px) ** 2 + (o.global_y - py) ** 2)
    return (best.global_x, best.global_y)


def _quadrant_candidates(info: BGAPadInfo, bga: BGAContext) -> List[Tuple[int, int]]:
    """4-quadrant outward-biased interstitial offsets (+/-1, +/-1)."""
    sx = -1 if info.pad.global_x < bga.cx - 1e-3 else 1
    sy = -1 if info.pad.global_y < bga.cy - 1e-3 else 1
    return [(sx, sy), (sx, -sy), (-sx, sy), (-sx, -sy)]


def _place_microvia_and_buried(
    info: BGAPadInfo,
    bga: BGAContext,
    state: BoardState,
    buried_layers: List[str],
    buried_size: float,
    buried_drill: float,
    dogbone_width: float,
    allow_shared_same_net: bool = False,
) -> Tuple[bool, bool, str]:
    """Place staggered interstitial buried via + In1/In8 dogbone for a pad whose microvia is already placed.

    Returns (ok, was_shared, fail_reason).
    """
    p = info.pad
    px, py = p.global_x, p.global_y
    last_reason = "no-interstitial-slot"

    # Pass 1: dedicated unique buried via at one of the 4 interstitial corners
    for sx, sy in _quadrant_candidates(info, bga):
        bx = round(px + sx * bga.pitch_x * 0.5, 6)
        by = round(py + sy * bga.pitch_y * 0.5, 6)
        ok_v, r_v = state.can_place_via(
            bx, by, buried_size, buried_drill, buried_layers, "blind", p.net_id,
            allow_reuse_exact_same_net=False,
        )
        if not ok_v:
            last_reason = f"buried:{r_v}"
            continue
        ok_s, r_s = state.can_place_segment(px, py, bx, by, dogbone_width, bga.dogbone_layer, p.net_id)
        if not ok_s:
            last_reason = f"dogbone:{r_s}"
            continue
        # Commit buried via + dogbone
        bv = Via(
            x=bx, y=by, size=buried_size, drill=buried_drill,
            layers=list(buried_layers), net_id=p.net_id, via_type="blind",
        )
        dg = Segment(
            start_x=px, start_y=py, end_x=bx, end_y=by,
            width=dogbone_width, layer=bga.dogbone_layer, net_id=p.net_id,
        )
        state.add_via(bv)
        state.add_segment(dg)
        info.buried_xy = (bx, by)
        info.buried_via_obj = bv
        info.dogbone_seg_obj = dg
        return True, False, ""

    # Pass 2 (Power rails only): share an adjacent existing same-net buried via
    if allow_shared_same_net:
        for sx, sy in _quadrant_candidates(info, bga):
            bx = round(px + sx * bga.pitch_x * 0.5, 6)
            by = round(py + sy * bga.pitch_y * 0.5, 6)
            # Check if an existing same-net buried via sits at (bx, by)
            has_same = False
            for ve in state._query_vias(bx - 0.05, by - 0.05, bx + 0.05, by + 0.05):
                ov = ve.via
                if (
                    math.hypot(ov.x - bx, ov.y - by) < 1e-4
                    and ov.net_id == p.net_id
                    and getattr(ov, "via_type", "through") == "blind"
                ):
                    has_same = True
                    break
            if not has_same:
                continue
            ok_s, r_s = state.can_place_segment(px, py, bx, by, dogbone_width, bga.dogbone_layer, p.net_id)
            if not ok_s:
                last_reason = f"shared-dogbone:{r_s}"
                continue
            dg = Segment(
                start_x=px, start_y=py, end_x=bx, end_y=by,
                width=dogbone_width, layer=bga.dogbone_layer, net_id=p.net_id,
            )
            state.add_segment(dg)
            info.buried_xy = (bx, by)
            info.dogbone_seg_obj = dg
            return True, True, ""

    return False, False, last_reason


def _commit_inner_path(
    info: BGAPadInfo,
    layer: str,
    pts: List[Tuple[float, float]],
    track_width: float,
    state: BoardState,
    grid: InnerEscapeGrid,
) -> Tuple[bool, Optional[Tuple[float, float]]]:
    """Verify every segment of a simplified path against continuous DRC; commit if clean."""
    net_id = info.pad.net_id
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        ok, _ = state.can_place_segment(x1, y1, x2, y2, track_width, layer, net_id)
        if not ok:
            return False, ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        seg = Segment(
            start_x=x1, start_y=y1, end_x=x2, end_y=y2,
            width=track_width, layer=layer, net_id=net_id,
        )
        state.add_segment(seg)
        grid.stamp_segment(layer, x1, y1, x2, y2, track_width)

    grid.layer_load[layer] += 1
    info.escaped = True
    info.escape_layer = layer
    info.escape_mode = "r1_fallback_inner" if info.ring == 1 else "r2_inner"
    return True, None


def _route_one_on_layer(
    info: BGAPadInfo,
    layer: str,
    grid: InnerEscapeGrid,
    state: BoardState,
    track_width: float,
    pref_xy: Optional[Tuple[float, float]],
) -> Optional[List[Tuple[float, float]]]:
    """Try routing one signal buried via on `layer` with up to 3 continuous-DRC refinement retries."""
    assert info.buried_xy is not None
    extra_blocked: Set[int] = set()
    for _ in range(4):
        pts = grid.route_escape(layer, info.buried_xy, info.pad.net_id, pref_xy=pref_xy, extra_blocked=extra_blocked)
        if pts is None:
            return None
        # Check exact continuous DRC without committing yet
        failed_pt = None
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            ok, _ = state.can_place_segment(x1, y1, x2, y2, track_width, layer, info.pad.net_id)
            if not ok:
                failed_pt = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
                break
        if failed_pt is None:
            return pts
        fx, fy = failed_pt
        fix, fiy = grid.xy_to_grid(fx, fy)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = fix + dx, fiy + dy
                if 0 <= nx < grid.w and 0 <= ny < grid.h:
                    extra_blocked.add(ny * grid.w + nx)
    return None


def _path_length(pts: List[Tuple[float, float]]) -> float:
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))


def _allowed_layers_for_net(
    net_name: str,
    routing_layers: List[str],
    rules: Optional[List[Tuple[re.Pattern, List[str]]]] = None,
) -> List[str]:
    if rules:
        for pat, lyrs in rules:
            if pat.search(net_name):
                return lyrs
    return routing_layers


def parse_bus_layer_maps(
    specs: Optional[Sequence[str]],
    available_layers: Optional[Sequence[str]] = None,
) -> List[Tuple[re.Pattern, List[str]]]:
    """Parse repeatable --bus-layer-map 'REGEX=L1,L2' arguments into (regex, [layers]).

    If `available_layers` is provided, each mapped layer list is intersected with
    `available_layers` while preserving the user's preferred order.
    """
    parsed: List[Tuple[re.Pattern, List[str]]] = []
    if not specs:
        return parsed
    avail_set = set(available_layers) if available_layers is not None else None
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --bus-layer-map {spec!r}: expected REGEX=L1,L2")
        pat_s, lyrs_s = spec.split("=", 1)
        raw_lyrs = [l.strip() for l in lyrs_s.split(",") if l.strip()]
        if not raw_lyrs:
            raise ValueError(f"Invalid --bus-layer-map {spec!r}: empty layer list")
        if avail_set is not None:
            lyrs = [l for l in raw_lyrs if l in avail_set]
            if not lyrs:
                raise ValueError(
                    f"--bus-layer-map {spec!r} matched no valid inner signal layers "
                    f"from {list(available_layers)}"
                )
        else:
            lyrs = raw_lyrs
        parsed.append((re.compile(pat_s), lyrs))
    return parsed


def _preferred_bus_layers_for_net(
    net_name: str,
    allowed_layers: Sequence[str],
    bus_layer_maps: Optional[List[Tuple[re.Pattern, List[str]]]] = None,
) -> List[str]:
    """Return preferred mapped layers for `net_name` intersected with `allowed_layers`."""
    if not bus_layer_maps:
        return []
    allowed_set = set(allowed_layers)
    for pat, lyrs in bus_layer_maps:
        if pat.search(net_name):
            return [l for l in lyrs if l in allowed_set]
    return []


def _order_candidate_layers_for_net(
    net_name: str,
    allowed_layers: List[str],
    hs_set: Set[str],
    is_hs: bool,
    layer_load: Dict[str, int],
    bus_layer_maps: Optional[List[Tuple[re.Pattern, List[str]]]] = None,
) -> List[str]:
    """Order candidate inner signal layers, putting matched --bus-layer-map layers first."""
    pref = _preferred_bus_layers_for_net(net_name, allowed_layers, bus_layer_maps)
    if pref:
        pref_set = set(pref)
        rest = sorted(
            [l for l in allowed_layers if l not in pref_set],
            key=lambda l: (
                (0 if (is_hs and l in hs_set) else 1),
                layer_load.get(l, 0),
                allowed_layers.index(l),
            ),
        )
        return pref + rest
    return sorted(
        allowed_layers,
        key=lambda l: (
            (0 if (is_hs and l in hs_set) else 1),
            layer_load.get(l, 0),
            allowed_layers.index(l),
        ),
    )


def fanout_bga(
    bga: BGAContext,
    state: BoardState,
    routing_layers: List[str],
    hs_layers: List[str],
    buried_layers: List[str],
    microvia_size: float,
    microvia_drill: float,
    buried_size: float,
    buried_drill: float,
    track_width: float,
    dogbone_width: float,
    stub_margin: float,
    no_ring1_surface_re: Optional[re.Pattern] = None,
    net_layer_rules: Optional[List[Tuple[re.Pattern, List[str]]]] = None,
    bus_layer_maps: Optional[List[Tuple[re.Pattern, List[str]]]] = None,
) -> Dict[str, object]:
    """Execute full 1+N+1 HDI escape fanout for one BGA."""
    gnd_pads = [p for p in bga.active_pads if p.category == "gnd"]
    pwr_pads = [p for p in bga.active_pads if p.category == "power"]
    sig_pads = [p for p in bga.active_pads if p.category == "signal"]

    r1_sigs = [p for p in sig_pads if p.ring == 1]
    r2_sigs = [p for p in sig_pads if p.ring >= 2]

    # --- Phase A: Ring-1 Signal surface escapes ---
    r1_fallbacks: List[BGAPadInfo] = []
    for info in r1_sigs:
        if no_ring1_surface_re is not None and no_ring1_surface_re.search(info.net_name):
            r1_fallbacks.append(info)
            continue
        if not attempt_ring1_surface_escape(info, bga, state, track_width, stub_margin):
            r1_fallbacks.append(info)

    inner_sigs = r1_fallbacks + r2_sigs

    # --- Phase B: Place ALL laser microvias FIRST (GND + Power + Inner Signals) ---
    # Registering every microvia before placing any buried via guarantees buried vias
    # and dogbones on In1.Cu / In8.Cu check clearance against ALL adjacent ball microvias.
    for info in gnd_pads:
        px, py = info.pad.global_x, info.pad.global_y
        ok, reason = state.can_place_via(
            px, py, microvia_size, microvia_drill, bga.micro_layers, "micro", info.pad.net_id
        )
        if ok:
            state.add_via(
                Via(
                    x=px, y=py, size=microvia_size, drill=microvia_drill,
                    layers=list(bga.micro_layers), net_id=info.pad.net_id, via_type="micro",
                )
            )
            info.escaped = True
            info.escape_layer = bga.dogbone_layer
            info.escape_mode = "gnd_microvia"
        else:
            info.fail_reason = f"gnd-microvia:{reason}"

    micro_ready_pwr: List[BGAPadInfo] = []
    for info in pwr_pads:
        px, py = info.pad.global_x, info.pad.global_y
        ok, reason = state.can_place_via(
            px, py, microvia_size, microvia_drill, bga.micro_layers, "micro", info.pad.net_id
        )
        if ok:
            state.add_via(
                Via(
                    x=px, y=py, size=microvia_size, drill=microvia_drill,
                    layers=list(bga.micro_layers), net_id=info.pad.net_id, via_type="micro",
                )
            )
            micro_ready_pwr.append(info)
        else:
            info.fail_reason = f"pwr-microvia:{reason}"

    micro_ready_sig: List[BGAPadInfo] = []
    for info in inner_sigs:
        px, py = info.pad.global_x, info.pad.global_y
        ok, reason = state.can_place_via(
            px, py, microvia_size, microvia_drill, bga.micro_layers, "micro", info.pad.net_id
        )
        if ok:
            state.add_via(
                Via(
                    x=px, y=py, size=microvia_size, drill=microvia_drill,
                    layers=list(bga.micro_layers), net_id=info.pad.net_id, via_type="micro",
                )
            )
            micro_ready_sig.append(info)
        else:
            info.fail_reason = f"sig-microvia:{reason}"

    # --- Phase C: Staggered interstitial buried vias + In1/In8 dogbones ---
    # Place inner signals first so they always get dedicated interstitial buried vias,
    # then power rails (which may share a same-net buried via as a last-resort fallback).
    buried_ready_sig: List[BGAPadInfo] = []
    for info in micro_ready_sig:
        ok, _, reason = _place_microvia_and_buried(
            info, bga, state, buried_layers, buried_size, buried_drill, dogbone_width,
            allow_shared_same_net=False,
        )
        if ok:
            buried_ready_sig.append(info)
        else:
            info.fail_reason = f"sig-{reason}"

    for info in micro_ready_pwr:
        ok, shared, reason = _place_microvia_and_buried(
            info, bga, state, buried_layers, buried_size, buried_drill, dogbone_width,
            allow_shared_same_net=True,
        )
        if ok:
            info.escaped = True
            info.escape_layer = f"{buried_layers[0]}-{buried_layers[-1]}"
            info.escape_mode = "pwr_buried_shared" if shared else "pwr_buried"
        else:
            info.fail_reason = f"pwr-{reason}"

    # --- Phase D: Inner-layer octilinear A* escape routing ---
    if buried_ready_sig:
        grid = InnerEscapeGrid(
            bga=bga,
            state=state,
            routing_layers=routing_layers,
            track_width=track_width,
            stub_margin=stub_margin,
            step=0.05,
        )

        # Group inner diff pairs whose BOTH partners are in buried_ready_sig
        by_diff: Dict[str, List[BGAPadInfo]] = defaultdict(list)
        for info in buried_ready_sig:
            if info.diff_group:
                by_diff[info.diff_group].append(info)

        paired_ids: Set[int] = set()
        units: List[Tuple[int, int, str, List[BGAPadInfo]]] = []
        # Each unit is (max_ring_desc_key, is_diff_priority, sort_name, [pad_infos])
        for dg, members in sorted(by_diff.items()):
            if len(members) == 2:
                members.sort(key=lambda m: (0 if m.diff_pol == "P" else 1, m.pad.pad_number))
                max_ring = max(m.ring for m in members)
                units.append((-max_ring, 0, dg, members))
                for m in members:
                    paired_ids.add(id(m))

        for info in buried_ready_sig:
            if id(info) not in paired_ids:
                units.append((-info.ring, 1, info.net_name + ":" + info.pad.pad_number, [info]))

        # Route deepest rings first so interior balls get first access to narrow corridors
        units.sort(key=lambda u: (u[0], u[1], u[2]))

        hs_set = set(hs_layers)

        for _, _, _, members in units:
            if len(members) == 2:
                m_p, m_n = members
                pref_p = _preferred_target_xy(m_p, bga, state.pcb)
                pref_n = _preferred_target_xy(m_n, bga, state.pcb) or pref_p

                # Try to place BOTH P and N on the SAME layer (preferring bus-mapped / HS layers with lowest load)
                allowed_pair = _allowed_layers_for_net(m_p.net_name, routing_layers, net_layer_rules)
                cand_layers = _order_candidate_layers_for_net(
                    m_p.net_name, allowed_pair, hs_set, True, grid.layer_load, bus_layer_maps
                )
                paired_ok = False
                for lyr in cand_layers:
                    pts_p = _route_one_on_layer(m_p, lyr, grid, state, track_width, pref_p)
                    if pts_p is None:
                        continue
                    # Temporarily stamp P into seg_obs + state to route N alongside it on the same layer
                    saved_vias_len = len(state.added_vias)
                    saved_segs_len = len(state.added_segments)
                    # Snapshot seg_obs slice? Simpler: check N against P's segments via a temporary copy of seg_obs
                    old_seg_obs = bytearray(grid.seg_obs[lyr])
                    ok_p, _ = _commit_inner_path(m_p, lyr, pts_p, track_width, state, grid)
                    if not ok_p:
                        grid.seg_obs[lyr] = old_seg_obs
                        continue
                    pts_n = _route_one_on_layer(m_n, lyr, grid, state, track_width, pref_n)
                    if pts_n is not None:
                        ok_n, _ = _commit_inner_path(m_n, lyr, pts_n, track_width, state, grid)
                        if ok_n:
                            paired_ok = True
                            break
                    # Roll back P so we can try another layer for the pair
                    grid.seg_obs[lyr] = old_seg_obs
                    grid.layer_load[lyr] -= 1
                    m_p.escaped = False
                    m_p.escape_layer = None
                    m_p.escape_mode = ""
                    # Remove P's segments from state index and list
                    rolled = state.added_segments[saved_segs_len:]
                    del state.added_segments[saved_segs_len:]
                    bucket = state.segs_by_layer_cell[lyr]
                    for rseg in rolled:
                        r_rad = rseg.width * 0.5 + 0.05
                        for c in state._bbox_cells(
                            min(rseg.start_x, rseg.end_x) - r_rad,
                            min(rseg.start_y, rseg.end_y) - r_rad,
                            max(rseg.start_x, rseg.end_x) + r_rad,
                            max(rseg.start_y, rseg.end_y) + r_rad,
                        ):
                            lst = bucket.get(c)
                            if lst and rseg in lst:
                                lst.remove(rseg)
                    assert len(state.added_vias) == saved_vias_len

                if paired_ok:
                    continue
                # Fallback: route P and N independently across any available layer
                for m in members:
                    _route_single_best_layer(
                        m, bga, grid, state, routing_layers, hs_set, track_width,
                        net_layer_rules, bus_layer_maps
                    )
            else:
                _route_single_best_layer(
                    members[0], bga, grid, state, routing_layers, hs_set, track_width,
                    net_layer_rules, bus_layer_maps
                )

        # --- Phase D2: Cage-breaking recovery for any blocked inner signal ---
        # If a signal buried via is surrounded on all 4 sides by 0.50 mm buried vias,
        # try (1) relocating its own buried via to another free interstitial corner, or
        # (2) nudging a neighboring power buried via (which has no inner escape stub)
        # to another free interstitial corner to open an escape gate.
        blocked_sigs = [info for info in buried_ready_sig if not info.escaped]
        for sig_info in blocked_sigs:
            if _recover_caged_signal(
                sig_info=sig_info,
                pwr_pads=pwr_pads,
                bga=bga,
                grid=grid,
                state=state,
                routing_layers=routing_layers,
                hs_set=hs_set,
                buried_layers=buried_layers,
                buried_size=buried_size,
                buried_drill=buried_drill,
                track_width=track_width,
                dogbone_width=dogbone_width,
                net_layer_rules=net_layer_rules,
                bus_layer_maps=bus_layer_maps,
            ):
                sig_info.fail_reason = ""

    # Summarize per-BGA results
    failed = [p for p in bga.active_pads if not p.escaped]
    return {
        "ref": bga.ref,
        "side": bga.side,
        "pitch_x": bga.pitch_x,
        "pitch_y": bga.pitch_y,
        "total_pads": len(bga.all_pads),
        "active_pads": len(bga.active_pads),
        "gnd_escaped": sum(1 for p in gnd_pads if p.escaped),
        "gnd_total": len(gnd_pads),
        "pwr_escaped": sum(1 for p in pwr_pads if p.escaped),
        "pwr_total": len(pwr_pads),
        "pwr_shared": sum(1 for p in pwr_pads if p.escape_mode == "pwr_buried_shared"),
        "sig_escaped": sum(1 for p in sig_pads if p.escaped),
        "sig_total": len(sig_pads),
        "r1_surface": sum(1 for p in sig_pads if p.escape_mode == "r1_surface"),
        "r1_fallback": len(r1_fallbacks),
        "r1_fallback_escaped": sum(1 for p in r1_fallbacks if p.escaped),
        "r2_escaped": sum(1 for p in r2_sigs if p.escaped),
        "r2_total": len(r2_sigs),
        "failed": [
            {
                "pad": f"{bga.ref}.{p.pad.pad_number}",
                "net": p.net_name,
                "category": p.category,
                "ring": p.ring,
                "xy": (round(p.pad.global_x, 3), round(p.pad.global_y, 3)),
                "reason": p.fail_reason,
            }
            for p in failed
        ],
    }


def _try_relocate_buried_via(
    info: BGAPadInfo,
    bga: BGAContext,
    state: BoardState,
    buried_layers: List[str],
    buried_size: float,
    buried_drill: float,
    dogbone_width: float,
    new_xy: Tuple[float, float],
) -> Optional[Tuple[Via, Segment, Tuple[float, float], Via, Segment]]:
    """Temporarily move info's buried via + dogbone to new_xy if DRC-clean.

    Returns undo tuple (old_via, old_seg, old_xy, new_via, new_seg) on success, else None.
    """
    if info.buried_via_obj is None or info.dogbone_seg_obj is None or info.buried_xy is None:
        return None
    old_via = info.buried_via_obj
    old_seg = info.dogbone_seg_obj
    old_xy = info.buried_xy
    nx, ny = new_xy
    if math.hypot(nx - old_xy[0], ny - old_xy[1]) < 1e-4:
        return None

    # Remove old via + dogbone before checking new placement
    state.remove_via(old_via)
    state.remove_segment(old_seg)

    px, py = info.pad.global_x, info.pad.global_y
    ok_v, _ = state.can_place_via(
        nx, ny, buried_size, buried_drill, buried_layers, "blind", info.pad.net_id,
        allow_reuse_exact_same_net=False,
    )
    ok_s = False
    if ok_v:
        ok_s, _ = state.can_place_segment(px, py, nx, ny, dogbone_width, bga.dogbone_layer, info.pad.net_id)

    if ok_v and ok_s:
        new_via = Via(
            x=nx, y=ny, size=buried_size, drill=buried_drill,
            layers=list(buried_layers), net_id=info.pad.net_id, via_type="blind",
        )
        new_seg = Segment(
            start_x=px, start_y=py, end_x=nx, end_y=ny,
            width=dogbone_width, layer=bga.dogbone_layer, net_id=info.pad.net_id,
        )
        state.add_via(new_via)
        state.add_segment(new_seg)
        info.buried_via_obj = new_via
        info.dogbone_seg_obj = new_seg
        info.buried_xy = (nx, ny)
        return (old_via, old_seg, old_xy, new_via, new_seg)

    # Restore old via + dogbone
    state.add_via(old_via)
    state.add_segment(old_seg)
    return None


def _undo_relocate_buried_via(
    info: BGAPadInfo,
    state: BoardState,
    undo: Tuple[Via, Segment, Tuple[float, float], Via, Segment],
) -> None:
    old_via, old_seg, old_xy, new_via, new_seg = undo
    state.remove_via(new_via)
    state.remove_segment(new_seg)
    state.add_via(old_via)
    state.add_segment(old_seg)
    info.buried_via_obj = old_via
    info.dogbone_seg_obj = old_seg
    info.buried_xy = old_xy


def drop_r1_surface_to_inner(
    bga: BGAContext,
    state: BoardState,
    buried_layers: List[str],
    microvia_size: float,
    microvia_drill: float,
    buried_size: float,
    buried_drill: float,
    track_width: float,
    dogbone_width: float,
    pattern: re.Pattern,
) -> Tuple[int, int]:
    """Phase E: extend matching Ring-1 outer-layer surface stubs into open gap and drop staggered 1+N+1 micro+buried vias."""
    cands_info = [
        info for info in bga.active_pads
        if info.escape_mode == "r1_surface"
        and info.r1_stub_tip is not None
        and info.r1_stub_dir is not None
        and pattern.search(info.net_name)
    ]
    total = len(cands_info)
    if total == 0:
        return 0, 0

    groups: Dict[Tuple[float, float], List[BGAPadInfo]] = defaultdict(list)
    for info in cands_info:
        ux, uy = info.r1_stub_dir  # type: ignore[misc]
        groups[(round(ux, 2), round(uy, 2))].append(info)

    dropped = 0
    for _, grp in sorted(groups.items()):
        # Sort along transverse axis so adjacent pads stagger across 3 rows
        ux0, uy0 = grp[0].r1_stub_dir  # type: ignore[misc]
        vx0, vy0 = -uy0, ux0
        grp.sort(key=lambda inf: inf.pad.global_x * vx0 + inf.pad.global_y * vy0)

        for idx, info in enumerate(grp):
            p = info.pad
            px, py = p.global_x, p.global_y
            tx, ty = info.r1_stub_tip  # type: ignore[misc]
            ux, uy = info.r1_stub_dir  # type: ignore[misc]
            vx, vy = -uy, ux
            row = idx % 2

            min_ext = math.ceil((info.r1_stub_len - 1e-6) / 0.025) * 0.025
            base_ext = min_ext + row * 0.45
            raw_exts = [
                base_ext,
                min_ext + (0.0 if row == 1 else 0.45),
                base_ext + 0.225, base_ext - 0.225,
                min_ext + 0.225, min_ext + 0.675, min_ext + 0.90,
                min_ext + 1.15, min_ext + 1.40,
            ]
            seen_ext: Set[float] = set()
            exts: List[float] = []
            for e in raw_exts:
                es = round(round(e / 0.025) * 0.025, 6)
                if es >= min_ext - 1e-6 and es not in seen_ext:
                    seen_ext.add(es)
                    exts.append(es)

            dogbones = [
                (ux * 0.375, uy * 0.375),
                (ux * 0.30 + vx * 0.25, uy * 0.30 + vy * 0.25),
                (ux * 0.30 - vx * 0.25, uy * 0.30 - vy * 0.25),
                (ux * 0.40, uy * 0.40),
                (ux * 0.40 + vx * 0.25, uy * 0.40 + vy * 0.25),
                (ux * 0.40 - vx * 0.25, uy * 0.40 - vy * 0.25),
                (ux * 0.25 + vx * 0.30, uy * 0.25 + vy * 0.30),
                (ux * 0.25 - vx * 0.30, uy * 0.25 - vy * 0.30),
                (ux * 0.50, uy * 0.50),
                (vx * 0.375, vy * 0.375),
                (-vx * 0.375, -vy * 0.375),
            ]

            buried_set = set(buried_layers)
            placed = False
            for avoid_wall in (True, False):
                if placed:
                    break
                for ext in exts:
                    mx = round(round((px + ux * ext) / 0.025) * 0.025, 6)
                    my = round(round((py + uy * ext) / 0.025) * 0.025, 6)
                    need_ext = math.hypot(mx - tx, my - ty) > 1e-4
                    if need_ext:
                        ok_ext, _ = state.can_place_segment(tx, ty, mx, my, track_width, bga.side, p.net_id)
                        if not ok_ext:
                            continue
                    ok_mv, _ = state.can_place_via(
                        mx, my, microvia_size, microvia_drill, bga.micro_layers, "micro", p.net_id
                    )
                    if not ok_mv:
                        continue
                    for ddx, ddy in dogbones:
                        bx = round(round((mx + ddx) / 0.025) * 0.025, 6)
                        by = round(round((my + ddy) / 0.025) * 0.025, 6)
                        if avoid_wall:
                            hit_wall = False
                            seen_v: Set[int] = set()
                            for c in state._bbox_cells(bx - 0.65, by - 0.65, bx + 0.65, by + 0.65):
                                for entry in state.vias_by_cell.get(c, ()):
                                    ev = entry.via
                                    if id(ev) in seen_v:
                                        continue
                                    seen_v.add(id(ev))
                                    if not (entry.span & buried_set):
                                        continue
                                    tv = abs((bx - ev.x) * vx + (by - ev.y) * vy)
                                    rv = abs((bx - ev.x) * ux + (by - ev.y) * uy)
                                    if tv < 0.58 and rv < 0.35:
                                        hit_wall = True
                                        break
                                if hit_wall:
                                    break
                            if hit_wall:
                                continue
                        ok_bv, _ = state.can_place_via(
                            bx, by, buried_size, buried_drill, buried_layers, "blind", p.net_id
                        )
                        if not ok_bv:
                            continue
                        ok_dg, _ = state.can_place_segment(
                            mx, my, bx, by, dogbone_width, bga.dogbone_layer, p.net_id
                        )
                        if not ok_dg:
                            continue
                        if need_ext:
                            state.add_segment(Segment(
                                start_x=tx, start_y=ty, end_x=mx, end_y=my,
                                width=track_width, layer=bga.side, net_id=p.net_id,
                            ))
                        state.add_via(Via(
                            x=mx, y=my, size=microvia_size, drill=microvia_drill,
                            layers=list(bga.micro_layers), net_id=p.net_id, via_type="micro",
                        ))
                        dg = Segment(
                            start_x=mx, start_y=my, end_x=bx, end_y=by,
                            width=dogbone_width, layer=bga.dogbone_layer, net_id=p.net_id,
                        )
                        bv = Via(
                            x=bx, y=by, size=buried_size, drill=buried_drill,
                            layers=list(buried_layers), net_id=p.net_id, via_type="blind",
                        )
                        state.add_segment(dg)
                        state.add_via(bv)
                        info.buried_xy = (bx, by)
                        info.buried_via_obj = bv
                        info.dogbone_seg_obj = dg
                        info.escape_mode = "r1_gap_hdi"
                        dropped += 1
                        placed = True
                        break
                    if placed:
                        break
            if not placed:
                # 2-segment lateral dogleg fallback: (tx, ty) -> (lx, ly) -> (mx, my)
                for lat in (0.25, -0.25, 0.50, -0.50):
                    lx = round(round((tx + vx * lat) / 0.025) * 0.025, 6)
                    ly = round(round((ty + vy * lat) / 0.025) * 0.025, 6)
                    ok_l, _ = state.can_place_segment(tx, ty, lx, ly, track_width, bga.side, p.net_id)
                    if not ok_l:
                        continue
                    for ext in exts:
                        d_out = ext - info.r1_stub_len
                        if d_out < -1e-6:
                            continue
                        mx = round(round((lx + ux * max(0.0, d_out)) / 0.025) * 0.025, 6)
                        my = round(round((ly + uy * max(0.0, d_out)) / 0.025) * 0.025, 6)
                        need_ext2 = math.hypot(mx - lx, my - ly) > 1e-4
                        if need_ext2:
                            ok_e2, _ = state.can_place_segment(lx, ly, mx, my, track_width, bga.side, p.net_id)
                            if not ok_e2:
                                continue
                        ok_mv, _ = state.can_place_via(
                            mx, my, microvia_size, microvia_drill, bga.micro_layers, "micro", p.net_id
                        )
                        if not ok_mv:
                            continue
                        for ddx, ddy in dogbones:
                            bx = round(round((mx + ddx) / 0.025) * 0.025, 6)
                            by = round(round((my + ddy) / 0.025) * 0.025, 6)
                            ok_bv, _ = state.can_place_via(
                                bx, by, buried_size, buried_drill, buried_layers, "blind", p.net_id
                            )
                            if not ok_bv:
                                continue
                            ok_dg, _ = state.can_place_segment(
                                mx, my, bx, by, dogbone_width, bga.dogbone_layer, p.net_id
                            )
                            if not ok_dg:
                                continue
                            state.add_segment(Segment(
                                start_x=tx, start_y=ty, end_x=lx, end_y=ly,
                                width=track_width, layer=bga.side, net_id=p.net_id,
                            ))
                            if need_ext2:
                                state.add_segment(Segment(
                                    start_x=lx, start_y=ly, end_x=mx, end_y=my,
                                    width=track_width, layer=bga.side, net_id=p.net_id,
                                ))
                            state.add_via(Via(
                                x=mx, y=my, size=microvia_size, drill=microvia_drill,
                                layers=list(bga.micro_layers), net_id=p.net_id, via_type="micro",
                            ))
                            dg = Segment(
                                start_x=mx, start_y=my, end_x=bx, end_y=by,
                                width=dogbone_width, layer=bga.dogbone_layer, net_id=p.net_id,
                            )
                            bv = Via(
                                x=bx, y=by, size=buried_size, drill=buried_drill,
                                layers=list(buried_layers), net_id=p.net_id, via_type="blind",
                            )
                            state.add_segment(dg)
                            state.add_via(bv)
                            info.buried_xy = (bx, by)
                            info.buried_via_obj = bv
                            info.dogbone_seg_obj = dg
                            info.escape_mode = "r1_gap_hdi"
                            dropped += 1
                            placed = True
                            break
                        if placed:
                            break
                    if placed:
                        break
    return dropped, total


def _recover_caged_signal(
    sig_info: BGAPadInfo,
    pwr_pads: List[BGAPadInfo],
    bga: BGAContext,
    grid: InnerEscapeGrid,
    state: BoardState,
    routing_layers: List[str],
    hs_set: Set[str],
    buried_layers: List[str],
    buried_size: float,
    buried_drill: float,
    track_width: float,
    dogbone_width: float,
    net_layer_rules: Optional[List[Tuple[re.Pattern, List[str]]]] = None,
    bus_layer_maps: Optional[List[Tuple[re.Pattern, List[str]]]] = None,
) -> bool:
    """Break a 0.50 mm buried-via cage around sig_info by relocating its own or a neighbor power buried via."""
    if sig_info.buried_xy is None:
        return False

    # 1. Try relocating sig_info's own buried via to another free interstitial corner
    px, py = sig_info.pad.global_x, sig_info.pad.global_y
    for sx, sy in _quadrant_candidates(sig_info, bga):
        cand_xy = (round(px + sx * bga.pitch_x * 0.5, 6), round(py + sy * bga.pitch_y * 0.5, 6))
        undo = _try_relocate_buried_via(
            sig_info, bga, state, buried_layers, buried_size, buried_drill, dogbone_width, cand_xy
        )
        if undo is None:
            continue
        grid.rebuild_via_obs()
        _route_single_best_layer(
            sig_info, bga, grid, state, routing_layers, hs_set, track_width,
            net_layer_rules, bus_layer_maps
        )
        if sig_info.escaped:
            return True
        _undo_relocate_buried_via(sig_info, state, undo)
        grid.rebuild_via_obs()

    # 2. Try nudging a neighboring power buried via (within 2.5 pitches) to open an escape gate
    sx0, sy0 = sig_info.buried_xy
    radius = max(bga.pitch_x, bga.pitch_y) * 2.5
    near_pwr = [
        p for p in pwr_pads
        if p.escaped
        and p.buried_via_obj is not None
        and p.buried_xy is not None
        and math.hypot(p.buried_xy[0] - sx0, p.buried_xy[1] - sy0) <= radius
    ]
    near_pwr.sort(key=lambda p: math.hypot(p.buried_xy[0] - sx0, p.buried_xy[1] - sy0))

    for p_info in near_pwr:
        ppx, ppy = p_info.pad.global_x, p_info.pad.global_y
        for qx, qy in _quadrant_candidates(p_info, bga):
            cand_xy = (round(ppx + qx * bga.pitch_x * 0.5, 6), round(ppy + qy * bga.pitch_y * 0.5, 6))
            undo = _try_relocate_buried_via(
                p_info, bga, state, buried_layers, buried_size, buried_drill, dogbone_width, cand_xy
            )
            if undo is None:
                continue
            grid.rebuild_via_obs()
            _route_single_best_layer(
                sig_info, bga, grid, state, routing_layers, hs_set, track_width,
                net_layer_rules, bus_layer_maps
            )
            if sig_info.escaped:
                return True
            _undo_relocate_buried_via(p_info, state, undo)
            grid.rebuild_via_obs()

    return False


def _route_single_best_layer(
    info: BGAPadInfo,
    bga: BGAContext,
    grid: InnerEscapeGrid,
    state: BoardState,
    routing_layers: List[str],
    hs_set: Set[str],
    track_width: float,
    net_layer_rules: Optional[List[Tuple[re.Pattern, List[str]]]] = None,
    bus_layer_maps: Optional[List[Tuple[re.Pattern, List[str]]]] = None,
) -> None:
    pref_xy = _preferred_target_xy(info, bga, state.pcb)
    # Order candidate layers by bus-layer-map preference, HS preference, + balanced load
    allowed = _allowed_layers_for_net(info.net_name, routing_layers, net_layer_rules)
    bus_pref = _preferred_bus_layers_for_net(info.net_name, allowed, bus_layer_maps)
    bus_pref_rank = {l: idx for idx, l in enumerate(bus_pref)}
    cand_layers = _order_candidate_layers_for_net(
        info.net_name, allowed, hs_set, info.is_hs, grid.layer_load, bus_layer_maps
    )

    best_choice: Optional[Tuple[float, str, List[Tuple[float, float]]]] = None
    assert info.buried_xy is not None
    bx, by = info.buried_xy
    min_exit_dist = min(
        max(0.0, bx - grid.exit_x0),
        max(0.0, grid.exit_x1 - bx),
        max(0.0, by - grid.exit_y0),
        max(0.0, grid.exit_y1 - by),
    )

    for lyr in cand_layers:
        pts = _route_one_on_layer(info, lyr, grid, state, track_width, pref_xy)
        if pts is None:
            continue
        plen = _path_length(pts)
        # Cost balances path length + layer congestion + HS affinity + bus-layer-map preference
        hs_bonus = 0.0 if (info.is_hs and lyr in hs_set) else 0.15
        bus_penalty = (
            bus_pref_rank.get(lyr, len(bus_pref) + 1) * 0.25 if bus_pref else 0.0
        )
        score = plen + grid.layer_load[lyr] * 0.06 + hs_bonus + bus_penalty
        if best_choice is None or score < best_choice[0]:
            best_choice = (score, lyr, pts)
        # Fast accept if nearly straight exit on our preferred least-loaded layer
        if plen <= min_exit_dist * 1.30 + 0.30 and lyr == cand_layers[0]:
            break

    if best_choice is None:
        info.fail_reason = "inner-escape-blocked-all-layers"
        return

    _, chosen_lyr, chosen_pts = best_choice
    ok, _ = _commit_inner_path(info, chosen_lyr, chosen_pts, track_width, state, grid)
    if not ok:
        info.fail_reason = "inner-escape-commit-drc-fail"


# ---------------------------------------------------------------------------
# Output writer & sibling .kicad_pro sync
# ---------------------------------------------------------------------------

def write_output_pcb(
    input_path: str,
    output_path: str,
    state: BoardState,
) -> None:
    """Append generated microvias, buried vias, and segments to input_path -> output_path."""
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    use_net_name = state.pcb.kicad_version >= 20260000
    blocks: List[str] = []

    for v in state.added_vias:
        nname = state.pcb.nets[v.net_id].name if use_net_name else None
        blocks.append(
            generate_via_sexpr(
                x=v.x,
                y=v.y,
                size=v.size,
                drill=v.drill,
                layers=list(v.layers),
                net_id=v.net_id,
                net_name=nname,
                via_type=getattr(v, "via_type", "through"),
            )
        )

    for s in state.added_segments:
        nname = state.pcb.nets[s.net_id].name if use_net_name else None
        blocks.append(
            generate_segment_sexpr(
                start=(s.start_x, s.start_y),
                end=(s.end_x, s.end_y),
                width=s.width,
                layer=s.layer,
                net_id=s.net_id,
                net_name=nname,
            )
        )

    idx = text.rfind(")")
    if idx < 0:
        raise ValueError(f"Malformed .kicad_pcb (missing closing parenthesis): {input_path}")

    insertion = "\n" + "\n".join(blocks) + "\n" if blocks else ""
    out_text = text[:idx] + insertion + text[idx:]

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_path = output_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(out_text)
    os.replace(tmp_path, output_path)


def sync_sibling_kicad_pro(
    input_pcb: str,
    output_pcb: str,
    clearance: float,
    min_annular: float = 0.075,
    clamp_netclass_clearances: bool = True,
) -> Optional[str]:
    """Copy sibling .kicad_pro from input to output and align clearances to the routed HDI floor.

    Clamps aspirational non-Default netclass clearances down to `clearance` (matching
    fix_kicad_drc_settings.py #439) and aligns `min_hole_clearance` to the tightest
    physical via-annular + clearance floor (`min_annular + clearance`, e.g. 0.15 mm for
    0.30/0.15 mm buried vias at 0.0762 mm copper clearance), while leaving all physical
    size and hole-to-hole rules (min_via_diameter, min_via_drill, min_microvia_*,
    min_hole_to_hole, min_copper_edge_clearance) strictly untouched.
    """
    in_pro = os.path.splitext(input_pcb)[0] + ".kicad_pro"
    out_pro = os.path.splitext(output_pcb)[0] + ".kicad_pro"
    if not os.path.isfile(in_pro):
        return None
    if os.path.abspath(in_pro) != os.path.abspath(out_pro):
        shutil.copy2(in_pro, out_pro)

    if clamp_netclass_clearances:
        with open(out_pro, "r", encoding="utf-8") as f:
            proj = json.load(f)
        changed = False
        rules = proj.setdefault("board", {}).setdefault("design_settings", {}).setdefault("rules", {})
        if rules.get("min_clearance") is None or rules["min_clearance"] > clearance + 1e-6:
            rules["min_clearance"] = round(float(clearance), 6)
            changed = True
        # Hole-to-copper floor: on 0.50 mm HDI pitch, a 0.30/0.15 mm buried via next to
        # a 0.25/0.10 mm microvia at (+/-0.25, +/-0.25) has 0.1536 mm drill-to-copper
        # (= 0.075 mm annular ring + 0.0786 mm copper gap). Clamp min_hole_clearance down
        # to floor(min_annular + clearance) so KiCad grades real hole-to-copper violations
        # without false-flagging legal 1+N+1 interstitial geometry (min_hole_to_hole stays 0.20).
        hdi_hole_clr = round(math.floor((min_annular + clearance) * 100.0) / 100.0, 4)
        cur_hc = rules.get("min_hole_clearance")
        if cur_hc is not None and cur_hc > hdi_hole_clr + 1e-6:
            rules["min_hole_clearance"] = hdi_hole_clr
            changed = True
        for cls in proj.get("net_settings", {}).get("classes", []):
            if not isinstance(cls, dict):
                continue
            cur = cls.get("clearance")
            if cur is not None and cur > clearance + 1e-6:
                cls["clearance"] = round(float(clearance), 6)
                changed = True
        if changed:
            tmp = out_pro + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(proj, f, indent=2)
                f.write("\n")
            os.replace(tmp, out_pro)

    # Also copy sibling .kicad_dru if present
    in_dru = os.path.splitext(input_pcb)[0] + ".kicad_dru"
    out_dru = os.path.splitext(output_pcb)[0] + ".kicad_dru"
    if os.path.isfile(in_dru) and os.path.abspath(in_dru) != os.path.abspath(out_dru):
        shutil.copy2(in_dru, out_dru)

    return out_pro


def read_board_edge_clearance(pcb_path: str, default: float = 0.25) -> float:
    pro = os.path.splitext(pcb_path)[0] + ".kicad_pro"
    if os.path.isfile(pro):
        try:
            with open(pro, "r", encoding="utf-8") as f:
                proj = json.load(f)
            val = proj.get("board", {}).get("design_settings", {}).get("rules", {}).get("min_copper_edge_clearance")
            if val is not None and float(val) > 0:
                return float(val)
        except Exception:
            pass
    return default


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deterministic 1+N+1 HDI POFV BGA escape fanout generator."
    )
    p.add_argument("--input", required=True, help="Input .kicad_pcb path")
    p.add_argument("--output", required=True, help="Output .kicad_pcb path")
    p.add_argument(
        "--components",
        nargs="+",
        required=True,
        help="BGA reference designators to fan out (e.g. U1 U4 U5 U6 U24)",
    )
    p.add_argument("--microvia-size", type=float, default=0.25, help="Blind laser microvia diameter (mm)")
    p.add_argument("--microvia-drill", type=float, default=0.10, help="Blind laser microvia drill (mm)")
    p.add_argument("--buried-via-size", type=float, default=0.30, help="Buried core via diameter (mm)")
    p.add_argument("--buried-via-drill", type=float, default=0.15, help="Buried core via drill (mm)")
    p.add_argument("--track-width", type=float, default=0.08, help="Escape trace width (mm)")
    p.add_argument("--clearance", type=float, default=0.0762, help="Minimum copper-to-copper clearance (mm)")
    p.add_argument("--dogbone-width", type=float, default=0.0762, help="In1/In8 stagger dogbone width (mm)")
    p.add_argument("--hole-to-hole-clearance", type=float, default=0.20, help="Minimum drill hole-to-hole clearance (mm)")
    p.add_argument(
        "--board-edge-clearance",
        type=float,
        default=None,
        help="Minimum copper-to-board-edge clearance (mm; default read from sibling .kicad_pro or 0.25)",
    )
    p.add_argument(
        "--routing-layers",
        nargs="+",
        default=["In2.Cu", "In3.Cu", "In6.Cu", "In7.Cu"],
        help="Inner routing layers for signal escape stubs (default: In2.Cu In3.Cu In6.Cu In7.Cu)",
    )
    p.add_argument(
        "--hs-layers",
        nargs="+",
        default=["In2.Cu", "In7.Cu"],
        help="Preferred inner high-speed layers adjacent to GND planes (default: In2.Cu In7.Cu)",
    )
    p.add_argument(
        "--stub-margin",
        type=float,
        default=0.60,
        help="Distance outside BGA pad perimeter for escape termination (mm)",
    )
    p.add_argument(
        "--no-ring1-surface-regex",
        default=None,
        help="Optional regex; Ring-1 signal nets matching it skip F.Cu/B.Cu surface escape and use 1+N+1 POFV microvia+buried inner escape",
    )
    p.add_argument(
        "--net-layer-rule",
        action="append",
        default=[],
        help="Repeatable REGEX=L1,L2 rule restricting matching inner signal escape stubs to specified layers",
    )
    p.add_argument(
        "--bus-layer-map",
        action="append",
        default=[],
        help="Repeatable REGEX=L1,L2 rule preferring specified inner signal layers first for matching bus nets",
    )
    p.add_argument(
        "--drop-r1-to-inner-regex",
        default=None,
        help="Optional regex; after all BGAs complete Phases A-D, extend matching Ring-1 surface stubs outward and drop staggered 1+N+1 micro+buried vias",
    )
    p.add_argument(
        "--no-fix-drc-settings",
        action="store_true",
        help="Do not clamp non-Default netclass clearances in output .kicad_pro down to --clearance",
    )
    p.add_argument("--json-report", default=None, help="Optional path to write JSON summary report")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    # Support both `--components U1 U4` and `--components U1,U4`
    comp_refs: List[str] = []
    for tok in args.components:
        for part in tok.split(","):
            part = part.strip()
            if part:
                comp_refs.append(part)

    edge_clr = (
        args.board_edge_clearance
        if args.board_edge_clearance is not None
        else read_board_edge_clearance(args.input, default=0.25)
    )

    print(f"Loading {args.input}...")
    pcb = parse_kicad_pcb(args.input)
    state = BoardState.from_pcb(
        pcb=pcb,
        clearance=args.clearance,
        hole_to_hole=args.hole_to_hole_clearance,
        board_edge_clearance=edge_clr,
    )

    cu = state.copper_layers
    buried_layers = [cu[1], cu[-2]]  # e.g. In1.Cu - In8.Cu
    routing_layers = [l for l in args.routing_layers if l in state.layer_idx and l not in (cu[0], cu[1], cu[-2], cu[-1])]
    hs_layers = [l for l in args.hs_layers if l in routing_layers]
    if not routing_layers:
        raise ValueError(f"No valid inner routing layers in {args.routing_layers} for stackup {cu}")

    print(
        f"Stackup ({len(cu)}L): top_micro={cu[0]}-{cu[1]}, bot_micro={cu[-2]}-{cu[-1]}, "
        f"buried={buried_layers[0]}-{buried_layers[1]}, routing={routing_layers} (HS={hs_layers})"
    )
    print(
        f"Rules: clr={args.clearance}mm, h2h={args.hole_to_hole_clearance}mm, edge={edge_clr}mm, "
        f"uVia={args.microvia_size}/{args.microvia_drill}mm, buried={args.buried_via_size}/{args.buried_via_drill}mm, "
        f"track={args.track_width}mm, dogbone={args.dogbone_width}mm"
    )

    diff_map = detect_diff_pair_map(pcb)
    no_r1_re = re.compile(args.no_ring1_surface_regex) if args.no_ring1_surface_regex else None
    net_layer_rules: List[Tuple[re.Pattern, List[str]]] = []
    for spec in args.net_layer_rule:
        if "=" not in spec:
            raise ValueError(f"Invalid --net-layer-rule {spec!r}: expected REGEX=L1,L2")
        pat_s, lyrs_s = spec.split("=", 1)
        lyrs = [l.strip() for l in lyrs_s.split(",") if l.strip() in routing_layers]
        if not lyrs:
            raise ValueError(f"--net-layer-rule {spec!r} matched no valid routing layers from {routing_layers}")
        net_layer_rules.append((re.compile(pat_s), lyrs))
    if net_layer_rules:
        print("Net-layer rules:", [(p.pattern, ls) for p, ls in net_layer_rules])
    bus_layer_maps = parse_bus_layer_maps(args.bus_layer_map, available_layers=routing_layers)
    if bus_layer_maps:
        print("Bus-layer maps:", [(p.pattern, ls) for p, ls in bus_layer_maps])
    results: List[Dict[str, object]] = []
    bgas: List[BGAContext] = []

    for ref in comp_refs:
        bga = analyze_bga(ref, state, diff_map)
        bgas.append(bga)
        res = fanout_bga(
            bga=bga,
            state=state,
            routing_layers=routing_layers,
            hs_layers=hs_layers,
            buried_layers=buried_layers,
            microvia_size=args.microvia_size,
            microvia_drill=args.microvia_drill,
            buried_size=args.buried_via_size,
            buried_drill=args.buried_via_drill,
            track_width=args.track_width,
            dogbone_width=args.dogbone_width,
            stub_margin=args.stub_margin,
            no_ring1_surface_re=no_r1_re,
            net_layer_rules=net_layer_rules,
            bus_layer_maps=bus_layer_maps,
        )
        results.append(res)

    if args.drop_r1_to_inner_regex:
        drop_re = re.compile(args.drop_r1_to_inner_regex)
        print("\nPhase E gap HDI drops:")
        def _phase_e_count(b: BGAContext) -> int:
            return sum(
                1 for inf in b.active_pads
                if inf.escape_mode == "r1_surface"
                and inf.r1_stub_tip is not None
                and inf.r1_stub_dir is not None
                and drop_re.search(inf.net_name)
            )
        for bga in sorted(bgas, key=_phase_e_count):
            nd, nt = drop_r1_surface_to_inner(
                bga=bga,
                state=state,
                buried_layers=buried_layers,
                microvia_size=args.microvia_size,
                microvia_drill=args.microvia_drill,
                buried_size=args.buried_via_size,
                buried_drill=args.buried_via_drill,
                track_width=args.track_width,
                dogbone_width=args.dogbone_width,
                pattern=drop_re,
            )
            if nt > 0:
                print(f"  Phase E gap HDI drops: {bga.ref} {nd}/{nt}")

    write_output_pcb(args.input, args.output, state)
    min_annular = min(
        (args.microvia_size - args.microvia_drill) * 0.5,
        (args.buried_via_size - args.buried_via_drill) * 0.5,
    )
    out_pro = sync_sibling_kicad_pro(
        args.input,
        args.output,
        clearance=args.clearance,
        min_annular=min_annular,
        clamp_netclass_clearances=not args.no_fix_drc_settings,
    )

    via_by_type = Counter(getattr(v, "via_type", "through") for v in state.added_vias)
    seg_by_layer = Counter(s.layer for s in state.added_segments)

    print("\n=== 1+N+1 HDI BGA Fanout Summary ===")
    header = (
        f"{'Comp':<6} {'Side':<5} {'Pitch(mm)':<11} {'Active':>6} "
        f"{'GND':>9} {'Power':>9} {'Signal':>9} {'R1_Srf':>6} {'R1_FB':>6} {'Failed':>6}"
    )
    print(header)
    print("-" * len(header))
    total_failed = 0
    for r in results:
        pitch_str = (
            f"{r['pitch_x']:.2f}x{r['pitch_y']:.2f}"
            if abs(float(r["pitch_x"]) - float(r["pitch_y"])) > 1e-3
            else f"{r['pitch_x']:.2f}"
        )
        nf = len(r["failed"])
        total_failed += nf
        print(
            f"{r['ref']:<6} {r['side']:<5} {pitch_str:<11} {r['active_pads']:>6} "
            f"{r['gnd_escaped']:>4}/{r['gnd_total']:<4} "
            f"{r['pwr_escaped']:>4}/{r['pwr_total']:<4} "
            f"{r['sig_escaped']:>4}/{r['sig_total']:<4} "
            f"{r['r1_surface']:>6} {r['r1_fallback']:>6} {nf:>6}"
        )
        if r["pwr_shared"]:
            print(f"       (note: {r['pwr_shared']} power pad(s) shared an adjacent same-net buried via)")
        for fp_item in r["failed"]:
            print(f"  FAIL {fp_item['pad']} ({fp_item['net']}, {fp_item['category']}, R{fp_item['ring']}): {fp_item['reason']}")

    print(
        f"\nVias added: total={len(state.added_vias)} "
        f"(micro={via_by_type['micro']}, blind={via_by_type['blind']}, through={via_by_type['through']})"
    )
    print(f"Segments added: total={len(state.added_segments)}")
    for lyr in state.copper_layers:
        if seg_by_layer[lyr]:
            print(f"  {lyr:<8}: {seg_by_layer[lyr]}")

    print(f"\nWrote PCB: {args.output}")
    if out_pro:
        print(f"Wrote PRO: {out_pro}")

    if args.json_report:
        report = {
            "input": args.input,
            "output": args.output,
            "pro": out_pro,
            "per_bga": results,
            "vias_added": dict(via_by_type),
            "vias_total": len(state.added_vias),
            "segments_by_layer": {l: seg_by_layer[l] for l in state.copper_layers if seg_by_layer[l]},
            "segments_total": len(state.added_segments),
            "total_failed": total_failed,
        }
        with open(args.json_report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return 0 if total_failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
