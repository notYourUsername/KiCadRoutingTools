"""Concentric HDI microvia snapping for 1+N+1 stackups.

In 1+N+1 HDI routing, a grid-routed laser microvia (F.Cu-In1.Cu or InN-1.Cu-B.Cu)
can land slightly off-center (e.g. 0.01-0.05 mm) from a same-net buried core via
(In1.Cu-InN-1.Cu) due to grid quantization. Snapping the microvia onto the exact
buried via center (and moving attached same-net segment endpoints) keeps stacked
microvia-on-buried-via structures strictly concentric for clean fab DFM/DRC.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from kicad_parser import sort_copper_layers, via_layer_span
except ImportError:
    sort_copper_layers = None
    via_layer_span = None


def _ordered_copper_layers(copper_layers: Sequence[str]) -> List[str]:
    if not copper_layers:
        return []
    if sort_copper_layers is not None:
        ordered = sort_copper_layers(copper_layers)
        if ordered:
            return ordered
    return list(copper_layers)


def _via_span_set(v, cu: List[str]) -> frozenset:
    vtype = getattr(v, "via_type", "through")
    vl = getattr(v, "layers", None)
    if vtype == "through" or not vl or len(vl) < 2:
        return frozenset(cu)
    if via_layer_span is not None:
        return frozenset(via_layer_span(v, cu))
    return frozenset((vl[0], vl[1]))


def _pad_hits_span(pad, cu: List[str], span: frozenset) -> bool:
    players = getattr(pad, "layers", None) or ()
    for pl in players:
        if pl == "*.Cu":
            return True
        if pl in span:
            return True
    return False


def snap_concentric_hdi_microvias(
    vias: Iterable,
    segments: Iterable,
    copper_layers: Sequence[str],
    tol_mm: float = 0.08,
    seg_tol_mm: float = 0.005,
    target_vias: Optional[Iterable] = None,
    pads: Optional[Iterable] = None,
    clearance_mm: float = 0.0762,
) -> Dict[str, int]:
    """Snap slightly off-center same-net HDI microvias onto nearest buried core vias.

    Args:
        vias: Candidate vias whose microvias may be mutated in place.
        segments: Candidate segments whose attached endpoints may be mutated in place.
        copper_layers: Physical stackup copper layers (at least 4 layers for 1+N+1).
        tol_mm: Maximum distance (mm) from a microvia to a same-net buried via to snap.
            Defaults to 0.08 mm (< 0.125 mm drill overlap, catches 0.05*sqrt(2)=0.0707 mm
            diagonal grid-step offsets). Distances <= 0.001 mm are already concentric.
        seg_tol_mm: Maximum distance (mm) from a segment endpoint to the old microvia
            position for the endpoint to move with the snapped microvia.
        target_vias: Optional iterable of vias to search for buried-via snap targets
            (and opposite-side/foreign-via collision checks). Defaults to `vias`.
        pads: Optional iterable of Pad objects; if given, refuses to snap if moving
            onto `(bx, by)` would violate `0.5 * mv_dia + clearance_mm` against any
            foreign-net pad on `mv`'s microvia span.
        clearance_mm: Minimum copper-to-copper clearance (mm) enforced against foreign
            vias (and optional pads) on the microvia's layer span. Defaults to 0.0762 mm.

    Returns:
        Dict with {"snapped_vias": int, "moved_endpoints": int}.
    """
    cu = _ordered_copper_layers(copper_layers)
    if len(cu) < 4:
        return {"snapped_vias": 0, "moved_endpoints": 0}

    top_micro_span = frozenset((cu[0], cu[1]))
    bot_micro_span = frozenset((cu[-2], cu[-1]))
    buried_span = frozenset((cu[1], cu[-2]))

    via_list = list(vias) if vias is not None else []
    target_list = list(target_vias) if target_vias is not None else via_list
    seg_list = list(segments) if segments is not None else []
    pad_list = list(pads) if pads is not None else []

    # Deduplicated union of all known vias for collision & double-sided-stack checks
    all_vias: List = []
    seen_ids = set()
    for v in target_list:
        vid = id(v)
        if vid not in seen_ids:
            seen_ids.add(vid)
            all_vias.append(v)
    for v in via_list:
        vid = id(v)
        if vid not in seen_ids:
            seen_ids.add(vid)
            all_vias.append(v)

    # Collect buried core vias keyed by net_id
    buried_by_net: Dict[int, List[Tuple[float, float]]] = {}
    for v in target_list:
        vl = getattr(v, "layers", None)
        if not vl or len(vl) < 2:
            continue
        if frozenset((vl[0], vl[1])) == buried_span:
            buried_by_net.setdefault(v.net_id, []).append((float(v.x), float(v.y)))

    if not buried_by_net:
        return {"snapped_vias": 0, "moved_endpoints": 0}

    # Precompute each via's exact copper layer span and microvia side
    all_via_spans = [_via_span_set(v, cu) for v in all_vias]
    all_via_raw_spans = []
    for v in all_vias:
        vl = getattr(v, "layers", None)
        all_via_raw_spans.append(frozenset((vl[0], vl[1])) if (vl and len(vl) >= 2) else frozenset())

    # Index segments by net_id for fast lookup
    segs_by_net: Dict[int, List] = {}
    for s in seg_list:
        segs_by_net.setdefault(s.net_id, []).append(s)

    snapped_vias = 0
    moved_endpoints = 0
    min_snap_d = 0.001
    opp_stack_tol = 0.005

    for mv in via_list:
        vl = getattr(mv, "layers", None)
        if not vl or len(vl) < 2:
            continue
        mv_span = frozenset((vl[0], vl[1]))
        if mv_span != top_micro_span and mv_span != bot_micro_span:
            continue

        targets = buried_by_net.get(mv.net_id)
        if not targets:
            continue

        old_x = float(mv.x)
        old_y = float(mv.y)
        best_d = float("inf")
        best_xy: Optional[Tuple[float, float]] = None
        for bx, by in targets:
            d = math.hypot(old_x - bx, old_y - by)
            if d < best_d:
                best_d = d
                best_xy = (bx, by)

        if best_xy is None or not (min_snap_d < best_d <= tol_mm):
            continue

        new_x, new_y = best_xy
        opp_span = bot_micro_span if mv_span == top_micro_span else top_micro_span
        mv_dia = float(getattr(mv, "size", 0.0) or 0.25)

        # Guard 1: double-sided-stack guard (refuse if an opposite-side microvia
        # already sits at (new_x, new_y) within 0.005 mm).
        # Guard 2: foreign-via copper clash guard on mv_span.
        blocked = False
        for ov, ov_span, ov_raw in zip(all_vias, all_via_spans, all_via_raw_spans):
            if ov is mv:
                continue
            ox = float(ov.x)
            oy = float(ov.y)
            dist = math.hypot(ox - new_x, oy - new_y)
            if ov_raw == opp_span and dist <= opp_stack_tol:
                blocked = True
                break
            if getattr(ov, "net_id", None) != mv.net_id and (ov_span & mv_span):
                ov_dia = float(getattr(ov, "size", 0.0) or 0.30)
                if dist < 0.5 * (mv_dia + ov_dia) + clearance_mm - 1e-6:
                    blocked = True
                    break
        if blocked:
            continue

        # Guard 3 (optional): foreign-pad copper clash guard on mv_span
        if pad_list:
            mv_r = 0.5 * mv_dia + clearance_mm - 1e-6
            for pad in pad_list:
                if getattr(pad, "net_id", None) == mv.net_id:
                    continue
                if not _pad_hits_span(pad, cu, mv_span):
                    continue
                px = float(getattr(pad, "global_x", 0.0))
                py = float(getattr(pad, "global_y", 0.0))
                hw = 0.5 * float(getattr(pad, "size_x", 0.0))
                hh = 0.5 * float(getattr(pad, "size_y", 0.0))
                dx = max(abs(new_x - px) - hw, 0.0)
                dy = max(abs(new_y - py) - hh, 0.0)
                if math.hypot(dx, dy) < mv_r:
                    blocked = True
                    break
            if blocked:
                continue

        mv.x = new_x
        mv.y = new_y
        snapped_vias += 1

        for seg in segs_by_net.get(mv.net_id, ()):
            slayer = getattr(seg, "layer", None)
            if slayer and slayer not in mv_span:
                continue
            if hasattr(seg, "start_x") and hasattr(seg, "end_x"):
                if math.hypot(seg.start_x - old_x, seg.start_y - old_y) <= seg_tol_mm:
                    seg.start_x = new_x
                    seg.start_y = new_y
                    moved_endpoints += 1
                if math.hypot(seg.end_x - old_x, seg.end_y - old_y) <= seg_tol_mm:
                    seg.end_x = new_x
                    seg.end_y = new_y
                    moved_endpoints += 1
            elif hasattr(seg, "start") and hasattr(seg, "end"):
                sx, sy = seg.start
                if math.hypot(sx - old_x, sy - old_y) <= seg_tol_mm:
                    seg.start = (new_x, new_y)
                    moved_endpoints += 1
                ex, ey = seg.end
                if math.hypot(ex - old_x, ey - old_y) <= seg_tol_mm:
                    seg.end = (new_x, new_y)
                    moved_endpoints += 1

    return {"snapped_vias": snapped_vias, "moved_endpoints": moved_endpoints}
