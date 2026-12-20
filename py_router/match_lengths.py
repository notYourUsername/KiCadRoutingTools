#!/usr/bin/env python3
"""
Reusable DRC-safe inline serpentine length-matcher for KiCad 10 PCBs.

Usage:
    match_lengths.py <in.kicad_pcb> <out.kicad_pcb>
                     (--spec spec.json | --plan plan.json [--stage NAME])
                     [--clr-mm 0.082] [--protect-power-zones] [--json out.json]

Supports:
  - --spec spec.json:
      {"targets": [{"net": "<net>", "add_mm": 1.25}, ...],
       "pairs": [{"p": ..., "n": ..., "tol_mm": 0.15}, ...],
       "match_groups": [{"ref_net": ..., "nets": [...], "tol_mm": 1.5}, ...],
       "clr_mm": 0.082}
  - --plan plan.json [--stage NAME]:
      Reads plan["skew_groups"] (supports "pair", "e2e_pair", and "match_group").
      For "e2e_pair", adds serpentine to the shorter side's longest/last segment
      across p_nets or n_nets.

Inserts 45-degree-chamfered trombone bumps on straight signal-layer segments,
checking every sub-segment against all other tracks, pads, vias, rule-area
keepouts, board edges, and (when --protect-power-zones is set) filled/outline
copper zones of foreign power nets BEFORE mutating.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import pcbnew

MM = pcbnew.FromMM
TO_MM = pcbnew.ToMM

# Default plane layers excluded on >=8-layer boards when no explicit layer list is given.
DEFAULT_10L_PLANE_LAYERS = {"In1.Cu", "In4.Cu", "In5.Cu", "In8.Cu"}


def pt_to_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def seg_to_seg_dist(
    ax1: float, ay1: float, ax2: float, ay2: float,
    bx1: float, by1: float, bx2: float, by2: float,
) -> float:
    def ccw(p1x: float, p1y: float, p2x: float, p2y: float, p3x: float, p3y: float) -> bool:
        return (p3y - p1y) * (p2x - p1x) > (p2y - p1y) * (p3x - p1x)

    if (
        ccw(ax1, ay1, bx1, by1, bx2, by2) != ccw(ax2, ay2, bx1, by1, bx2, by2)
        and ccw(ax1, ay1, ax2, ay2, bx1, by1) != ccw(ax1, ay1, ax2, ay2, bx2, by2)
    ):
        return 0.0
    return min(
        pt_to_seg_dist(ax1, ay1, bx1, by1, bx2, by2),
        pt_to_seg_dist(ax2, ay2, bx1, by1, bx2, by2),
        pt_to_seg_dist(bx1, by1, ax1, ay1, ax2, ay2),
        pt_to_seg_dist(bx2, by2, ax1, ay1, ax2, ay2),
    )


def pt_in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def pt_near_poly(
    x: float, y: float, r: float, bbox_pts: tuple[float, float, float, float, list[tuple[float, float]]]
) -> bool:
    kx1, ky1, kx2, ky2, pts = bbox_pts
    if x + r < kx1 or x - r > kx2 or y + r < ky1 or y - r > ky2:
        return False
    if pt_in_poly(x, y, pts):
        return True
    n = len(pts)
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        if pt_to_seg_dist(x, y, ax, ay, bx, by) < r:
            return True
    return False


def _extract_polyset_polys(poly_set) -> list[tuple[float, float, float, float, list[tuple[float, float]]]]:
    """Extract (xmin, ymin, xmax, ymax, [(x, y), ...]) for each outline in a SHAPE_POLY_SET."""
    out = []
    if poly_set is None:
        return out
    count = poly_set.OutlineCount()
    for idx in range(count):
        chain = poly_set.COutline(idx)
        npts = chain.PointCount()
        if npts < 3:
            continue
        pts = [(TO_MM(chain.CPoint(i).x), TO_MM(chain.CPoint(i).y)) for i in range(npts)]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        out.append((min(xs), min(ys), max(xs), max(ys), pts))
    return out


def build_trombone(
    x1: float, y1: float, x2: float, y2: float,
    t_start: float, n_bumps: int, pitch: float, amp: float, chamfer: float, sgn: float,
) -> tuple[list[tuple[float, float]], float]:
    """Build 45-degree chamfered trombone polyline along straight segment."""
    L = math.hypot(x2 - x1, y2 - y1)
    if L <= 1e-9:
        return [(x1, y1), (x2, y2)], 0.0
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    nx, ny = -uy * sgn, ux * sgn
    pts: list[tuple[float, float]] = [(x1, y1)]
    pos = t_start
    half_p = pitch * 0.5
    c = min(chamfer, amp * 0.45, half_p * 0.45)

    def pt(s: float, d: float) -> tuple[float, float]:
        return (round(x1 + s * ux + d * nx, 4), round(y1 + s * uy + d * ny, 4))

    for _ in range(n_bumps):
        p0 = pos
        p1 = pos + c
        p2 = pos + half_p - c
        p3 = pos + half_p
        pts.append(pt(p0, 0.0))
        pts.append(pt(p1, amp))
        pts.append(pt(p2, amp))
        pts.append(pt(p3, 0.0))
        pos += pitch
    pts.append((x2, y2))

    clean = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-4:
            clean.append(p)
    tot_len = sum(
        math.hypot(clean[i + 1][0] - clean[i][0], clean[i + 1][1] - clean[i][1])
        for i in range(len(clean) - 1)
    )
    return clean, tot_len - L


def _load_skew_entries(raw, stage: str = "all") -> list[dict]:
    """Normalize plan['skew_groups'] (list or stage->list dict) into a flat list."""
    if not raw:
        return []
    entries: list[dict] = []
    if isinstance(raw, list):
        for entry in raw:
            estage = str(entry.get("stage", "default"))
            if stage == "all" or estage == stage:
                entries.append(entry)
    elif isinstance(raw, dict):
        if stage == "all":
            for st_list in raw.values():
                if isinstance(st_list, list):
                    entries.extend(st_list)
        else:
            st_list = raw.get(stage)
            if isinstance(st_list, list):
                entries.extend(st_list)
    else:
        raise ValueError(f"Unsupported skew_groups format: {type(raw).__name__}")
    return entries


def build_targets_from_spec(
    spec: dict,
    net_len: dict[str, float],
    stage: str = "all",
) -> list[tuple[list[str], float, str]]:
    """Build target list as [(candidate_nets, req_add_mm, label), ...] from spec dict."""
    targets: list[tuple[list[str], float, str]] = []
    for t in spec.get("targets", []):
        targets.append(([t["net"]], float(t["add_mm"]), t["net"]))
    for pr in spec.get("pairs", []):
        lp = net_len.get(pr["p"], 0.0)
        ln_val = net_len.get(pr["n"], 0.0)
        tol = float(pr.get("tol_mm", pr.get("max_skew_mm", 0.15)))
        if lp > 0 and ln_val > 0:
            diff = lp - ln_val
            if abs(diff) > tol:
                if diff > 0:
                    targets.append(([pr["n"]], diff, pr["n"]))
                else:
                    targets.append(([pr["p"]], -diff, pr["p"]))
    for mg in spec.get("match_groups", []):
        ref = mg["ref_net"]
        tol = float(mg.get("tol_mm", mg.get("max_skew_mm", 1.5)))
        lref = net_len.get(ref, 0.0)
        if lref <= 0:
            continue
        for nn in mg.get("nets", []):
            if nn == ref:
                continue
            lv = net_len.get(nn, 0.0)
            if 0 < lv < lref - tol:
                targets.append(([nn], lref - lv, nn))
    if "skew_groups" in spec and spec["skew_groups"]:
        targets.extend(build_targets_from_skew_groups(spec["skew_groups"], net_len, stage=stage))
    return targets


def build_targets_from_skew_groups(
    skew_groups,
    net_len: dict[str, float],
    stage: str = "all",
) -> list[tuple[list[str], float, str]]:
    """Build target list from plan['skew_groups'] entries (pair, e2e_pair, match_group)."""
    entries = _load_skew_entries(skew_groups, stage=stage)
    targets: list[tuple[list[str], float, str]] = []
    for entry in entries:
        etype = entry.get("type")
        if etype == "pair":
            p, n = entry["p"], entry["n"]
            tol = float(entry.get("max_skew_mm", entry.get("tol_mm", 0.15)))
            lp = net_len.get(p, 0.0)
            ln_val = net_len.get(n, 0.0)
            if lp > 0 and ln_val > 0:
                diff = lp - ln_val
                if abs(diff) > tol:
                    if diff > 0:
                        targets.append(([n], diff, n))
                    else:
                        targets.append(([p], -diff, p))
        elif etype == "e2e_pair":
            p_nets = list(entry["p_nets"])
            n_nets = list(entry["n_nets"])
            tol = float(entry.get("max_skew_mm", entry.get("tol_mm", 0.15)))
            lp = sum(net_len.get(x, 0.0) for x in p_nets)
            ln_val = sum(net_len.get(x, 0.0) for x in n_nets)
            if lp > 0 and ln_val > 0:
                diff = lp - ln_val
                if abs(diff) > tol:
                    shorter = n_nets if diff > 0 else p_nets
                    label = entry.get("name") or "+".join(shorter)
                    targets.append((shorter, abs(diff), label))
        elif etype == "match_group":
            ref = entry["ref_net"]
            tol = float(entry.get("max_skew_mm", entry.get("tol_mm", 1.5)))
            lref = net_len.get(ref, 0.0)
            if lref <= 0:
                continue
            for nn in entry.get("nets", []):
                if nn == ref:
                    continue
                lv = net_len.get(nn, 0.0)
                if 0 < lv < lref - tol:
                    targets.append(([nn], lref - lv, nn))
    return targets


def extract_protected_zone_nets(plan: dict | None, spec: dict | None) -> set[str] | None:
    """Return set of net names to protect from plan.current.nets or spec.protected_zone_nets.

    Returns None if no explicit list is declared (caller may then protect all foreign zones).
    """
    nets: set[str] = set()
    if plan and isinstance(plan.get("current"), dict):
        for item in plan["current"].get("nets", []) or []:
            if isinstance(item, dict) and item.get("net"):
                nets.add(str(item["net"]))
    if spec and isinstance(spec.get("protected_zone_nets"), list):
        for nn in spec["protected_zone_nets"]:
            if nn:
                nets.add(str(nn))
    return nets if nets else None


def match_lengths_board(
    board: pcbnew.BOARD,
    spec: dict | None = None,
    plan: dict | None = None,
    stage: str = "all",
    clr_mm: float | None = None,
    protect_power_zones: bool = False,
    signal_layers: set[str] | None = None,
    verbose: bool = True,
) -> dict:
    """Apply DRC-safe serpentine length matching in-place on `board`.

    Returns a summary dict with per-target requested/added/remaining lengths.
    """
    if clr_mm is None:
        if spec and "clr_mm" in spec:
            clr_mm = float(spec["clr_mm"])
        else:
            clr_mm = 0.082
    min_clr = float(clr_mm)

    # Dynamic copper layer list from board
    cu_ids = list(board.GetEnabledLayers().CuStack())
    order = [board.GetLayerName(lid) for lid in cu_ids]
    lids = {board.GetLayerName(lid): lid for lid in cu_ids}
    id_to_name = {lid: board.GetLayerName(lid) for lid in cu_ids}

    if signal_layers is not None:
        sig_layers = set(signal_layers)
    else:
        plane_excl: set[str] = set()
        if plan and isinstance(plan.get("planes"), dict):
            for pl_layer in plan["planes"].keys():
                if pl_layer in lids:
                    plane_excl.add(pl_layer)
        if not plane_excl and len(order) >= 8:
            plane_excl = set(DEFAULT_10L_PLANE_LAYERS)
        sig_layers = set(order) - plane_excl

    def span_of(tln: str, bln: str) -> set[str]:
        if tln not in order or bln not in order:
            return {ln for ln in (tln, bln) if ln in order}
        i0, i1 = order.index(tln), order.index(bln)
        return set(order[min(i0, i1):max(i0, i1) + 1])

    ebb = board.GetBoardEdgesBoundingBox()
    has_edges = ebb.GetWidth() > 0 and ebb.GetHeight() > 0
    if has_edges:
        EX1, EY1 = TO_MM(ebb.GetLeft()) + 0.35, TO_MM(ebb.GetTop()) + 0.35
        EX2, EY2 = TO_MM(ebb.GetRight()) - 0.35, TO_MM(ebb.GetBottom()) - 0.35
    else:
        EX1 = EY1 = -1e9
        EX2 = EY2 = 1e9

    # Index pads ONCE
    pads_by_layer: dict[str, list] = {ln: [] for ln in order}
    for fp in board.GetFootprints():
        for p in fp.Pads():
            nn = p.GetNetname()
            bb = p.GetBoundingBox()
            rec = (
                TO_MM(bb.GetLeft()),
                TO_MM(bb.GetTop()),
                TO_MM(bb.GetRight()),
                TO_MM(bb.GetBottom()),
                nn,
            )
            for l in p.GetLayerSet().CuStack():
                ln = id_to_name.get(l, board.GetLayerName(l))
                if ln in pads_by_layer:
                    pads_by_layer[ln].append(rec)

    # Index keepouts and (optionally) protected foreign power zones ONCE
    ko_by_layer: dict[str, list] = {ln: [] for ln in order}
    pzone_by_layer: dict[str, list] = {ln: [] for ln in order}
    protected_nets = extract_protected_zone_nets(plan, spec) if protect_power_zones else None

    for z in list(board.Zones()):
        z_layers = [
            (l, id_to_name.get(l, board.GetLayerName(l)))
            for l in z.GetLayerSet().CuStack()
            if l in id_to_name
        ]
        if z.GetIsRuleArea():
            if z.GetDoNotAllowTracks():
                polys = _extract_polyset_polys(z.Outline())
                for _, ln in z_layers:
                    ko_by_layer[ln].extend(polys)
        elif protect_power_zones:
            znn = z.GetNetname()
            if not znn:
                continue
            if protected_nets is not None and znn not in protected_nets:
                continue
            for lid, ln in z_layers:
                # Protect BOTH the zone's declared outline (so serpentines cannot
                # encroach into its pour boundary and shrink it on refill) AND its
                # filled polygons.
                for poly in _extract_polyset_polys(z.Outline()):
                    pzone_by_layer[ln].append((poly, znn))
                filled = z.GetFilledPolysList(lid)
                if filled.OutlineCount() > 0:
                    for poly in _extract_polyset_polys(filled):
                        pzone_by_layer[ln].append((poly, znn))

    for fp in board.GetFootprints():
        for z in fp.Zones():
            if z.GetIsRuleArea() and z.GetDoNotAllowTracks():
                bb = z.GetBoundingBox()
                x1, y1, x2, y2 = (
                    TO_MM(bb.GetLeft()),
                    TO_MM(bb.GetTop()),
                    TO_MM(bb.GetRight()),
                    TO_MM(bb.GetBottom()),
                )
                pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                for l in z.GetLayerSet().CuStack():
                    ln = id_to_name.get(l, board.GetLayerName(l))
                    if ln in ko_by_layer:
                        ko_by_layer[ln].append((x1, y1, x2, y2, pts))

    # Index tracks & vias ONCE before any Add/Remove
    segs_by_layer: dict[str, list] = {ln: [] for ln in order}
    vias_by_layer: dict[str, list] = {ln: [] for ln in order}
    net_tracks: dict[str, list] = defaultdict(list)
    net_len: dict[str, float] = defaultdict(float)

    for item in list(board.GetTracks()):
        if isinstance(item, pcbnew.PCB_VIA):
            tln = id_to_name.get(item.TopLayer(), board.GetLayerName(item.TopLayer()))
            bln = id_to_name.get(item.BottomLayer(), board.GetLayerName(item.BottomLayer()))
            pos = item.GetPosition()
            vx, vy = TO_MM(pos.x), TO_MM(pos.y)
            dia = TO_MM(item.GetWidth(item.TopLayer()))
            nn = item.GetNetname()
            for ln in span_of(tln, bln):
                vias_by_layer[ln].append((vx, vy, dia, nn))
        elif isinstance(item, pcbnew.PCB_TRACK):
            nn = item.GetNetname()
            true_len = TO_MM(item.GetLength())
            net_len[nn] += true_len
            ln = id_to_name.get(item.GetLayer(), board.GetLayerName(item.GetLayer()))
            w = TO_MM(item.GetWidth())
            s, e = item.GetStart(), item.GetEnd()
            x1, y1, x2, y2 = TO_MM(s.x), TO_MM(s.y), TO_MM(e.x), TO_MM(e.y)
            is_arc = isinstance(item, pcbnew.PCB_ARC)
            if is_arc:
                if ln in segs_by_layer:
                    c = item.GetCenter()
                    cx, cy = TO_MM(c.x), TO_MM(c.y)
                    r = TO_MM(item.GetRadius())
                    a0 = item.GetArcAngleStart().AsRadians()
                    da = item.GetAngle().AsRadians()
                    if r > 1e-6 and abs(da) > 1e-9:
                        n_chords = max(
                            2,
                            int(math.ceil(abs(da) * r / 0.25)),
                            int(math.ceil(math.degrees(abs(da)) / 15.0)),
                        )
                        arc_pts = [(x1, y1)]
                        for k in range(1, n_chords):
                            ang = a0 + (k / n_chords) * da
                            arc_pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
                        arc_pts.append((x2, y2))
                        for k in range(n_chords):
                            px1, py1 = arc_pts[k]
                            px2, py2 = arc_pts[k + 1]
                            clen = math.hypot(px2 - px1, py2 - py1)
                            segs_by_layer[ln].append([px1, py1, px2, py2, w, nn, ln, None, clen])
                    else:
                        segs_by_layer[ln].append([x1, y1, x2, y2, w, nn, ln, None, true_len])
            else:
                rec = [x1, y1, x2, y2, w, nn, ln, item, true_len]
                if ln in segs_by_layer:
                    segs_by_layer[ln].append(rec)
                net_tracks[nn].append(rec)

    # Build target list
    targets: list[tuple[list[str], float, str]] = []
    if spec:
        targets.extend(build_targets_from_spec(spec, net_len, stage=stage))
    if plan and plan.get("skew_groups"):
        targets.extend(build_targets_from_skew_groups(plan["skew_groups"], net_len, stage=stage))

    def hits_ko_or_pzone(ln: str, nn: str, x: float, y: float, r_ko: float, r_pz: float) -> bool:
        for poly in ko_by_layer[ln]:
            if pt_near_poly(x, y, r_ko, poly):
                return True
        if protect_power_zones:
            for poly, znn in pzone_by_layer[ln]:
                if znn == nn:
                    continue
                if pt_near_poly(x, y, r_pz, poly):
                    return True
        return False

    def seg_ok(
        ln: str, nn: str, x1: float, y1: float, x2: float, y2: float,
        w: float, skip_rec, extra_same_net_segs=(),
    ) -> bool:
        hw = w * 0.5
        xmin, xmax = min(x1, x2), max(x1, x2)
        ymin, ymax = min(y1, y2), max(y1, y2)
        if has_edges and (xmin - hw < EX1 or xmax + hw > EX2 or ymin - hw < EY1 or ymax + hw > EY2):
            return False
        seg_len = math.hypot(x2 - x1, y2 - y1)
        ns = max(3, int(seg_len / 0.10) + 1)
        for k in range(ns + 1):
            t = k / ns
            sx, sy = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
            if hits_ko_or_pzone(ln, nn, sx, sy, hw + 0.015, hw + min_clr):
                return False
        for px1, py1, px2, py2, pnn in pads_by_layer[ln]:
            if pnn == nn:
                continue
            if px2 + hw + min_clr < xmin or px1 - hw - min_clr > xmax:
                continue
            if py2 + hw + min_clr < ymin or py1 - hw - min_clr > ymax:
                continue
            for k in range(ns + 1):
                t = k / ns
                sx, sy = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
                ddx = max(px1 - sx, 0.0, sx - px2)
                ddy = max(py1 - sy, 0.0, sy - py2)
                if math.hypot(ddx, ddy) < hw + min_clr:
                    return False
        for vx, vy, vdia, vnn in vias_by_layer[ln]:
            if vnn == nn:
                continue
            vr = vdia * 0.5
            if vx + vr + hw + min_clr < xmin or vx - vr - hw - min_clr > xmax:
                continue
            if vy + vr + hw + min_clr < ymin or vy - vr - hw - min_clr > ymax:
                continue
            if pt_to_seg_dist(vx, vy, x1, y1, x2, y2) < hw + vr + min_clr:
                return False
        def _shares_ep(ax1: float, ay1: float, ax2: float, ay2: float,
                       bx1: float, by1: float, bx2: float, by2: float) -> bool:
            t2 = 0.005 * 0.005
            return (
                (ax1 - bx1) ** 2 + (ay1 - by1) ** 2 <= t2
                or (ax1 - bx2) ** 2 + (ay1 - by2) ** 2 <= t2
                or (ax2 - bx1) ** 2 + (ay2 - by1) ** 2 <= t2
                or (ax2 - bx2) ** 2 + (ay2 - by2) ** 2 <= t2
            )

        sx1 = skip_rec[0] if skip_rec is not None else None
        sy1 = skip_rec[1] if skip_rec is not None else None
        sx2 = skip_rec[2] if skip_rec is not None else None
        sy2 = skip_rec[3] if skip_rec is not None else None
        for rec in segs_by_layer[ln]:
            if rec is skip_rec:
                continue
            bx1, by1, bx2, by2, bw, bnn = rec[0], rec[1], rec[2], rec[3], rec[4], rec[5]
            if bnn == nn:
                if sx1 is not None and _shares_ep(sx1, sy1, sx2, sy2, bx1, by1, bx2, by2):
                    continue
                if _shares_ep(x1, y1, x2, y2, bx1, by1, bx2, by2):
                    continue
            if max(bx1, bx2) + bw * 0.5 + hw + min_clr < xmin:
                continue
            if min(bx1, bx2) - bw * 0.5 - hw - min_clr > xmax:
                continue
            if max(by1, by2) + bw * 0.5 + hw + min_clr < ymin:
                continue
            if min(by1, by2) - bw * 0.5 - hw - min_clr > ymax:
                continue
            if seg_to_seg_dist(x1, y1, x2, y2, bx1, by1, bx2, by2) < hw + bw * 0.5 + min_clr:
                return False
        for ex1, ey1, ex2, ey2 in extra_same_net_segs:
            if seg_to_seg_dist(x1, y1, x2, y2, ex1, ey1, ex2, ey2) < w + min_clr:
                return False
        return True

    results: list[dict] = []
    for cand_nets, req_add, label in targets:
        if req_add <= 0.08:
            continue
        rem = req_add
        added_here = 0.0
        # Gather straight candidate segments across cand_nets (longest first;
        # for e2e_pair this naturally prefers the longest/last segment in p_nets or n_nets)
        cands = []
        for idx_net, nn in enumerate(cand_nets):
            for r in net_tracks.get(nn, []):
                if r[6] in sig_layers and r[8] >= 0.55 and r[7] is not None:
                    cands.append((r[8], idx_net, r))
        cands.sort(key=lambda item: (item[0], item[1]), reverse=True)

        for _, _, rec in cands:
            if rem <= 0.08:
                break
            x1, y1, x2, y2, w, nn, ln, obj, L = rec
            if obj is None or L < 0.55:
                continue
            min_pitch = max(0.32, 3.0 * w + 2.0 * min_clr)
            usable = L - 0.30
            if usable < min_pitch:
                continue
            best = None
            for sgn in (1.0, -1.0):
                for pitch in (min_pitch * 1.6, min_pitch * 1.25, min_pitch):
                    max_bumps = int(usable / pitch)
                    if max_bumps < 1:
                        continue
                    for n_b in range(1, min(max_bumps, 20) + 1):
                        per_b = rem / n_b
                        amp_est = per_b * 0.5 + 0.06
                        amp_cands = [
                            min(amp_est, 2.00),
                            min(amp_est * 0.85, 1.60),
                            1.30, 1.00, 0.70, 0.50, 0.35, 0.25, 0.18,
                        ]
                        for amp in sorted({round(a, 3) for a in amp_cands if 0.14 <= a <= 2.00}, reverse=True):
                            if amp <= 0.12:
                                continue
                            c = min(amp * 0.45, pitch * 0.20, 0.15)
                            t_start = 0.5 * (L - (n_b * pitch - pitch * 0.5))
                            if t_start < 0.12:
                                continue
                            pts, delta = build_trombone(x1, y1, x2, y2, t_start, n_b, pitch, amp, c, sgn)
                            if delta <= 0.05 or delta > rem + 0.18:
                                continue
                            segs_new = [
                                (pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
                                for i in range(len(pts) - 1)
                            ]
                            ok = True
                            for i, (ax, ay, bx, by) in enumerate(segs_new):
                                prev_nonadj = segs_new[:max(0, i - 1)]
                                if not seg_ok(ln, nn, ax, ay, bx, by, w, rec, prev_nonadj):
                                    ok = False
                                    break
                            if ok:
                                if best is None or delta > best[0]:
                                    best = (delta, pts)
                                if delta >= rem - 0.08:
                                    break
                        if best and best[0] >= rem - 0.08:
                            break
                    if best and best[0] >= rem - 0.08:
                        break
                if best and best[0] >= rem - 0.08:
                    break
            if best is not None:
                delta, pts = best
                board.Remove(obj)
                rec[7] = None
                if rec in segs_by_layer[ln]:
                    segs_by_layer[ln].remove(rec)
                net_obj = board.FindNet(nn)
                for i in range(len(pts) - 1):
                    ax, ay = pts[i]
                    bx, by = pts[i + 1]
                    if math.hypot(bx - ax, by - ay) < 1e-4:
                        continue
                    tr = pcbnew.PCB_TRACK(board)
                    tr.SetNet(net_obj)
                    tr.SetLayer(lids[ln])
                    tr.SetWidth(MM(w))
                    tr.SetStart(pcbnew.VECTOR2I(MM(ax), MM(ay)))
                    tr.SetEnd(pcbnew.VECTOR2I(MM(bx), MM(by)))
                    board.Add(tr)
                    nrec = [ax, ay, bx, by, w, nn, ln, tr, math.hypot(bx - ax, by - ay)]
                    segs_by_layer[ln].append(nrec)
                rem -= delta
                added_here += delta
                net_len[nn] += delta
        row = {
            "label": label,
            "nets": list(cand_nets),
            "requested_mm": round(req_add, 3),
            "added_mm": round(added_here, 3),
            "remaining_mm": round(rem, 3),
        }
        results.append(row)
        if verbose:
            print(
                f"  MATCH {label:48s} req=+{req_add:.3f} added=+{added_here:.3f} rem={rem:.3f}mm"
            )

    return {
        "clr_mm": min_clr,
        "protect_power_zones": protect_power_zones,
        "matched_count": len(results),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("in_pcb", help="Input .kicad_pcb path")
    ap.add_argument("out_pcb", help="Output .kicad_pcb path (may equal input)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--spec", default=None, help="Spec JSON with targets/pairs/match_groups")
    src.add_argument("--plan", default=None, help="plan.json with skew_groups (and current.nets)")
    ap.add_argument("--stage", default="all", help="Stage name in plan['skew_groups'] (default: all)")
    ap.add_argument("--clr-mm", type=float, default=None, help="Minimum copper clearance in mm (default: 0.082)")
    ap.add_argument(
        "--protect-power-zones",
        action="store_true",
        help="Forbid serpentines from entering foreign power zones (plan.current.nets or all foreign zones)",
    )
    ap.add_argument("--json", default=None, help="Optional JSON summary output path")
    args = ap.parse_args(argv)

    spec = None
    plan = None
    if args.spec:
        with open(args.spec, "r", encoding="utf-8") as f:
            spec = json.load(f)
    if args.plan:
        with open(args.plan, "r", encoding="utf-8") as f:
            plan = json.load(f)

    board = pcbnew.LoadBoard(args.in_pcb)
    summary = match_lengths_board(
        board,
        spec=spec,
        plan=plan,
        stage=args.stage,
        clr_mm=args.clr_mm,
        protect_power_zones=args.protect_power_zones,
        verbose=True,
    )

    if len(list(board.Zones())) > 0:
        pcbnew.ZONE_FILLER(board).Fill(board.Zones())

    out_path = os.path.abspath(args.out_pcb)
    board.Save(out_path)
    summary["in_pcb"] = args.in_pcb
    summary["out_pcb"] = args.out_pcb

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(f"SAVED {args.out_pcb} ({summary['matched_count']} targets processed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
