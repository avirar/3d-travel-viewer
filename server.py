#!/usr/bin/env python3
"""3D travel-node path viewer (offline, no server/client needed).

Generalisation of /root/wg_viewer for swim/flight travel paths: terrain,
navmesh, VMAP/WMO collision geometry and travel nodes for any map/bounds,
plus live /path3d generation via acore-data's core.terrain.nav3d.

Run:  /root/acore-data/.venv/bin/python3 server.py [port] [host]
      # default: 8100 on 0.0.0.0 -> http://<lan-ip>:8100/index.html

Shared session: every /path3d result and annotation is broadcast on
/events (SSE). Any number of clients (e.g. the operator on a desktop PC
and the agent's browser) see the same path and markers in real time.
"""
import http.server
import json
import math
import os
import queue
import select
import socket
import socketserver
import struct
import sys
import threading
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, os.environ.get("ACORE_DATA_REPO", str(Path.home() / "acore-data")))

from core.terrain import coords  # noqa: E402
from core.terrain.area_map import AreaMapError, Bounds  # noqa: E402
from core.terrain.detour import NavMesh  # noqa: E402
from core.terrain.map_reader import MapReader  # noqa: E402
from core.terrain.map_resolver import MapResolver  # noqa: E402
from core.terrain.nav3d import Nav3DSearch  # noqa: E402
from core.terrain.vmap import math3d  # noqa: E402
from core.terrain.vmap.tree import StaticMapTree  # noqa: E402
from core.terrain.vmap.world_model import MOD_M2, vec_mat  # noqa: E402

DATA = coords.get_data_paths()
_lock = threading.Lock()
_state = {"path": None, "annotations": [], "tracks": {}, "camera": None, "node_candidates": []}
_subscribers: list[queue.Queue] = []
_scene_cache: dict = {}
_resolver_cache: dict = {}
_navmesh_cache: dict = {}
_navmesh_lock = threading.Lock()
_scene_cancel_lock = threading.Lock()
_scene_active: dict[str, threading.Event] = {}
_ZONE_CACHE: dict | None = None
_AREA_ZONE: dict | None = None
_MAP_READER = None
# Large zones can exceed the old 200k collect_mesh cap. Only subsample truly
# huge custom scenes; normal zone scenes go to the browser at full density.
_SCENE_NAV_POLY_LIMIT = 1_000_000
_NAVMESH_COLLECT_POLY_LIMIT = 2_000_000


class SceneCancelled(Exception):
    pass


def _client_disconnect_check(connection):
    """Return a cheap throttled callable that detects a closed client socket."""
    last_check = 0.0
    disconnected = False

    def check():
        nonlocal last_check, disconnected
        if disconnected:
            return True
        now = time.monotonic()
        if now - last_check < 0.2:
            return False
        last_check = now
        try:
            readable, _, _ = select.select([connection], [], [], 0)
            if readable and not connection.recv(1, socket.MSG_PEEK):
                disconnected = True
        except (OSError, ValueError):
            disconnected = True
        return disconnected

    return check


def _map_reader():
    global _MAP_READER
    if _MAP_READER is None:
        _MAP_READER = MapReader(DATA["maps"])
    return _MAP_READER


def _area_zone_map() -> dict:
    global _AREA_ZONE
    if _AREA_ZONE is not None:
        return _AREA_ZONE
    dbc_dir = Path(DATA["maps"]).parent / "dbc"
    mapping = {}
    for vals, _get_str in _read_dbc(dbc_dir / "AreaTable.dbc"):
        zone_id = vals[0] if vals[2] == 0 else vals[2]
        mapping[vals[0]] = (zone_id, vals[1])
    _AREA_ZONE = mapping
    return mapping


def _zone_checker(map_id: int, zone_id: int):
    rd = _map_reader()
    az = _area_zone_map()

    def in_zone(x, y):
        area = rd.get_area(map_id, x, y)
        z, _m = az.get(area, (0, 0))
        return z == zone_id

    return in_zone


def _navmesh(map_id: int) -> NavMesh:
    key = int(map_id)
    with _navmesh_lock:
        nav = _navmesh_cache.get(key)
        if nav is None:
            nav = NavMesh(key, DATA["mmaps"], max_tiles=96)
            _navmesh_cache[key] = nav
            while len(_navmesh_cache) > 4:
                _navmesh_cache.pop(next(iter(_navmesh_cache)))
        return nav
_PATH_LOG = ROOT / "path_requests.log"


def _read_dbc(path):
    data = Path(path).read_bytes()
    _magic, records, _fields, recsize, strsize = struct.unpack("<IIIII", data[:20])
    str_off = 20 + records * recsize

    def get_str(offset):
        if offset >= strsize:
            return ""
        end = data.index(b"\x00", str_off + offset)
        return data[str_off + offset:end].decode("utf-8", "replace")

    rows = []
    for i in range(records):
        vals = struct.unpack("<" + "I" * (recsize // 4),
                             data[20 + i * recsize:20 + (i + 1) * recsize])
        rows.append((vals, get_str))
    return rows


def _zones() -> dict:
    """Country -> zone catalog (only real zones, not sub-zones) with world bounds."""
    global _ZONE_CACHE
    if _ZONE_CACHE is not None:
        return _ZONE_CACHE
    dbc_dir = Path(DATA["maps"]).parent / "dbc"
    area_rows = _read_dbc(dbc_dir / "AreaTable.dbc")
    wma_rows = _read_dbc(dbc_dir / "WorldMapArea.dbc")
    zone_names = {}
    for vals, get_str in area_rows:
        if vals[2] == 0:  # zone itself, not a sub-zone
            zone_names[vals[0]] = (get_str(vals[11]), vals[1])
    map_names = [
        (0, "Eastern Kingdoms"),
        (1, "Kalimdor"),
        (530, "Outland"),
        (571, "Northrend"),
    ]
    zones_by_map = {m: [] for m, _ in map_names}
    seen = set()
    for vals, get_str in wma_rows:
        map_id = vals[1]
        area_id = vals[2]
        if map_id not in zones_by_map or area_id == 0:
            continue
        ent = zone_names.get(area_id)
        if not ent or ent[1] != map_id or (map_id, area_id) in seen:
            continue
        seen.add((map_id, area_id))
        y1 = struct.unpack("<f", struct.pack("<I", vals[4]))[0]
        y2 = struct.unpack("<f", struct.pack("<I", vals[5]))[0]
        x1 = struct.unpack("<f", struct.pack("<I", vals[6]))[0]
        x2 = struct.unpack("<f", struct.pack("<I", vals[7]))[0]
        zones_by_map[map_id].append({
            "id": area_id,
            "name": ent[0],
            "minx": min(x1, x2),
            "maxx": max(x1, x2),
            "miny": min(y1, y2),
            "maxy": max(y1, y2),
        })
    maps = []
    for map_id, name in map_names:
        zones = sorted(zones_by_map[map_id], key=lambda z: z["name"].lower())
        maps.append({"id": map_id, "name": name, "zones": zones})
    _ZONE_CACHE = {"maps": maps}
    return _ZONE_CACHE


def _broadcast(event: dict) -> None:
    with _lock:
        for q in list(_subscribers):
            q.put(event)


def parsed_query_summary(q) -> str:
    return " ".join(f"{k}={v[0]}" for k, v in sorted(q.items()))


def _resolver(map_id: int) -> MapResolver:
    if map_id not in _resolver_cache:
        _resolver_cache[map_id] = MapResolver(map_id)
    return _resolver_cache[map_id]


def _poi_z(map_id: int, minx: float, miny: float, maxx: float, maxy: float,
           quest_id: int = 0, limit: int = 4000, zone: int = 0) -> list:
    """Baked XYZ quest destination candidates in bounds."""
    try:
        from core.api import sql
        limit = max(1, min(int(limit), 150000))
        q = f"""
            SELECT z.Id, z.QuestId, z.PoiIdx, z.ObjectiveIndex, z.PointIdx,
                   z.`Rank` AS rk, z.Confidence, z.Evidence, z.X, z.Y, z.Z
            FROM acore_playerbots.playerbots_quest_poi_z z
            WHERE z.NavmeshOk = 1 AND z.MapId = {int(map_id)}
              AND z.X BETWEEN {minx} AND {maxx}
              AND z.Y BETWEEN {miny} AND {maxy}
              {"AND z.QuestId = " + str(int(quest_id)) if quest_id else ""}
            ORDER BY z.Confidence DESC, z.`Rank`, z.QuestId, z.ObjectiveIndex
            LIMIT {limit}
        """
        rows = sql(q, db="acore_playerbots")
    except Exception as exc:
        print(f"poi_z unavailable: {exc}", flush=True)
        return []
    in_zone = _zone_checker(map_id, int(zone)) if zone else None
    seen = set()
    out = []
    for r in rows:
        if in_zone and not in_zone(r["X"], r["Y"]):
            continue
        key = (r["QuestId"], r["PoiIdx"], r["ObjectiveIndex"], r["rk"],
               round(r["X"], 2), round(r["Y"], 2), round(r["Z"], 2))
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "quest": r["QuestId"], "poi": r["PoiIdx"],
            "objective": r["ObjectiveIndex"], "point": r["PointIdx"],
            "rank": r["rk"], "confidence": r["Confidence"], "evidence": r["Evidence"],
            "x": r["X"], "y": r["Y"], "z": r["Z"],
        })
    return out


def _travel_nodes(map_id: int) -> list:
    try:
        from core.api import sql
        return sql("SELECT id, name, map_id, x, y, z FROM playerbots_travelnode "
                   f"WHERE map_id = {int(map_id)}", db="acore_playerbots")
    except Exception as exc:  # DB down / no playerbots: viewer still works
        print(f"travel nodes unavailable: {exc}", flush=True)
        return []


def _navmesh_polys(map_id: int, bounds: Bounds, zone_filter=None, check_cancel=None) -> list:
    """Collect rounded navmesh polygons in bounds, with cancellation checks."""
    nav = _navmesh(map_id)
    raw_polys = []
    with _navmesh_lock:
        if nav.params is None:
            raise AreaMapError("no navmesh data for this map")
        pa = nav.calc_tile_loc((bounds.miny, 0.0, bounds.minx))
        pb = nav.calc_tile_loc((bounds.maxy, 0.0, bounds.maxx))
        tx_lo, tx_hi = sorted((pa[0], pb[0]))
        ty_lo, ty_hi = sorted((pa[1], pb[1]))
        for tx in range(tx_lo, tx_hi + 1):
            for ty in range(ty_lo, ty_hi + 1):
                if check_cancel:
                    check_cancel()
                tile = nav.ensure_tile(tx, ty)
                if tile is None:
                    continue
                verts = tile.data.vertices
                for poly_i, poly in enumerate(tile.data.polygons):
                    if check_cancel and (poly_i & 1023) == 0:
                        check_cancel()
                    if poly.is_offmesh:
                        continue
                    pv = [verts[i] for i in poly.verts if i < len(verts)]
                    if len(pv) < 3:
                        continue
                    xs = [v[2] for v in pv]
                    ys = [v[0] for v in pv]
                    if (max(xs) < bounds.minx or min(xs) > bounds.maxx or
                            max(ys) < bounds.miny or min(ys) > bounds.maxy):
                        continue
                    wp = [[round(v[2], 2), round(v[0], 2), round(v[1], 2)] for v in pv]
                    if zone_filter is not None:
                        cx = sum(p[0] for p in wp) / len(wp)
                        cy = sum(p[1] for p in wp) / len(wp)
                        if not zone_filter(cx, cy):
                            continue
                    raw_polys.append(wp)
                    if len(raw_polys) > _NAVMESH_COLLECT_POLY_LIMIT:
                        raise AreaMapError(
                            f"scene: more than {_NAVMESH_COLLECT_POLY_LIMIT} navmesh polys in bounds")
    return raw_polys


def _wmo_triangles(map_id: int, bounds: Bounds, cap: int = 120_000, zone_filter=None,
                   check_cancel=None) -> list:
    """VMAP collision triangles in bounds, transformed to world coords.

    Source: StaticMapTree instances -> WorldModel group vertices/TRIM,
    transformed exactly as ModelInstance.get_location_info does.
    M2 doodads are skipped (collision only, like the C++ LOS default).
    """
    tree = StaticMapTree(map_id, DATA["vmaps"])
    if not tree.valid:
        return []
    # Load every vmap tile intersecting the bounds.
    from core.terrain.coords import world_to_gridcoord
    c0, c1 = world_to_gridcoord(bounds.minx, bounds.miny), world_to_gridcoord(bounds.maxx, bounds.maxy)
    for gx in range(min(c0.x, c1.x), max(c0.x, c1.x) + 1):
        for gy in range(min(c0.y, c1.y), max(c0.y, c1.y) + 1):
            if check_cancel:
                check_cancel()
            tree.load_tile(gx, gy)
    tris = []
    from core.terrain.vmap.tree import to_world
    for inst_i, inst in enumerate(tree.tree_values):
        if check_cancel and (inst_i & 31) == 0:
            check_cancel()
        if inst is None or (inst.flags & MOD_M2):
            continue
        s = inst.spawn
        # Spawn bounds are in VMAP internal coords (x' = MID - x), so the
        # internal lo/hi swap in world space: world lo = to_world(bound_hi).
        blo, bhi = to_world(*s.bound_hi), to_world(*s.bound_lo)
        if (bhi[0] < bounds.minx or blo[0] > bounds.maxx
                or bhi[1] < bounds.miny or blo[1] > bounds.maxy):
            continue
        model = inst.get_model()
        if not model:
            continue
        for group in model.groups:
            if check_cancel:
                check_cancel()
            if not group.vertices or not group.triangles:
                continue
            verts = []
            for v in group.vertices:
                internal = math3d.v_add(
                    math3d.v_mul(vec_mat(v, inst.inv_rot), s.scale), s.pos)
                w = to_world(*internal)
                verts.append((round(w[0], 2), round(w[1], 2), round(w[2], 2)))
            for tri_i, (a, b, c) in enumerate(group.triangles):
                if check_cancel and (tri_i & 4095) == 0:
                    check_cancel()
                if a < len(verts) and b < len(verts) and c < len(verts):
                    ta, tb, tc = verts[a], verts[b], verts[c]
                    if zone_filter is not None:
                        cx = (ta[0] + tb[0] + tc[0]) / 3.0
                        cy = (ta[1] + tb[1] + tc[1]) / 3.0
                        if not zone_filter(cx, cy):
                            continue
                    tris.append([ta, tb, tc])
                    if len(tris) >= cap:
                        return tris
    return tris


def build_scene(map_id: int, minx: float, miny: float, maxx: float, maxy: float,
                step: float = 4.0, lite: bool = False,
                nav_stride: int = 1, wmo_cap: int = 120_000, zone: int = 0,
                cancel_check=None) -> dict:
    nav_stride = max(1, int(nav_stride))
    wmo_cap = max(1000, min(int(wmo_cap), 200_000))

    def check_cancel():
        if cancel_check is not None and cancel_check():
            raise SceneCancelled()

    key = (map_id, round(minx), round(miny), round(maxx), round(maxy),
           round(step, 2), bool(lite), nav_stride, wmo_cap, int(zone))
    with _lock:
        if key in _scene_cache:
            return _scene_cache[key]
    bounds = Bounds(minx, miny, maxx, maxy)
    rd = _map_reader()
    zone_filter = _zone_checker(map_id, int(zone)) if zone else None
    nx = int((maxx - minx) / step) + 1
    ny = int((maxy - miny) / step) + 1
    # null = hole / no tile: the renderer drops triangles touching one
    # instead of stretching geometry to the INVALID_HEIGHT sentinel.
    grid = []
    for iy in range(ny):
        check_cancel()
        y = miny + iy * step
        row = []
        for ix in range(nx):
            x = minx + ix * step
            if zone_filter is not None and not zone_filter(x, y):
                row.append(None)
                continue
            h = rd.get_height(map_id, x, y)
            row.append(round(h, 2) if h > -100000 else None)
        grid.append(row)
    check_cancel()
    if lite:
        scene = {
            "map": map_id, "bounds": [minx, miny, maxx, maxy],
            "terrain": {"step": step, "minx": minx, "miny": miny, "nx": nx, "ny": ny, "grid": grid},
            "navmesh": {"polys": []},
            "wmo": [],
            "nodes": [],
        }
        with _lock:
            _scene_cache[key] = scene
        return scene
    raw_polys = _navmesh_polys(map_id, bounds, zone_filter=zone_filter, check_cancel=check_cancel)
    check_cancel()
    if len(raw_polys) > _SCENE_NAV_POLY_LIMIT:
        nav_stride = max(nav_stride, math.ceil(len(raw_polys) / _SCENE_NAV_POLY_LIMIT))
    if nav_stride > 1:
        raw_polys = raw_polys[::nav_stride]
    nodes = _travel_nodes(map_id)
    if zone_filter is not None:
        nodes = [n for n in nodes if zone_filter(n["x"], n["y"])]
    wmo = _wmo_triangles(map_id, bounds, cap=wmo_cap, zone_filter=zone_filter,
                         check_cancel=check_cancel)
    check_cancel()
    scene = {
        "map": map_id, "bounds": [minx, miny, maxx, maxy],
        "terrain": {"step": step, "minx": minx, "miny": miny, "nx": nx, "ny": ny, "grid": grid},
        "navmesh": {"polys": raw_polys},
        "wmo": wmo,
        "nodes": nodes,
    }
    check_cancel()
    with _lock:
        _scene_cache[key] = scene
        while len(_scene_cache) > 6:
            _scene_cache.pop(next(iter(_scene_cache)))
    return scene


def generate_path(map_id: int, a, b, medium: str, cell: float, clearance: float,
                  vias: list | None = None) -> dict:
    search = Nav3DSearch(_resolver(map_id), cell_size=cell, clearance=clearance)
    stops = [tuple(a)] + [tuple(v) for v in (vias or [])] + [tuple(b)]
    points, expanded, distance, direct = [], 0, 0.0, True
    for start, goal in zip(stops, stops[1:]):
        res = search.find_path(start, goal, medium)
        expanded += res.expanded
        if not res.ok:
            out = {"ok": False, "points": [], "distance": 0.0, "expanded": expanded,
                   "direct": False, "error": res.error, "medium": medium, "map": map_id,
                   "from": list(a), "to": list(b), "vias": [list(v) for v in (vias or [])],
                   "cell": cell, "clearance": clearance}
            with _lock:
                _state["path"] = out
            _broadcast({"kind": "path", "path": out})
            return out
        distance += res.distance
        direct = direct and res.direct
        points.extend(res.points if not points else res.points[1:])
    out = {"ok": True, "points": points, "distance": round(distance, 2),
           "expanded": expanded, "direct": direct, "error": "",
           "medium": medium, "map": map_id, "from": list(a), "to": list(b),
           "vias": [list(v) for v in (vias or [])], "cell": cell, "clearance": clearance}
    with _lock:
        _state["path"] = out
    try:
        with open(_PATH_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    except OSError:
        pass
    _broadcast({"kind": "path", "path": out})
    return out


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def _json(self, obj, status=200):
        body = json.dumps(obj, separators=(",", ":")).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path not in ("/annotate", "/track", "/track_clear", "/camera",
                               "/node_candidate", "/node_candidates_clear"):
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except Exception as exc:
            self._json({"error": str(exc)}, 400)
            return
        if parsed.path == "/camera":
            try:
                entry = {
                    "map": int(data.get("map") or 0),
                    "preset": data.get("preset"),
                    "target": [float(v) for v in data["target"]],
                    "position": [float(v) for v in data["position"]],
                    "distance": float(data.get("distance") or 0.0),
                    "bounds": [float(v) for v in (data.get("bounds") or [])],
                    "scene": data.get("scene") or {},
                    "updated": time.time(),
                }
                if len(entry["target"]) != 3 or len(entry["position"]) != 3:
                    raise ValueError("target and position need 3 values")
            except Exception as exc:
                self._json({"error": str(exc)}, 400)
                return
            with _lock:
                _state["camera"] = entry
            self._json({"ok": True, "camera": entry})
            return
        if parsed.path == "/node_candidate":
            try:
                point = [float(v) for v in data["point"]]
                if len(point) != 3:
                    raise ValueError("point needs 3 values")
                entry = {
                    "map": int(data.get("map") or 0),
                    "point": point,
                    "note": str(data.get("note", "")),
                    "preset": data.get("preset"),
                    "updated": time.time(),
                }
            except Exception as exc:
                self._json({"error": str(exc)}, 400)
                return
            with _lock:
                _state["node_candidates"].append(entry)
            _broadcast({"kind": "node_candidate", "candidate": entry})
            self._json({"ok": True, "candidate": entry})
            return
        if parsed.path == "/node_candidates_clear":
            with _lock:
                _state["node_candidates"] = []
            _broadcast({"kind": "node_candidates_clear"})
            self._json({"ok": True})
            return
        if parsed.path == "/track":
            try:
                name = str(data.get("name", "bot"))
                point = [float(v) for v in data["point"]]
                if len(point) == 4:  # [map,x,y,z] -> [x,y,z]
                    map_id = int(point.pop(0))
                else:
                    map_id = int(data.get("map", 571))
            except Exception as exc:
                self._json({"error": str(exc)}, 400)
                return
            with _lock:
                track = _state["tracks"].setdefault(name, {"map": map_id, "points": []})
                track["points"].append(point)
                if len(track["points"]) > 20000:
                    track["points"] = track["points"][-20000:]
            _broadcast({"kind": "track", "name": name, "map": map_id, "point": point})
            self._json({"ok": True})
            return
        if parsed.path == "/track_clear":
            name = str(data.get("name", ""))
            with _lock:
                if name:
                    _state["tracks"].pop(name, None)
                else:
                    _state["tracks"] = {}
            _broadcast({"kind": "track_clear", "name": name})
            self._json({"ok": True})
            return
        try:
            point = [float(v) for v in data["point"]]
        except Exception as exc:
            self._json({"error": str(exc)}, 400)
            return
        entry = {"point": point, "text": str(data.get("text", "")), "author": str(data.get("author", "?"))}
        with _lock:
            _state["annotations"].append(entry)
        _broadcast({"kind": "annotation", "annotation": entry})
        self._json({"ok": True, "annotation": entry})

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(parsed.query)
        try:
            if parsed.path == "/state":
                with _lock:
                    return self._json(json.loads(json.dumps(_state)))
            if parsed.path == "/stream_path":
                return self._serve_stream_path(q)
            if parsed.path == "/events":
                return self._serve_events()
            if parsed.path == "/scene":
                return self._serve_scene(q)
            if parsed.path == "/zones":
                return self._json(_zones())
            if parsed.path == "/poi_z":
                return self._json(_poi_z(
                    int(q["map"][0]), float(q["minx"][0]), float(q["miny"][0]),
                    float(q["maxx"][0]), float(q["maxy"][0]),
                    int(q.get("quest", ["0"])[0] or 0),
                    int(q.get("limit", ["4000"])[0] or 4000),
                    int(q.get("zone", ["0"])[0] or 0)))
            if parsed.path == "/path3d":
                return self._json(generate_path(
                    int(q["map"][0]),
                    (float(q["x1"][0]), float(q["y1"][0]), float(q["z1"][0])),
                    (float(q["x2"][0]), float(q["y2"][0]), float(q["z2"][0])),
                    q.get("medium", ["air"])[0],
                    float(q.get("cell", ["2.0"])[0]),
                    float(q.get("clearance", ["0.5"])[0]),
                    [[float(v) for v in item.split(",")] for item in q.get("via", [])]))
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": str(exc)}, 500)
        super().do_GET()

    def _serve_scene(self, q):
        client_key = self.client_address[0]
        cancel_event = threading.Event()
        with _scene_cancel_lock:
            previous = _scene_active.get(client_key)
            if previous is not None:
                previous.set()
            _scene_active[client_key] = cancel_event
        disconnected = _client_disconnect_check(self.connection)

        def should_cancel():
            return cancel_event.is_set() or disconnected()

        try:
            scene = build_scene(
                int(q["map"][0]), float(q["minx"][0]), float(q["miny"][0]),
                float(q["maxx"][0]), float(q["maxy"][0]),
                float(q.get("step", ["4"])[0] or 4),
                q.get("lite", ["0"])[0] in ("1", "true", "yes"),
                int(q.get("nav_stride", ["1"])[0] or 1),
                int(q.get("wmo_cap", ["120000"])[0] or 120000),
                int(q.get("zone", ["0"])[0] or 0),
                should_cancel)
            if should_cancel():
                return None
            return self._json(scene)
        except SceneCancelled:
            print(f"scene cancelled from {client_key}: {parsed_query_summary(q)}", flush=True)
            return None
        finally:
            with _scene_cancel_lock:
                if _scene_active.get(client_key) is cancel_event:
                    _scene_active.pop(client_key, None)

    def _serve_stream_path(self, q):
        """SSE stream of a live A* search: progress events as cells are
        expanded, then a final path event. Each client gets its own run."""
        import time as _time
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def emit(kind, payload):
            self.wfile.write(f"event: {kind}\ndata: {json.dumps(payload)}\n\n".encode())
            self.wfile.flush()

        try:
            print(f"stream_path connect from {self.client_address[0]}: {parsed_query_summary(q)}", flush=True)
            map_id = int(q["map"][0])
            stops = [(float(q["x1"][0]), float(q["y1"][0]), float(q["z1"][0]))]
            for item in q.get("via", []):
                stops.append(tuple(float(v) for v in item.split(",")))
            stops.append((float(q["x2"][0]), float(q["y2"][0]), float(q["z2"][0])))
            medium = q.get("medium", ["air"])[0]
            cell = float(q.get("cell", ["4.0"])[0])
            clearance = float(q.get("clearance", ["0.5"])[0])
            pending = []
            last_flush = _time.time()

            def on_progress(new_points, current, expanded):
                nonlocal last_flush
                pending.extend(new_points)
                if _time.time() - last_flush >= 0.1 and pending:
                    # A closed EventSource (stop button or preset switch) sends
                    # FIN. Stop the A* search instead of draining the CPU.
                    readable, _, _ = select.select([self.connection], [], [], 0)
                    if readable:
                        raise ConnectionResetError("client closed")
                    emit("progress", {"points": pending, "current": list(current), "expanded": expanded})
                    pending.clear()
                    last_flush = _time.time()

            search = Nav3DSearch(_resolver(map_id), cell_size=cell, clearance=clearance,
                                 on_progress=on_progress)
            points, distance, expanded, direct = [], 0.0, 0, True
            for start, goal in zip(stops, stops[1:]):
                res = search.find_path(start, goal, medium)
                expanded += res.expanded
                if not res.ok:
                    emit("path", {"ok": False, "points": [], "distance": 0.0,
                                  "expanded": expanded, "direct": False, "error": res.error,
                                  "medium": medium, "map": map_id, "from": list(stops[0]),
                                  "to": list(stops[-1]), "cell": cell, "clearance": clearance})
                    return
                distance += res.distance
                direct = direct and res.direct
                points.extend(res.points if not points else res.points[1:])
            if pending:
                emit("progress", {"points": pending, "current": None, "expanded": expanded})
            out = {"ok": True, "points": points, "distance": round(distance, 2),
                   "expanded": expanded, "direct": direct, "error": "",
                   "medium": medium, "map": map_id, "from": list(stops[0]),
                   "to": list(stops[-1]), "cell": cell, "clearance": clearance}
            print(f"stream_path done from {self.client_address[0]}: ok={out['ok']} pts={len(points)} expanded={expanded}", flush=True)
            with _lock:
                _state["path"] = out
            _broadcast({"kind": "path", "path": out})
            emit("path", out)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001
            try:
                emit("path", {"ok": False, "points": [], "error": str(exc)})
            except Exception:
                pass

    def _serve_events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q: queue.Queue = queue.Queue()
        with _lock:
            _subscribers.append(q)
            snapshot = json.loads(json.dumps(_state))
        try:
            self.wfile.write(f"event: state\ndata: {json.dumps(snapshot)}\n\n".encode())
            self.wfile.flush()
            while True:
                try:
                    event = q.get(timeout=30)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                self.wfile.write(f"event: {event['kind']}\ndata: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with _lock:
                if q in _subscribers:
                    _subscribers.remove(q)

    def log_message(self, fmt, *args):
        pass


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8100
    host = sys.argv[2] if len(sys.argv) > 2 else "0.0.0.0"
    with Server((host, port), Handler) as httpd:
        print(f"serving {ROOT} on {host}:{port} (open http://<this-host>:{port}/index.html)", flush=True)
        httpd.serve_forever()
