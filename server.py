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
import socketserver
import sys
import threading
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, os.environ.get("ACORE_DATA_REPO", str(Path.home() / "acore-data")))

from core.terrain import coords  # noqa: E402
from core.terrain.area_map import Bounds, collect_mesh  # noqa: E402
from core.terrain.detour import NavMesh  # noqa: E402
from core.terrain.map_reader import MapReader  # noqa: E402
from core.terrain.map_resolver import MapResolver  # noqa: E402
from core.terrain.nav3d import Nav3DSearch  # noqa: E402
from core.terrain.vmap import math3d  # noqa: E402
from core.terrain.vmap.tree import StaticMapTree  # noqa: E402
from core.terrain.vmap.world_model import MOD_M2, vec_mat  # noqa: E402

DATA = coords.get_data_paths()
_lock = threading.Lock()
_state = {"path": None, "annotations": [], "tracks": {}}
_subscribers: list[queue.Queue] = []
_scene_cache: dict = {}
_resolver_cache: dict = {}
_PATH_LOG = ROOT / "path_requests.log"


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
           quest_id: int = 0) -> list:
    """POI Z candidates in bounds (with X/Y from quest_poi_points)."""
    try:
        from core.api import sql
        q = f"""
            SELECT z.Id, z.QuestId, z.PoiIdx, z.PointIdx, z.`Rank` AS rk, z.Confidence,
                   z.Evidence, z.WalkablePoints, p.X, p.Y, z.Z
            FROM acore_playerbots.playerbots_quest_poi_z z
            JOIN acore_world.quest_poi_points p
              ON p.QuestID = z.QuestId AND p.Idx1 = z.PoiIdx AND p.Idx2 = z.PointIdx
            WHERE z.NavmeshOk = 1 AND z.MapId = {int(map_id)}
              AND p.X BETWEEN {minx} AND {maxx}
              AND p.Y BETWEEN {miny} AND {maxy}
              {"AND z.QuestId = " + str(int(quest_id)) if quest_id else ""}
            ORDER BY z.Confidence DESC, z.`Rank`, z.QuestId
            LIMIT 4000
        """
        rows = sql(q, db="acore_world")
    except Exception as exc:
        print(f"poi_z unavailable: {exc}", flush=True)
        return []
    seen = set()
    out = []
    for r in rows:
        key = (r["QuestId"], r["PoiIdx"], r["PointIdx"], r["rk"], round(r["Z"], 2))
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "quest": r["QuestId"], "poi": r["PoiIdx"], "point": r["PointIdx"],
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


def _wmo_triangles(map_id: int, bounds: Bounds, cap: int = 120_000) -> list:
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
            tree.load_tile(gx, gy)
    tris = []
    from core.terrain.vmap.tree import to_world
    for inst in tree.tree_values:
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
            if not group.vertices or not group.triangles:
                continue
            verts = []
            for v in group.vertices:
                internal = math3d.v_add(
                    math3d.v_mul(vec_mat(v, inst.inv_rot), s.scale), s.pos)
                w = to_world(*internal)
                verts.append((round(w[0], 2), round(w[1], 2), round(w[2], 2)))
            for a, b, c in group.triangles:
                if a < len(verts) and b < len(verts) and c < len(verts):
                    tris.append([verts[a], verts[b], verts[c]])
                    if len(tris) >= cap:
                        return tris
    return tris


def build_scene(map_id: int, minx: float, miny: float, maxx: float, maxy: float) -> dict:
    key = (map_id, round(minx), round(miny), round(maxx), round(maxy))
    with _lock:
        if key in _scene_cache:
            return _scene_cache[key]
    bounds = Bounds(minx, miny, maxx, maxy)
    step = 4.0
    rd = MapReader(DATA["maps"])
    nx = int((maxx - minx) / step) + 1
    ny = int((maxy - miny) / step) + 1
    # null = hole / no tile: the renderer drops triangles touching one
    # instead of stretching geometry to the INVALID_HEIGHT sentinel.
    grid = [[(lambda h: round(h, 2) if h > -100000 else None)(
        rd.get_height(map_id, minx + ix * step, miny + iy * step))
        for ix in range(nx)] for iy in range(ny)]
    nav = NavMesh(map_id, DATA["mmaps"])
    mesh = collect_mesh(nav, bounds, max_polys=200_000)
    polys = [[[round(p[0], 2), round(p[1], 2), round(p[2], 2)] for p in wpts]
             for wpts, _ in mesh["polys"]]
    # Coarse liquid surface: level at each 16yd sample, or null.
    res = _resolver(map_id)
    liquid = []
    for iy in range(int((maxy - miny) / 16) + 1):
        row = []
        for ix in range(int((maxx - minx) / 16) + 1):
            liq = res.get_liquid_data(minx + ix * 16, miny + iy * 16, 2000.0)
            row.append(round(liq.level, 2) if liq.status and liq.level > -100000 else None)
        liquid.append(row)
    scene = {
        "map": map_id, "bounds": [minx, miny, maxx, maxy],
        "terrain": {"step": step, "minx": minx, "miny": miny, "nx": nx, "ny": ny, "grid": grid},
        "navmesh": {"polys": polys},
        "wmo": _wmo_triangles(map_id, bounds),
        "liquid": {"step": 16.0, "minx": minx, "miny": miny, "grid": liquid},
        "nodes": _travel_nodes(map_id),
    }
    with _lock:
        _scene_cache[key] = scene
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
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path not in ("/annotate", "/track", "/track_clear"):
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except Exception as exc:
            self._json({"error": str(exc)}, 400)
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
                return self._json(build_scene(
                    int(q["map"][0]), float(q["minx"][0]), float(q["miny"][0]),
                    float(q["maxx"][0]), float(q["maxy"][0])))
            if parsed.path == "/poi_z":
                return self._json(_poi_z(
                    int(q["map"][0]), float(q["minx"][0]), float(q["miny"][0]),
                    float(q["maxx"][0]), float(q["maxy"][0]),
                    int(q.get("quest", ["0"])[0] or 0)))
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
