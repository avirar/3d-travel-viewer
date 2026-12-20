#!/usr/bin/env python3
"""Poll an online bot's position via SOAP and stream it to the viewer trail.

Run: python3 track_bot.py Avilock [interval_sec]
Env: SOAP_URL (default http://127.0.0.1:7878/), SOAP_USER/SOAP_PASS (avi/abc),
     VIEWER_URL (default http://127.0.0.1:8100)
"""
import base64
import json
import os
import re
import sys
import time
import urllib.request
import xml.sax.saxutils as su

SOAP_URL = os.environ.get("SOAP_URL", "http://127.0.0.1:7878/")
SOAP_USER = os.environ.get("SOAP_USER", "avi")
SOAP_PASS = os.environ.get("SOAP_PASS", "abc")
VIEWER_URL = os.environ.get("VIEWER_URL", "http://127.0.0.1:8100")
AUTH = "Basic " + base64.b64encode(f"{SOAP_USER}:{SOAP_PASS}".encode()).decode()
POS_RE = re.compile(r":\s*(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(\d+)\s")


def soap(command):
    body = ('<?xml version="1.0" encoding="UTF-8"?>'
            '<soapenv:Envelope xmlns:soapenv="http://schemas.xmlsoap.org/soap/envelope/" '
            'xmlns:ns1="urn:AC"><soapenv:Body><ns1:executeCommand><command>'
            + su.escape(command) + '</command></ns1:executeCommand></soapenv:Body></soapenv:Envelope>')
    req = urllib.request.Request(SOAP_URL, data=body.encode(),
                                 headers={"Content-Type": "text/xml; charset=utf-8", "Authorization": AUTH})
    with urllib.request.urlopen(req, timeout=10) as r:
        text = r.read().decode(errors="replace")
    m = re.search(r"<result>(.*?)</result>", text, re.S)
    return su.unescape(m.group(1)) if m else ""


def post_track(name, map_id, point):
    data = json.dumps({"name": name, "map": map_id, "point": point}).encode()
    req = urllib.request.Request(VIEWER_URL + "/track", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        r.read()


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "Avilock"
    interval = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    while True:
        try:
            res = soap(f"playerbots inspect {name} position")
            m = POS_RE.search(res)
            if m:
                x, y, z, map_id = float(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4))
                post_track(name, map_id, [x, y, z])
        except Exception:
            pass
        time.sleep(interval)


if __name__ == "__main__":
    main()
