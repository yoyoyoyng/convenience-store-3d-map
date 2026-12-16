#!/usr/bin/env python3
"""Step 12: serve web/ on the local network and create a QR code that opens it on a phone.

usage: python scripts/s12_serve_qr.py [--port 8765] [--url https://public.example/...] [--no-serve]
  * without --url the LAN address of this PC is used (phone must be on the same Wi-Fi)
  * with --url (e.g. a GitHub Pages / tunnel address) only the QR code is generated for it
Outputs: web/qr.png (also shown at web/qr.html), printed ASCII QR in the terminal.
"""
import argparse
import functools
import http.server
import socket
from pathlib import Path

import qrcode

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--url", default=None)
ap.add_argument("--no-serve", action="store_true")
ap.add_argument("--dir", default="web", help="folder to serve (web = box version, web3d = photoreal version)")
a = ap.parse_args()


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # no packet is sent for UDP connect; picks the outgoing interface
        return s.getsockname()[0]
    finally:
        s.close()


url = a.url or f"http://{lan_ip()}:{a.port}/"
web = ROOT / a.dir
img = qrcode.make(url, box_size=10, border=3)
img.save(web / "qr.png")
(web / "qr.html").write_text(f"""<!DOCTYPE html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>QR - 매장 3D 상품 찾기</title>
<body style="font-family:sans-serif;text-align:center;padding:30px">
<h2>📱 휴대폰 카메라로 스캔하세요</h2><img src="qr.png" style="width:min(80vw,420px)"><p><a href="{url}">{url}</a></p>
</body></html>""", encoding="utf-8")
q = qrcode.QRCode(border=1); q.add_data(url); q.print_ascii(invert=True)
print("URL:", url, "\nQR :", web / "qr.png")
if not a.no_serve and not a.url:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web))
    print(f"serving {web} on 0.0.0.0:{a.port}  (Ctrl+C to stop)")
    http.server.ThreadingHTTPServer(("0.0.0.0", a.port), handler).serve_forever()
