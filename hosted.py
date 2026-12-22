"""Stateless Space entry point with short-lived, browser-scoped jobs."""
from http.cookies import SimpleCookie
import multiprocessing
import os
from pathlib import Path
import re
import secrets
import shutil
import threading
import time
from urllib.parse import parse_qs, urlsplit

import server

# Demo fixtures are public. Generated artifacts require the originating browser.
SESSIONS = {}
GUARD = threading.RLock()
LIFETIME = 1800
COOKIE = "__Host-kinetic"
HOST = os.getenv("SPACE_HOST", "rizamohamed-kinetic.hf.space").removeprefix("https://").rstrip("/")


def cleanup():
    while True:
        time.sleep(30)
        now = time.monotonic()
        with GUARD:
            for uid, (owner, done) in list(SESSIONS.items()):
                if server.JOBS.get(uid, {}).get("status") not in ("done", "error"):
                    continue
                if done is None:
                    SESSIONS[uid] = owner, now
                elif now - done >= LIFETIME:
                    SESSIONS.pop(uid)
                    server.JOBS.pop(uid, None)
                    shutil.rmtree(server.RUNS / uid, ignore_errors=True)


class SpaceHandler(server.Handler):
    ancestors = "'self' https://huggingface.co https://*.huggingface.co https://hf.co"
    hosted = True

    def log_message(self, fmt, *args):
        # Do not retain query strings, user agents, addresses or episode IDs.
        pass

    def end_headers(self):
        if getattr(self, "new_cookie", False):
            self.send_header("Set-Cookie", f"{COOKIE}={self.workspace}; Path=/; HttpOnly; Secure; SameSite=None; Partitioned")
        super().end_headers()

    def check(self):
        if self.headers.get("Origin") not in (None, "https://" + HOST):
            raise ValueError("Open the app directly in the Space")
        cookies = SimpleCookie()
        cookies.load(self.headers.get("Cookie", ""))
        session = cookies[COOKIE].value if COOKIE in cookies else ""
        self.new_cookie = not re.fullmatch("[a-f0-9]{64}", session)
        self.workspace = secrets.token_hex(32) if self.new_cookie else session
        uri = urlsplit(self.path)
        if uri.path in ("/api/lerobot", "/api/archive"):
            keys = parse_qs(uri.query).get("ids", [""])[0].split(",")
            if len(keys) > 12:
                raise ValueError("Export at most 12 episodes at a time here")
            for key in keys:
                self.require_owner(key)
        elif re.fullmatch(r"/api/(job|episode|stream|photo|frames|file)/[^/]+", uri.path):
            self.require_owner(uri.path.split("/")[-1])

    def require_owner(self, key):
        if key in server.DEMO_IDS:
            return
        if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{12}(-[0-9]{4})?", key):
            raise ValueError("No such episode in this browser")
        with GUARD:
            if SESSIONS.get(key[:12], (None,))[0] != self.workspace:
                raise ValueError("No such episode in this browser")

    def visible(self):
        with GUARD:
            return {key for key, (owner, _) in SESSIONS.items() if owner == self.workspace
                    and server.JOBS.get(key,{}).get("status") == "done"}

    def reserve(self, uid, req):
        if self.new_cookie:
            raise ValueError("Enable cookies or open the Space in a new tab before generating.")
        if req.get("kind") in ("keep_open", "replay"):
            self.require_owner(req.get("source"))
        if not 1 <= int(req.get("count", 1)) <= 3:
            raise ValueError("Hosted batches allow one to three episodes")
        with GUARD:
            if len(SESSIONS) >= 80 or sum(x[0] == self.workspace for x in SESSIONS.values()) >= 12:
                raise ValueError("Temporary storage full. Export your recordings and try again later.")
            SESSIONS[uid] = self.workspace, None


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    server.RUNS = Path("/tmp/kinetic") / secrets.token_hex(16)
    server.RUNS.mkdir(parents=True)
    threading.Thread(target=cleanup, daemon=True).start()
    print("Kinetic Studio listening on port 7860")
    server.ThreadingHTTPServer(("0.0.0.0", 7860), SpaceHandler).serve_forever()
