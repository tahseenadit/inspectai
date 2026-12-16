"""An agent service that does NOT use linewatch, written with the standard library only.

It follows the lineage payload rules by hand (see docs/lineage-payload.md), the
way a service in another language, or an LLM agent following the --instruct
text, would. It accepts the record either in the X-Linewatch-Lineage header or
in the "_lineage" field of the JSON body, adds its entry, calls a sub-agent
(itself, on /summarize) passing the record on, merges what comes back and
returns it.

    python foreign_agent.py 8020
    linewatch lineage request http://127.0.0.1:8020/review --carry body -d '{"text": "hello"}'
"""

import json
import sys
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8020


def add_entry(lineage, name, summary):
    entry = [uuid.uuid4().hex[:6], lineage.get("c"), name, int(time.time() * 1000) - lineage["t0"],
             None, "ok", summary[:60], None, "foreign-service"]
    lineage["n"].append(entry)
    return entry


def finish(lineage, entry, output):
    entry[4] = int(time.time() * 1000) - lineage["t0"] - entry[3]
    entry[7] = output[:60]


def merge(lineage, returned):
    have = {e[0] for e in lineage["n"]}
    lineage["n"].extend(e for e in returned.get("n", []) if e[0] not in have)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        lineage = body.get("_lineage")
        if lineage is None and self.headers.get("X-Linewatch-Lineage", "").startswith("{"):
            lineage = json.loads(self.headers["X-Linewatch-Lineage"])
        text = body.get("text", "")

        if self.path == "/review":
            me = add_entry(lineage, "reviewer", f"text={text!r}") if lineage else None
            sub_body = {"text": text}
            if lineage:
                sub_body["_lineage"] = dict(lineage, c=me[0])  # pass it on, with us as the caller
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/summarize", json.dumps(sub_body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as resp:
                sub = json.loads(resp.read())
            if lineage:
                merge(lineage, sub.get("_lineage", {}))
            result = {"review": f"looks fine: {sub['summary']}"}
            if lineage:
                finish(lineage, me, result["review"])
        else:  # /summarize
            me = add_entry(lineage, "summarizer", f"text={text!r}") if lineage else None
            time.sleep(0.05)
            result = {"summary": text[:20]}
            if lineage:
                finish(lineage, me, result["summary"])

        if lineage:
            result["_lineage"] = lineage
        out = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
