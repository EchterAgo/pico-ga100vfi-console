"""The computer's own log for the System log tab, read only.

The systemd journal has the kernel, driver, service and syslog messages of this
and earlier startups. Computers without it fall back to the syslog file.
Passwords, wallets and tokens are masked before anything leaves this module,
because the console can be opened by anyone on the network.
"""
import json
import os
import re
import shutil
import subprocess
import threading
from datetime import datetime

SOURCES = ("all", "gpu", "kernel", "console")
LEVELS = (3, 4, 7)              # errors, plus warnings, everything
MOST = 2000                     # lines per answer
DEADLINE = 10                   # seconds for one search
FILES = ("/var/log/syslog", "/var/log/messages")
GPU = re.compile(r"nvrm|nvidia|\bxid\b|gpu_unlock|ga100|\b10de\b", re.I)
XID = re.compile(r"NVRM: Xid \(")
GPU_FROM = ("_TRANSPORT=kernel", "SYSLOG_IDENTIFIER=nvidia-persistenced",
            "SYSLOG_IDENTIFIER=(udev-worker)", "SYSLOG_IDENTIFIER=modprobe",
            "SYSLOG_IDENTIFIER=systemd-modules-load",
            "UNIT=ga100-memory-window.service", "UNIT=ga100-overclock.service",
            "_SYSTEMD_UNIT=ga100-memory-window.service",
            "_SYSTEMD_UNIT=ga100-overclock.service")
# the console's own page requests would drown everything else
OWN = re.compile(r'"(GET|POST|HEAD) /\S* HTTP/')
MASK = "[hidden]"
_WORD = r"pass(?:word|wd|phrase)?|token|secret|wallet|api[-_]?key"
SECRETS = (
    (re.compile(r"(\w+://[^\s:/@]+:)[^\s/@]+(@)"), r"\1" + MASK + r"\2"),
    (re.compile(r"((?:^|\s)-w[ =]?)[^\s;]{6,}"), r"\1" + MASK),
    (re.compile(rf"(--(?:{_WORD})[ =])[^\s;]+", re.I), r"\1" + MASK),
    (re.compile(rf"(\b\w*(?:{_WORD})[\"']?\s*[=:]\s*[\"']?)[^\s;,\"']+", re.I),
     r"\1" + MASK),
    (re.compile(r"(\bbearer\s+)[^\s;,\"']+", re.I), r"\1" + MASK),
    (re.compile(r"\b(?:gh[pousr]_|github_pat_|glpat-|sk-)[\w-]{10,}"), MASK))
MINER = re.compile(r"((?:^|\s)-(?:u|p|user)[ =])[^\s;]+")


def mask(text):
    for find, put in SECRETS:
        text = find.sub(put, text)
    if "stratum" in text:
        text = MINER.sub(r"\1" + MASK, text)
    return text


def clean(text):
    text = mask(text)
    return "".join(c if c.isprintable() or c in "\n\t" else " "
                   for c in text)[:2000].rstrip()


def _text(v):
    if isinstance(v, list):     # not valid text: the journal sends bytes
        try:
            return bytes(v).decode(errors="replace")
        except (TypeError, ValueError):
            return " ".join(map(str, v))
    return v or ""


def boots():
    """The latest startups, newest first: [{n, start, end}]."""
    try:
        p = subprocess.run(["journalctl", "--list-boots", "--no-pager", "-o",
                            "json"], capture_output=True, text=True,
                           timeout=DEADLINE)
        rows = json.loads(p.stdout)
        out = [{"n": int(r["index"]), "start": r["first_entry"] / 1e6,
                "end": r["last_entry"] / 1e6} for r in rows]
    except (OSError, ValueError, KeyError, TypeError,
            subprocess.TimeoutExpired):
        out = []                # older systemd: only this startup is offered
    out.sort(key=lambda b: -b["n"])
    return out[:12] or [{"n": 0, "start": None, "end": None}]


def _journal(level, source, boot):
    cmd = ["journalctl", f"--boot={boot}", f"--priority={level}", "--reverse",
           "--output=json", "--no-pager", "--quiet"]
    if source == "kernel":
        cmd.append("--dmesg")
    elif source == "console":
        cmd.append("--unit=ga100-*")
    elif source == "gpu":       # indexed fields first, or a big log is slow
        cmd += [x for m in GPU_FROM for x in (m, "+")][:-1]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    over = threading.Event()

    def stop():
        over.set()
        p.kill()
    late = threading.Timer(DEADLINE, stop)
    late.start()
    try:
        for line in p.stdout:
            try:
                d = json.loads(line)
                yield {"t": int(d["__REALTIME_TIMESTAMP"]) / 1e6,
                       "level": int(d.get("PRIORITY") or 6),
                       "from": _text(d.get("SYSLOG_IDENTIFIER")
                                     or d.get("_COMM")) or "system",
                       "text": _text(d.get("MESSAGE"))}
            except (ValueError, KeyError, TypeError):
                continue
        if over.is_set():
            yield None          # ran out of time
    finally:
        late.cancel()
        p.kill()
        p.wait()
        p.stdout.close()


def _file(path):
    """The end of a syslog file, newest first. It has no levels."""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - (4 << 20)))
        lines = f.read().decode(errors="replace").splitlines()
    for line in reversed(lines):
        m = re.match(r"(\w{3}\s+\d+ [\d:]{8}|\d{4}-\S+) \S+ ([^:\[]+)"
                     r"(?:\[\d+\])?: (.*)", line)
        yield {"t": None, "when": m[1] if m else "", "level": None,
               "from": m[2] if m else "", "text": m[3] if m else line}


def totals(boot):
    """Errors, warnings and driver-reported GPU faults of one startup."""
    out = {"errors": 0, "warnings": 0, "faults": 0, "last": None}
    rows = _journal(4, "all", boot)
    try:
        for r in rows:
            if r is None:
                return None     # too many to count in time
            out["errors" if r["level"] <= 3 else "warnings"] += 1
            if XID.search(r["text"]):
                out["faults"] += 1
                out["last"] = out["last"] or datetime.fromtimestamp(
                    r["t"]).strftime("%Y-%m-%d %H:%M")
    finally:
        rows.close()
    return out


def read(level=4, source="all", boot=0, find="", count=200, cards=()):
    if level not in LEVELS or source not in SOURCES \
            or not -1000 <= boot <= 0:
        return {"error": "choose one of the listed options"}
    count = max(1, min(MOST, count))
    out = {"lines": [], "more": False, "late": False, "note": None,
           "totals": None}
    if shutil.which("journalctl"):
        rows, out["kind"], out["boots"] = _journal(level, source, boot), \
            "journal", boots()
        out["totals"] = totals(boot)
    else:
        path = next((p for p in FILES if os.access(p, os.R_OK)), None)
        if not path:
            return {**out, "kind": None, "boots": [],
                    "note": "No system log was found on this computer."}
        rows, out["kind"], out["boots"] = _file(path), "file", []
        out["note"] = f"This computer has no journal. Showing {path}, " \
                      "which does not say how serious a message is."
    slots = [c.split(":", 1)[-1].lower() for c in cards]
    find = find.strip().lower()[:200]
    try:
        for r in rows:
            if r is None:
                out["late"] = True
                break
            if OWN.search(r["text"]):
                continue
            if source == "gpu" and not GPU.search(r["text"] + " " + r["from"]) \
                    and not any(s in r["text"].lower() for s in slots):
                continue
            r["text"], r["from"] = clean(r["text"]), clean(r["from"])
            # searching the masked text never confirms a hidden value
            if not r["text"] or find and find not in (
                    r["from"] + " " + r["text"]).lower():
                continue
            last = out["lines"][-1] if out["lines"] else None
            if last and (last["text"], last["from"], last["level"]) == (
                    r["text"], r["from"], r["level"]):
                last["times"] = last.get("times", 1) + 1
                continue
            if len(out["lines"]) == count:
                out["more"] = True
                break
            out["lines"].append(r)
    finally:
        rows.close()
    for r in out["lines"]:
        if r["t"]:
            r["when"] = datetime.fromtimestamp(r["t"]).strftime(
                "%Y-%m-%d %H:%M:%S")
        del r["t"]
    for b in out["boots"]:
        for k in ("start", "end"):
            b[k] = b[k] and datetime.fromtimestamp(b[k]).strftime(
                "%Y-%m-%d %H:%M")
    return out
