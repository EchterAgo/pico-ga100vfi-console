#!/usr/bin/env python3
"""Give GA100 cards a memory window (BAR1) this computer has room for.

With an A100 VBIOS a card asks for up to 128 GB of PCI address space at every
power-on. A computer without that much room leaves the card without a window,
and the NVIDIA driver cannot use it. This finds every affected card, picks the
largest window that fits all of them, sets it in each card's resizable-BAR
register and has Linux detect the cards again.

Nothing permanent is written. The size resets at power-on, so the same file
also runs as a startup job. It uses only the standard library because the
startup job is a plain copy of it.
"""
import argparse
import contextlib
import fcntl
import glob
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time

PCI = "/sys/bus/pci"
GA100_IDS = ("0x20c2", "0x2082", "0x20b5")
LARGEST, SMALLEST = 16, 8               # log2(MB): 64 GB down to 256 MB
UNIT = "ga100-memory-window.service"
UNIT_PATH = f"/etc/systemd/system/{UNIT}"
SCRIPT_PATH = "/usr/local/sbin/ga100-memory-window"
OLD_UNIT = "a100-bar1-window.service"   # name used before release 2.0
LOCK_PATH = "/run/ga100-memory-window.lock"
MEMORY_UNLOCK = "/usr/local/sbin/ga100-memory-unlock"    # optional extra

# Set while cards are detached. Reading a card that is being detached would
# kill the reading process, so every BAR0 open asks check_open() first.
PAUSED = threading.Event()


def check_open():
    if PAUSED.is_set():
        raise OSError("the card is being detected again; try again shortly")


def _read(path):
    with open(path) as f:
        return f.read().strip()


def _write(path, text):
    with open(path, "w") as f:
        f.write(text)


def _bar1_entry(fd):
    """(offset of BAR1's capability entry, supported sizes, current size)."""
    def r(o):
        b = os.pread(fd, 4, o)
        if len(b) != 4:
            raise ValueError("PCI configuration space is not readable")
        return struct.unpack("<I", b)[0]
    cap, seen = 0x100, 0
    while cap and r(cap) & 0xFFFF != 0x15 and seen < 64:
        cap, seen = r(cap) >> 20, seen + 1
    if not cap or r(cap) & 0xFFFF != 0x15:
        raise ValueError("this card has no resizable memory window")
    for i in range((r(cap + 8) >> 5) & 7):
        entry = cap + 4 + 8 * i
        ctl = r(entry + 4)
        if ctl & 7 == 1:
            mask = r(entry) >> 4
            return entry, [c for c in range(28) if mask >> c & 1], \
                (ctl >> 8) & 0x3F
    raise ValueError("this card has no resizable memory window")


def set_size(dev, code):
    """Write the BAR1 size (log2 of MB) with memory decoding off. Raises, with
    decoding as it was, when the card does not accept it."""
    fd = os.open(f"{dev}/config", os.O_RDWR)
    try:
        entry, sizes, _now = _bar1_entry(fd)
        if code not in sizes:
            raise ValueError("the card does not support this size")
        ctl = struct.unpack("<I", os.pread(fd, 4, entry + 4))[0]
        cmd = os.pread(fd, 2, 4)
        os.pwrite(fd, struct.pack("<H", struct.unpack("<H", cmd)[0] & ~0x6), 4)
        os.pwrite(fd, struct.pack("<I", (ctl & ~0x3F00) | code << 8),
                  entry + 4)
        if _bar1_entry(fd)[2] != code:
            os.pwrite(fd, cmd, 4)
            raise ValueError("the card did not keep the new size")
    finally:
        os.close(fd)


def size_text(code):
    return f"{1 << code - 10} GB" if code >= 10 else f"{1 << code} MB"


def _rows(dev):
    return [tuple(int(x, 16) for x in ln.split()[:3])
            for ln in _read(f"{dev}/resource").splitlines()]


def _placed(dev):
    """True when BAR1 and BAR3 both have an address."""
    rows = _rows(dev)
    return bool(rows[1][0] and rows[3][0])


def _bridge_windows(dev):
    """(bridge, start, end) Linux chose for every bridge above the card."""
    bar, out = _rows(dev)[1][0], []
    up = os.path.dirname(os.path.realpath(dev))
    while os.path.exists(f"{up}/config"):
        for start, end, flags in _rows(up)[6:]:
            if flags & 0x2200 == 0x2200 and start <= bar <= end:
                out.append((up, start, end))
        up = os.path.dirname(up)
    return out


def _bridge_open(bridge, start, end):
    """True when the bridge's own registers pass this range to the card."""
    with open(f"{bridge}/config", "rb") as f:
        c = f.read(64)
    base, limit, hi_base, hi_limit = struct.unpack_from("<HHII", c, 0x24)
    return ((hi_base << 32 | (base & 0xFFF0) << 16) <= start
            and (hi_limit << 32 | (limit & 0xFFF0) << 16 | 0xFFFFF) >= end)


def _routed(dev):
    return all(_bridge_open(*w) for w in _bridge_windows(dev))


def _open_bridges(dev):
    """Linux can list a window without programming the bridge for it after a
    re-detect; the driver then reads zeros. Write what Linux chose."""
    for bridge, start, end in _bridge_windows(dev):
        if _bridge_open(bridge, start, end):
            continue
        fd = os.open(f"{bridge}/config", os.O_RDWR)
        try:
            os.pwrite(fd, struct.pack("<I", 0), 0x2C)      # closed meanwhile
            os.pwrite(fd, struct.pack("<HH", start >> 16 & 0xFFF0,
                                      end >> 16 & 0xFFF0), 0x24)
            os.pwrite(fd, struct.pack("<I", start >> 32), 0x28)
            os.pwrite(fd, struct.pack("<I", end >> 32), 0x2C)
        finally:
            os.close(fd)


def _works(dev):
    return _placed(dev) and _routed(dev)


def scan(pci=PCI):
    """Every GA100 card with its window size and whether it has an address."""
    out = []
    for dev in sorted(glob.glob(f"{pci}/devices/*")):
        try:
            if (_read(f"{dev}/vendor") != "0x10de"
                    or _read(f"{dev}/device").lower() not in GA100_IDS):
                continue
            card = {"bdf": os.path.basename(dev), "problem": not _works(dev),
                    "driver": (os.path.basename(os.readlink(f"{dev}/driver"))
                               if os.path.islink(f"{dev}/driver") else None),
                    "size": None, "sizes": []}
        except (OSError, ValueError, IndexError):
            continue
        try:
            fd = os.open(f"{dev}/config", os.O_RDONLY)
            try:
                _e, card["sizes"], card["size"] = _bar1_entry(fd)
            finally:
                os.close(fd)
        except (OSError, ValueError):
            pass
        card["size_text"] = (size_text(card["size"])
                             if card["size"] is not None else None)
        out.append(card)
    return out


@contextlib.contextmanager
def _held(path, text):
    """Set a sysfs switch and put it back afterwards; absent is fine."""
    try:
        was = _read(path).split()[0]
        _write(path, text)
    except (OSError, IndexError):
        yield
        return
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            _write(path, was)


def _redetect(names, pci, settle):
    for n in names:
        _write(f"{pci}/devices/{n}/remove", "1")
    time.sleep(settle)
    _write(f"{pci}/rescan", "1")
    for _ in range(20):
        if all(os.path.exists(f"{pci}/devices/{n}/resource") for n in names):
            break
        time.sleep(settle / 4)
    time.sleep(settle)
    return [n for n in names if not os.path.exists(f"{pci}/devices/{n}")]


def _memory_unlock(names):
    """Open the memory clock lock, if the user installed that. It has to
    happen between the repair and the driver. False: do not attach a driver."""
    if not names or not os.path.exists(MEMORY_UNLOCK):
        return True
    try:
        return subprocess.run([sys.executable, MEMORY_UNLOCK, "--startup",
                               *names], timeout=100).returncode != 2
    except subprocess.TimeoutExpired:
        return False
    except OSError:
        return True


def fix(pci=PCI, lock_path=LOCK_PATH, settle=1.0, bind=False, log=print):
    """Repair every affected card. Returns {ok, fixed, failed, note}."""
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cards = [c for c in scan(pci) if c["problem"]]
        failed = {c["bdf"]: "a driver is attached; unload it first"
                  for c in cards if c["driver"]}
        failed.update({c["bdf"]: "the window size could not be read"
                       for c in cards if not c["driver"] and c["size"] is None})
        todo = [c for c in cards if c["bdf"] not in failed]
        names = [c["bdf"] for c in todo]
        if not names:
            return {"ok": not failed, "fixed": {}, "failed": failed}
        # every size all of these cards support, below what just failed
        codes = [k for k in range(LARGEST, SMALLEST - 1, -1)
                 if all(k in c["sizes"] and k < c["size"] for c in todo)]
        done = None
        for n in list(names):       # has an address, only the bridge is shut
            dev = f"{pci}/devices/{n}"
            if _placed(dev):
                _open_bridges(dev)
        if all(_works(f"{pci}/devices/{n}") for n in names):
            codes, done = [], max(c["size"] for c in todo)
        bridges = {os.path.dirname(os.path.realpath(f"{pci}/devices/{n}"))
                   for n in names}
        with contextlib.ExitStack() as st:
            st.enter_context(_held(f"{pci}/drivers_autoprobe", "0"))
            for b in bridges:
                st.enter_context(_held(f"{b}/power/control", "on"))
            for code in codes:
                for n in list(names):
                    try:
                        set_size(f"{pci}/devices/{n}", code)
                    except (OSError, ValueError) as e:
                        names.remove(n)
                        failed[n] = str(e)
                if not names:
                    break
                gone = _redetect(names, pci, settle)
                for n in gone:
                    names.remove(n)
                    failed[n] = ("the card did not come back; do a cold "
                                 "restart")
                if gone:
                    break
                if all(_placed(f"{pci}/devices/{n}") for n in names):
                    for n in names:
                        _open_bridges(f"{pci}/devices/{n}")
                    done = code
                    break
                log(f"{size_text(code)} does not fit")
            if bind and done is not None:   # drivers are still held off here
                bind = _memory_unlock([n for n in names if
                                       _works(f"{pci}/devices/{n}")])
        fixed = {}
        for n in names:
            if _works(f"{pci}/devices/{n}"):
                fixed[n] = next((c["size_text"] for c in scan(pci)
                                 if c["bdf"] == n), None)
            else:
                failed[n] = ("the PCI bridge did not accept the window"
                             if _placed(f"{pci}/devices/{n}")
                             else "no window size fits in this computer")
        if bind and done is not None:
            for n in fixed:         # the driver tried before the repair
                if os.path.isdir(f"{pci}/drivers/nvidia"):
                    with contextlib.suppress(OSError):
                        _write(f"{pci}/drivers/nvidia/bind", n)
                else:               # normal hot-plug path; keeps blacklists
                    with contextlib.suppress(OSError):
                        _write(f"{pci}/devices/{n}/uevent", "add")
        return {"ok": not failed, "fixed": fixed, "failed": failed}


# ---- startup job ----

def _systemctl(*args):
    try:
        return subprocess.run(["systemctl", *args], capture_output=True,
                              text=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def startup_enabled():
    return os.path.exists(UNIT_PATH) and _systemctl("is-enabled", UNIT)


def startup_on():
    """Install and enable the startup job. Returns None or an error text."""
    if not os.path.isdir("/run/systemd/system"):
        return "this computer does not use systemd, so it must be repeated " \
               "after every power-on"
    try:
        os.makedirs(os.path.dirname(SCRIPT_PATH), exist_ok=True)
        shutil.copyfile(os.path.abspath(__file__), SCRIPT_PATH)
        os.chmod(SCRIPT_PATH, 0o755)
        py = shutil.which("python3", path="/usr/bin:/usr/local/bin:/bin") \
            or sys.executable
        _write(UNIT_PATH, f"""[Unit]
Description=Give GA100 cards a memory window that fits this computer
After=systemd-modules-load.service
Before=nvidia-persistenced.service display-manager.service ga100-fuse-console.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart={py} {SCRIPT_PATH} --startup
TimeoutStartSec=300

[Install]
WantedBy=multi-user.target
""")
    except OSError as e:
        return f"the startup job could not be saved: {e}"
    if os.path.exists(f"/etc/systemd/system/{OLD_UNIT}"):
        _systemctl("disable", OLD_UNIT)
        with contextlib.suppress(OSError):
            os.remove(f"/etc/systemd/system/{OLD_UNIT}")
    if not (_systemctl("daemon-reload") and _systemctl("enable", UNIT)):
        return "systemd did not accept the startup job"
    return None


def startup_off():
    _systemctl("disable", UNIT)
    for p in (UNIT_PATH, SCRIPT_PATH):
        with contextlib.suppress(FileNotFoundError):
            os.remove(p)
    _systemctl("daemon-reload")


# ---- who is reading the cards ----

def users(names, proc="/proc"):
    """PIDs that have any of these cards' registers open or mapped."""
    pat = re.compile("(" + "|".join(map(re.escape, names)) + r")/resource\d")
    out = set()
    for d in glob.glob(f"{proc}/[0-9]*"):
        try:
            with open(f"{d}/maps") as f:
                hit = any(pat.search(ln) for ln in f)
            if not hit:
                hit = any(pat.search(os.readlink(x))
                          for x in glob.glob(f"{d}/fd/*")
                          if os.path.islink(x))
        except OSError:
            continue
        if hit:
            out.add(int(os.path.basename(d)))
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Give GA100 cards a memory window that fits this computer.")
    ap.add_argument("--check", action="store_true",
                    help="show the cards and change nothing")
    ap.add_argument("--startup", action="store_true",
                    help="startup job: also attach a driver that is loaded")
    a = ap.parse_args()
    if a.check:
        for c in scan():
            print(f"{c['bdf']}: window {c['size_text'] or 'unknown'}, "
                  + ("NO ADDRESS" if c["problem"] else "ok"))
        return 0
    names = [c["bdf"] for c in scan() if c["problem"]]
    if not names:
        print("every GA100 card has its memory window; nothing to do")
        return 0
    busy = users(names)
    if busy:
        print(f"a program is using a card (PID {sorted(busy)}); not changed")
        return 1
    r = fix(bind=a.startup)
    for n, s in r["fixed"].items():
        print(f"{n}: memory window is now {s}")
    for n, why in r["failed"].items():
        print(f"{n}: not fixed, {why}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
