#!/usr/bin/env python3
"""Stress tests for one card: all free memory, or full compute load.

Memory test: every pass fills the memory with values made from the address,
checks them twice, and does the same with every bit reversed on the next pass.
One block is written once and only read afterwards, to find data that fades.

Full load test: every work group reads the same numbers from different places
and does the same sums, so all groups must get the same answer. This loads the
compute units and the memory together.

Both use only the OpenCL that comes with the NVIDIA driver, watch the card's
own memory error counters, and stop when the card reaches its highest allowed
temperature.

    python3 -m ga100vfi.stress memory 0000:03:00.0 5      minutes
"""
import ctypes as C
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time

from . import benchmark, overclock
from .benchmark import U, UL, BenchError

KINDS = ("memory", "load")
MINUTES = (1, 5, 30, 120)
SILENT = 60                     # seconds without news means the card hangs
BLOCK = 1 << 30
SPARE = 384 << 20               # left for the driver and the desktop
ITEMS = 1 << 20
HOT = (85, 95)                  # core, memory, when the driver names no limit
WORDS = 80
SOURCE = """
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
/* e: 0 wrong values, 1 of them with one wrong bit, 2 examples kept,
   8..39 wrong values per bit, 40.. examples: block, place, right, found */
void note(volatile __global uint *e, uint block, uint at, uint want, uint got) {
  uint d = want ^ got;
  atomic_inc(e);
  if (popcount(d) == 1) atomic_inc(e + 1);
  for (uint b = 0; b < 32; b++) if (d >> b & 1) atomic_inc(e + 8 + b);
  if (e[2] < 8) { uint s = atomic_inc(e + 2);
    if (s < 8) { e[40 + s * 4] = block; e[41 + s * 4] = at;
                 e[42 + s * 4] = want; e[43 + s * 4] = got; } } }
uint4 value(uint at, uint seed, uint flip) {
  uint4 x = ((uint4)(at * 4) + (uint4)(0, 1, 2, 3)) * 0x9E3779B1u ^ seed;
  x ^= x >> 15; x *= 0x85EBCA77u; x ^= x >> 13; return x ^ flip; }
/* neighbours touch neighbouring memory, so each access is one full burst */
__kernel void fill(__global uint4 *p, uint seed, uint flip) {
  uint g = get_global_id(0), n = get_global_size(0);
  for (uint i = 0; i < 16; i++) p[g + i * n] = value(g + i * n, seed, flip); }
__kernel void check(__global const uint4 *p, uint seed, uint flip, uint block,
                    volatile __global uint *e) {
  uint g = get_global_id(0), n = get_global_size(0);
  for (uint i = 0; i < 16; i++) { uint at = g + i * n;
    uint4 v = p[at], w = value(at, seed, flip);
    if (any(v != w)) { uint a[4], b[4]; vstore4(w, 0, a); vstore4(v, 0, b);
      for (uint k = 0; k < 4; k++)
        if (a[k] != b[k]) note(e, block, at * 4 + k, a[k], b[k]); } } }
/* the same 256 numbers over and over */
__kernel void feed(__global double2 *p) {
  size_t g = get_global_id(0); uint l = g % 256;
  p[g] = (double2)(1.0 + l / 256.0, 1.5 + l / 512.0); }
#define S(k) x = fma(x, a, m); y = fma(y, a, m.yx);
#define S4 S(0) S(1) S(2) S(3)
__kernel void load(__global const double2 *p, __global uint *out, uint turns,
                   uint groups, uint shift) {
  uint l = get_local_id(0), r = (uint)get_group_id(0) * 131u + shift;
  double2 x = l, y = l + 1, a = 0.75;
  for (uint i = 0; i < turns; i++) {
    double2 m = p[(size_t)((r + i * 4099u) % groups) * 256 + l];
    S4 S4 }
  uint4 v = as_uint4(x) ^ as_uint4(y);
  out[get_global_id(0)] = v.x ^ v.y * 3u ^ v.z * 5u ^ v.w * 7u; }
/* the right answer is the one two of the first three groups agree on */
__kernel void same(__global const uint *out, volatile __global uint *e) {
  uint g = get_global_id(0), l = g % 256, v = out[g];
  uint w = out[l] == out[l + 512] ? out[l] : out[l + 256];
  if (v != w) note(e, 0, g, w, v); }
"""
FMA_PER_TURN = 8 * 4            # sums per work item and turn


class Sensors(threading.Thread):
    """Temperatures, power, clock and what holds the clock back."""

    class Field(C.Structure):
        _fields_ = [("id", C.c_uint), ("scope", C.c_uint),
                    ("t", C.c_longlong), ("late", C.c_longlong),
                    ("kind", C.c_int), ("rc", C.c_int), ("v", C.c_ulonglong)]

    def __init__(self, bdf):
        super().__init__(daemon=True)
        self.bdf, self.stop = bdf, threading.Event()
        self.now, self.top, self.held, self.n = {}, {}, {}, 0
        self.limit, self.error = list(HOT), None
        self.first = None

    def ecc(self, nv, h):
        out = []
        for kind in (0, 1):
            v = C.c_ulonglong()
            rc = nv.l.nvmlDeviceGetTotalEccErrors(h, kind, 0, C.byref(v))
            out.append(None if rc else v.value)
        return out

    def run(self):
        try:
            with overclock.Nvml() as nv:
                h = nv.card(self.bdf)
                for i, kind in ((0, 3), (1, 2)):
                    v = nv.num(h, "nvmlDeviceGetTemperatureThreshold", kind)
                    if v and 60 <= v <= 110:
                        self.limit[i] = v
                self.first = self.ecc(nv, h)
                while not self.stop.wait(0.25):
                    self.read(nv, h)
        except overclock.OcError as e:
            self.error = str(e)

    def read(self, nv, h):
        f = self.Field(id=82)       # memory temperature
        rc = nv.l.nvmlDeviceGetFieldValues(h, 1, C.byref(f))
        why = C.c_ulonglong()
        nv.l.nvmlDeviceGetCurrentClocksThrottleReasons(h, C.byref(why))
        w = nv.num(h, "nvmlDeviceGetPowerUsage")
        ecc = self.ecc(nv, h)
        now = {"temp": nv.num(h, "nvmlDeviceGetTemperature", 0),
               "mtemp": None if rc or f.rc else f.v & 0xFFFFFFFF or None,
               "power": w and round(w / 1000),
               "clock": nv.num(h, "nvmlDeviceGetClockInfo", 1)}
        for k, v in now.items():
            if v:
                self.top[k] = max(v, self.top.get(k, 0))
        for k, bits in (("power", 0x4 | 0x80), ("heat", 0x20 | 0x40),
                        ("slowdown", 0x8)):
            self.held[k] = self.held.get(k, 0) + bool(why.value & bits)
        now["ecc"] = [None if a is None or b is None else max(0, a - b)
                      for a, b in zip(ecc, self.first)]
        self.n += 1
        self.now = now

    def hot(self):
        t, m = self.now.get("temp"), self.now.get("mtemp")
        if t and t >= self.limit[0]:
            return f"the core reached {t} °C"
        if m and m >= self.limit[1]:
            return f"the memory reached {m} °C"
        return None


class Test:
    def __init__(self, kind, bdf, minutes, tell):
        self.kind, self.end = kind, minutes * 60
        self.tell, self.halt, self.why = tell, False, None
        self.done = None
        self.cl = benchmark.CL(bdf, SOURCE)
        self.log = self.cl.buf(WORDS * 4)
        self.host = (C.c_uint * WORDS)()
        self.clear()
        self.s = Sensors(bdf)
        self.bdf = bdf
        self.r = {"kind": kind, "minutes": minutes, "passes": 0, "errors": 0,
                  "again": 0, "faded": 0, "one_bit": 0, "bits": [0] * 32,
                  "examples": [], "gb": 0, "moved": 0, "speed": 0}

    def clear(self):
        C.memset(self.host, 0, WORDS * 4)
        self.cl.move(self.cl.q, self.log, C.addressof(self.host), WORDS * 4,
                     True, wait=True)

    def found(self, where, details=True):
        """Wrong values since the last look. Details go into the result."""
        self.cl.move(self.cl.q, self.log, C.addressof(self.host), WORDS * 4,
                     False, wait=True)
        n = self.host[0]
        if n and not details:
            self.clear()
        elif n:
            self.r["one_bit"] += self.host[1]
            for b in range(32):
                self.r["bits"][b] += self.host[8 + b]
            for i in range(min(self.host[2], 8)):
                if len(self.r["examples"]) < 8:
                    b, at, want, got = self.host[40 + i * 4:44 + i * 4]
                    self.r["examples"].append(
                        {"at": b * BLOCK + at * 4, "want": want, "got": got,
                         "when": where})
            self.clear()
        return n

    def news(self, force=False):
        """Once a second; also decides whether to stop."""
        t = time.monotonic()
        if self.s.error:
            raise BenchError(self.s.error)
        self.why = self.why or self.s.hot()
        if self.why or t - self.start >= self.end:
            self.halt = True
        if force or t - self.said >= 1:
            r, dt = self.r, max((self.done or t) - self.start, 0.001)
            r["speed"] = round(r["moved"] / dt, 1)
            self.tell({**{k: r[k] for k in ("kind", "passes", "errors", "gb",
                                            "moved", "speed")},
                       **self.s.now, "t": round(dt), "of": self.end})
            self.said = t
        return self.halt

    def go(self):
        self.s.start()
        try:
            for _ in range(40):
                if self.s.now or self.s.error:
                    break
                time.sleep(0.1)
            self.start = time.monotonic()
            self.said = 0
            getattr(self, self.kind)()
            self.done = time.monotonic()
            self.s.stop.wait(0.6)       # the last errors reach the counters
            self.news(True)
        finally:
            self.s.stop.set()
            self.s.join(3)
        r, s = self.r, self.s
        r["seconds"] = round(self.done - self.start)
        r["top"], r["limit"] = s.top, s.limit
        r["ecc"] = s.now.get("ecc", [None, None])
        r["held"] = {k: round(100 * v / max(s.n, 1))
                     for k, v in s.held.items()}
        r["hot"] = self.why
        r["early"] = r["seconds"] < self.end - 1
        return r

    # ---- memory ----

    def blocks(self):
        with overclock.Nvml() as nv:
            m = (C.c_ulonglong * 3)()
            nv.ck(nv.l.nvmlDeviceGetMemoryInfo(nv.card(self.bdf), C.byref(m)),
                  "read the memory size")
        left, out = m[1] - SPARE, []
        while left >= 64 << 20:
            size = min(BLOCK, left >> 26 << 26)
            b = None
            try:
                b = self.cl.buf(size)
                self.cl.run(self.fill, size // 256, b, U(0), U(0))
            except BenchError:      # the desktop took some meanwhile
                if b:
                    self.cl.l.clReleaseMemObject(b)
                break
            out.append((b, size))
            left -= size
        if len(out) < 2:
            raise BenchError("there is too little free memory on the card")
        return out

    def memory(self):
        r, run = self.r, self.cl.run
        self.fill, check = self.cl.kernel("fill"), self.cl.kernel("check")
        all_ = self.blocks()
        r["gb"] = round(sum(s for _b, s in all_) / 1e9, 2)
        (held, hsize), work = all_[0], all_[1:]
        size = sum(s for _b, s in work)

        def seed(n, i):
            return U((n * 0x9E3779B9 + i * 0x7F4A7C15 + 1) & 0xFFFFFFFF)
        keep = (seed(0x5EED, 0), U(0))
        run(self.fill, hsize // 256, held, *keep)
        bug = os.environ.get("GA100_STRESS_BUG")    # proves that errors show
        while not self.halt:
            n = r["passes"]
            flip = U(0xFFFFFFFF if n % 2 else 0)

            def each(k, *more):
                for i, (b, s) in enumerate(work, 1):
                    run(k, s // 256, b, seed(n // 2, i), flip,
                        *((U(i), *more) if more else ()))
                    if self.news():
                        return False
                r["moved"] += size / 1e9
                return True
            if not each(self.fill):
                break
            if bug and n == int(bug):
                v = U(0xDEADBEEF)
                self.cl.move(self.cl.q, work[0][0], C.addressof(v), 4, True,
                             wait=True)
            whole = each(check, self.log)
            first = self.found("first read")
            if not whole:
                r["errors"] += first
                break
            whole = each(check, self.log)
            again = self.found("second read", not first)
            r["errors"] += max(first, again)
            r["again"] += again
            run(check, hsize // 256, held, *keep, U(0), self.log)
            r["moved"] += hsize / 1e9
            faded = self.found("kept data")
            if faded:
                r["faded"] += faded
                r["errors"] += faded
                run(self.fill, hsize // 256, held, *keep)
            if whole:
                r["passes"] += 1

    # ---- full load ----

    def load(self):
        r, cl = self.r, self.cl
        k, same = cl.kernel("load"), cl.kernel("same")
        with overclock.Nvml() as nv:
            m = (C.c_ulonglong * 3)()
            nv.ck(nv.l.nvmlDeviceGetMemoryInfo(nv.card(self.bdf), C.byref(m)),
                  "read the memory size")
        size = min(4 << 30, (m[1] - SPARE) // 2) >> 26 << 26
        if size < 256 << 20:
            raise BenchError("there is too little free memory on the card")
        data, out = cl.buf(size), cl.buf(ITEMS * 4)
        cl.run(cl.kernel("feed"), size // 16, data)
        r["gb"] = round(size / 1e9, 2)
        groups = size // 16 // 256
        turns = 256
        t = cl.run(k, ITEMS, data, out, U(turns), U(groups), U(0))
        turns = max(64, min(1 << 16, int(turns * 0.15 / t)))
        bug = os.environ.get("GA100_STRESS_BUG")
        while not self.news():
            n = r["passes"]
            cl.run(k, ITEMS, data, out, U(turns), U(groups),
                   U(n * 7919 % groups))
            if bug and n == int(bug):
                v = U(0xDEADBEEF)
                cl.move(cl.q, out, C.addressof(v), 4, True, wait=True)
            cl.run(same, ITEMS, out, self.log)
            r["errors"] += self.found("sums")
            r["passes"] += 1
            # thousands of billion sums; each counts as two operations
            r["moved"] += ITEMS * turns * FMA_PER_TURN * 2 / 1e12


def verdict(r):
    """(passed, text)."""
    fixed, lost = (r.get("ecc") or [None, None])
    if r["errors"]:
        return False, f"{r['errors']:,} wrong " + (
            "value" if r["errors"] == 1 else "values") + " found"
    if lost:
        return False, f"{lost} memory errors could not be corrected"
    if fixed:
        return False, f"the card had to correct {fixed} memory errors"
    if r.get("hot"):
        return False, f"stopped because {r['hot']}"
    if r.get("early"):
        return None, "stopped early, no errors until then"
    return True, "no errors"


class Runner:
    """One test in its own process, so a driver fault cannot take the console
    down. stop() ends it and still gives the result."""

    def __init__(self, kind, bdf, minutes):
        self.stopped = False
        self.p = subprocess.Popen(
            [sys.executable, "-m", "ga100vfi.stress", kind, bdf,
             str(minutes)], text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def stop(self):
        self.stopped = True
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)

    def run(self, tell=lambda d: None):
        lines: queue.Queue = queue.Queue()

        def pump():
            for line in self.p.stdout:
                lines.put(line)
            lines.put(None)
        threading.Thread(target=pump, daemon=True).start()
        r, other = None, ""
        try:
            while True:
                try:
                    line = lines.get(timeout=SILENT)
                except queue.Empty:
                    raise BenchError("the card stopped answering. Do a cold "
                                     "restart before you use it again")
                if line is None:
                    break
                try:
                    d = json.loads(line)
                except ValueError:
                    d = None
                if not isinstance(d, dict):
                    other += line
                elif "now" in d:
                    tell(d["now"])
                else:
                    r = d
        finally:
            if self.p.poll() is None:
                try:
                    self.p.wait(5)
                except subprocess.TimeoutExpired:
                    self.p.kill()
        if r is None:
            raise BenchError("the test stopped: " + (
                other.strip()[-200:] or "the driver ended it. Settings that "
                "are too high often cause this"))
        if r.get("error"):
            raise BenchError(r["error"])
        return r


def main(kind, bdf, minutes):
    t = Test(kind, bdf, minutes,
             lambda d: print(json.dumps({"now": d}), flush=True))

    def stop(*_a):
        t.halt = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return t.go()


if __name__ == "__main__":
    try:
        if len(sys.argv) != 4 or sys.argv[1] not in KINDS:
            raise BenchError("use: memory|load <card> <minutes>")
        print(json.dumps(main(sys.argv[1], sys.argv[2], float(sys.argv[3]))))
    except (BenchError, overclock.OcError) as err:
        print(json.dumps({"error": str(err)}))
        sys.exit(1)
