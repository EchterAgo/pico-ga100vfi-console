#!/usr/bin/env python3
"""A quick OpenCL benchmark: compute speed, card memory and PCIe bandwidth.

It uses only the OpenCL that comes with the NVIDIA driver. Speeds are the best
of a few short runs. Every compute result is also checked: each work group
does the same sums, so a difference between groups means the card computed
something wrong.

    python3 -m ga100vfi.benchmark 0000:03:00.0     prints one JSON object
"""
import ctypes as C
import json
import os
import statistics
import subprocess
import sys
import threading
import time

from . import overclock

P, U, UL, SZ = C.c_void_p, C.c_uint, C.c_uint64, C.c_size_t
GROUP = 256
ITEMS = 1 << 21
SOURCE = """
#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
#define R4(s) s s s s
#define R64(s) R4(R4(R4(s)))
#define TEST(name, T, START, STEP, OUT) \\
__kernel void name(__global uint *out, uint n, float fa, float fb, uint ia) { \\
  uint l = (uint)get_local_id(0); START \\
  for (uint i = 0; i < n; i++) { R64(STEP) } \\
  out[get_global_id(0)] = OUT; }
TEST(fp32, float, float x = l; float a = fa; float b = fb;,
     x = fma(x, a, b);, as_uint(x))
TEST(fp64, double, double x = l; double a = fa; double b = fb;,
     x = fma(x, a, b);, as_uint2(x).x ^ as_uint2(x).y)
TEST(int32, uint, uint x = l;, x = x * ia + l;, x)
#ifdef cl_khr_fp16
TEST(fp16, half2, half2 x = (half2)((half)l, (half)(l + 1));
     half2 a = (half2)((half)fa); half2 b = (half2)((half)fb);,
     x = fma(x, a, b);, as_uint(x))
#endif
/* neighbours touch neighbouring memory, so each access is one full burst */
__kernel void mread(__global const uint4 *p, __global uint *out) {
  size_t g = get_global_id(0), n = get_global_size(0); uint4 s = 0;
  for (uint i = 0; i < 16; i++) s ^= p[g + i * n];
  uint2 c = s.lo ^ s.hi;
  if ((c.x ^ c.y) == 0x5bd1e995u) out[0] = 1; }
__kernel void mwrite(__global uint4 *p, uint v) {
  size_t g = get_global_id(0), n = get_global_size(0);
  for (uint i = 0; i < 16; i++) p[g + i * n] = (uint4)(v); }
"""


class BenchError(Exception):
    """A message meant for the reader."""


class CL:
    def __init__(self, bdf, source=SOURCE):
        try:
            self.l = C.CDLL("libOpenCL.so.1")
        except OSError:
            raise BenchError("OpenCL is not installed (package "
                             "ocl-icd-libopencl1)")
        for f in ("clCreateContext", "clCreateCommandQueue", "clCreateBuffer",
                  "clCreateProgramWithSource", "clCreateKernel",
                  "clEnqueueMapBuffer"):
            getattr(self.l, f).restype = P
        self.dev = self._find(bdf)
        e = C.c_int()
        self.ctx = P(self.l.clCreateContext(None, U(1), C.byref(self.dev),
                                            None, None, C.byref(e)))
        self.ck(e.value, "open the card")
        # bit 1: the card itself times each command
        self.q, self.q2 = (P(self.l.clCreateCommandQueue(
            self.ctx, self.dev, UL(2), C.byref(e))) for _ in range(2))
        self.ck(e.value, "make a queue")
        src = C.c_char_p(source.encode())
        self.prog = P(self.l.clCreateProgramWithSource(
            self.ctx, U(1), C.byref(src), None, C.byref(e)))
        rc = self.l.clBuildProgram(self.prog, U(1), C.byref(self.dev), b"",
                                   None, None)
        if rc:
            log = C.create_string_buffer(4000)
            self.l.clGetProgramBuildInfo(self.prog, self.dev, U(0x1183),
                                         SZ(4000), log, None)
            raise BenchError("the test program did not build: "
                             + log.value.decode(errors="replace")[:300])

    @staticmethod
    def ck(rc, what):
        if rc:
            raise BenchError(f"OpenCL could not {what} (error {rc})")

    def info(self, dev, what, kind):
        v = kind()
        self.ck(self.l.clGetDeviceInfo(dev, U(what), SZ(C.sizeof(v)),
                                       C.byref(v), None), "read the card")
        return v.value

    def _find(self, bdf):
        dom, bus, slot = bdf.split(".")[0].split(":")
        want = (int(dom, 16), int(bus, 16), int(slot, 16))
        n = U()
        plats = (P * 16)()
        if self.l.clGetPlatformIDs(U(16), plats, C.byref(n)):
            n.value = 0
        for p in plats[:min(n.value, 16)]:
            devs, m = (P * 64)(), U()
            if self.l.clGetDeviceIDs(P(p), UL(4), U(64), devs, C.byref(m)):
                continue
            for d in devs[:min(m.value, 64)]:
                d = P(d)
                try:        # NVIDIA: PCI domain, bus, slot
                    if tuple(self.info(d, k, U) for k in
                             (0x400A, 0x4008, 0x4009)) == want:
                        return d
                except BenchError:
                    pass
        raise BenchError("OpenCL does not see this card")

    def buf(self, size, flags=1):
        e = C.c_int()
        b = P(self.l.clCreateBuffer(self.ctx, UL(flags), SZ(size), None,
                                    C.byref(e)))
        self.ck(e.value, "reserve memory")
        return b

    def pinned(self, size):
        """(buffer, address) of system memory the card can copy directly."""
        b, e = self.buf(size, 1 | 16), C.c_int()
        a = self.l.clEnqueueMapBuffer(self.q, b, U(1), UL(3), SZ(0), SZ(size),
                                      U(0), None, None, C.byref(e))
        self.ck(e.value, "reserve system memory")
        return b, a

    def kernel(self, name):
        e = C.c_int()
        k = P(self.l.clCreateKernel(self.prog, name.encode(), C.byref(e)))
        self.ck(e.value, f"start the {name} test")
        return k

    def timed(self, ev, what):
        self.ck(self.l.clWaitForEvents(U(1), C.byref(ev)), what)
        t = []
        for k in (0x1282, 0x1283):
            v = UL()
            self.ck(self.l.clGetEventProfilingInfo(
                ev, U(k), SZ(8), C.byref(v), None), "time a test")
            t.append(v.value)
        self.l.clReleaseEvent(ev)
        return max(t[1] - t[0], 1) / 1e9

    def run(self, k, items, *args):
        for i, a in enumerate(args):
            self.ck(self.l.clSetKernelArg(k, U(i), SZ(C.sizeof(a)),
                                          C.byref(a)), "set up a test")
        ev, g, w = P(), SZ(items), SZ(GROUP)
        self.ck(self.l.clEnqueueNDRangeKernel(
            self.q, k, U(1), None, C.byref(g), C.byref(w), U(0), None,
            C.byref(ev)), "run a test")
        return self.timed(ev, "finish a test")

    def copy(self, a, b, size):
        ev = P()
        self.ck(self.l.clEnqueueCopyBuffer(self.q, a, b, SZ(0), SZ(0),
                                           SZ(size), U(0), None, C.byref(ev)),
                "copy memory")
        return self.timed(ev, "copy memory")

    def move(self, q, b, host, size, to_card, wait=False):
        f = self.l.clEnqueueWriteBuffer if to_card \
            else self.l.clEnqueueReadBuffer
        self.ck(f(q, b, U(int(wait)), SZ(0), SZ(size), P(host), U(0), None,
                  None), "copy over PCIe")

    def finish(self, *qs):
        for q in qs:
            self.ck(self.l.clFlush(q), "copy")
        for q in qs:
            self.ck(self.l.clFinish(q), "copy")


class Watch(threading.Thread):
    """Core clock, temperature and power while a test runs."""

    def __init__(self, bdf):
        super().__init__(daemon=True)
        self.bdf, self.stop, self.rows = bdf, threading.Event(), []

    def run(self):
        try:
            with overclock.Nvml() as nv:
                h = nv.card(self.bdf)
                while not self.stop.wait(0.05):
                    self.rows.append((
                        time.monotonic(),
                        nv.num(h, "nvmlDeviceGetClockInfo", 1),
                        nv.num(h, "nvmlDeviceGetTemperature", 0),
                        nv.num(h, "nvmlDeviceGetPowerUsage")))
        except overclock.OcError:
            pass

    def clock(self, since):
        v = [r[1] for r in self.rows if r[0] >= since and r[1]]
        return round(statistics.median(v)) if v else None

    def top(self, i):
        return max((r[i] for r in self.rows if r[i]), default=None)


def differs(data):
    """How many values are not what every other group got."""
    first = data[:GROUP * 4]
    if data == first * (len(data) // len(first)):
        return 0
    v, f = memoryview(data).cast("I"), memoryview(first).cast("I")
    return sum(x != f[i % GROUP] for i, x in enumerate(v))


def compute(cl, watch, name, per_step):
    """(billion operations per second, core clock, wrong values)"""
    k, out = cl.kernel(name), cl.buf(ITEMS * 4)

    def go(n):
        return cl.run(k, ITEMS, out, U(n), C.c_float(0.75), C.c_float(1.5),
                      U(1664525))
    n = 4
    while (t := go(n)) < 0.05 and n < 1 << 16:
        n *= 4
    n = max(1, min(1 << 18, int(n * 0.35 / t)))
    since = time.monotonic()
    best = min(go(n) for _ in range(3))
    mhz = watch.clock(since + 0.1)
    got = C.create_string_buffer(ITEMS * 4)
    cl.move(cl.q, out, C.addressof(got), ITEMS * 4, False, wait=True)
    cl.l.clReleaseMemObject(out)
    return ITEMS * n * 64 * per_step / best / 1e9, mhz, differs(got.raw)


def system_copy():
    n = 256 << 20
    a, b = C.create_string_buffer(n), C.create_string_buffer(n)
    C.memset(a, 1, n)
    C.memset(b, 1, n)
    best = 9e9
    for _ in range(4):
        t = time.perf_counter()
        C.memmove(b, a, n)
        best = min(best, time.perf_counter() - t)
    return n / best / 1e9


NAMES = {"fp32": "32-bit float", "fp64": "64-bit float",
         "fp16": "16-bit float", "int32": "32-bit integer"}


def measure(bdf, step=lambda n, total, name: None):
    start, cl = time.monotonic(), CL(bdf)
    watch = Watch(bdf)
    watch.start()
    ext = C.create_string_buffer(1 << 14)
    cl.l.clGetDeviceInfo(cl.dev, U(0x1030), SZ(1 << 14), ext, None)
    out = {"sms": cl.info(cl.dev, 0x1002, U), "wrong": 0, "gflops": {},
           "clock": {}, "gbs": {}}
    tests = [t for t in (("fp32", 2), ("fp64", 2), ("fp16", 4), ("int32", 2))
             if t[0] != "fp16" or b"cl_khr_fp16" in ext.value]
    total, n_done = len(tests) + 5, 0

    def tell(name):
        nonlocal n_done
        step(n_done, total, name)
        n_done += 1
    try:
        for name, per in tests:
            tell(NAMES[name])
            v, mhz, bad = compute(cl, watch, name, per)
            out["gflops"][name] = round(v, 1)
            out["clock"][name] = mhz
            out["wrong"] += bad
        size = min(2 << 30, cl.info(cl.dev, 0x1010, UL) // 2) >> 26 << 26
        a, b, small = cl.buf(size), cl.buf(size), cl.buf(4)
        rd, wr = cl.kernel("mread"), cl.kernel("mwrite")
        n = size // 256
        for m in (a, b):
            cl.run(wr, n, m, U(7))
        g = out["gbs"]
        for name, f, moved in (
                ("read", lambda: cl.run(rd, n, a, small), size),
                ("write", lambda: cl.run(wr, n, b, U(9)), size),
                ("copy", lambda: cl.copy(a, b, size), 2 * size)):
            tell(f"card memory {name}")
            since = time.monotonic()
            best = 9e9
            while time.monotonic() - since < 0.4:
                best = min(best, f())
            g[name] = round(moved / best / 1e9, 1)
        tell("PCIe link")
        part = 256 << 20
        (_x, up), (_y, down) = cl.pinned(part), cl.pinned(part)

        def pcie(*ways):
            best = 9e9
            for _ in range(5):
                t = time.perf_counter()
                for q, m, host, to in ways:
                    cl.move(q, m, host, part, to)
                cl.finish(*(w[0] for w in ways))
                best = min(best, time.perf_counter() - t)
            return round(len(ways) * part / best / 1e9, 2)
        one, two = (cl.q, a, up, True), (cl.q2, b, down, False)
        g["to_card"], g["to_system"] = pcie(one), pcie(two)
        g["both"] = pcie(one, two)
        tell("system memory")
        g["system"] = round(system_copy(), 1)
    finally:
        watch.stop.set()
        watch.join(2)
    out["temp"], w = watch.top(2), watch.top(3)
    out["power"] = w and round(w / 1000)
    with overclock.Nvml() as nv:
        h = nv.card(bdf)
        out["pcie"] = [nv.num(h, "nvmlDeviceGetCurrPcieLinkGeneration"),
                       nv.num(h, "nvmlDeviceGetCurrPcieLinkWidth")]
        out["bus"] = nv.num(h, "nvmlDeviceGetMemoryBusWidth")
    out["seconds"] = round(time.monotonic() - start, 1)
    return out


def limits(r, mem_mhz):
    """The most this card could reach with the clocks it ran at, for the
    rows where that is known."""
    out = {}
    for name, lanes in (("fp32", 128), ("fp64", 64), ("fp16", 256)):
        if r["clock"].get(name):
            out[name] = round(r["sms"] * lanes * r["clock"][name] / 1000, 1)
    if mem_mhz and r.get("bus"):
        for k in ("read", "write", "copy"):
            out[k] = round(r["bus"] * mem_mhz * 2 / 8 / 1000, 1)
    gen, width = r.get("pcie") or (None, None)
    lane = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938}.get(gen)
    if lane and width:
        out["to_card"] = out["to_system"] = round(lane * width, 2)
        out["both"] = round(2 * lane * width, 2)
    return out


def run(bdf, step=lambda n, total, name: None):
    """Measure in a separate process, so a driver fault cannot take the
    console down."""
    p = subprocess.Popen(
        [sys.executable, "-m", "ga100vfi.benchmark", bdf], text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    late = threading.Event()

    def stop():
        late.set()
        p.kill()
    timer = threading.Timer(120, stop)
    timer.start()
    r, other = None, ""
    try:
        for line in p.stdout:
            try:
                d = json.loads(line)
                if "step" in d:
                    step(*d["step"])
                else:
                    r = d
            except (ValueError, TypeError):
                other += line
        p.wait()
    finally:
        timer.cancel()
    if late.is_set():
        raise BenchError("the benchmark did not finish in two minutes")
    if not isinstance(r, dict):
        raise BenchError("the benchmark stopped: "
                         + (other.strip()[-200:] or "no reason given"))
    if r.get("error"):
        raise BenchError(r["error"])
    return r


if __name__ == "__main__":
    try:
        print(json.dumps(measure(sys.argv[1], lambda *a: print(
            json.dumps({"step": a}), flush=True))))
    except (BenchError, overclock.OcError) as err:
        print(json.dumps({"error": str(err)}))
        sys.exit(1)
