"""hbm_probe — read-only HBM topology probe for the fuse console HBM tab.

Data layer adapted from matstatman/hbmmon (hbmmap.py): the fuse shadows,
per-GPC TPC status, the self-describing CFG1 unicast liveness map, and the
per-stack HBM temperature read from the FB Falcon's own latched TEMPERATURE
WDR (the DATA latch is a pure read — no arming, no writes). ZERO register
writes, ever — this is safe with the miner running and honours the
console's /api-live safety model.

Reader selection (same BAR0 window either way):
  * nvidia driver bound  -> /dev/gpcprobe ioctl (gpcprobe.ko; reads are
    unrestricted, writes are kernel-allowlisted elsewhere)
  * nvidia driver gone   -> /sys/.../resource0 mmap (the console's own
    fuse-probe path)

The GA100 FBPA->stack map (STACKS) is the measured 170HX map; the A100
80GB PCIe (same GA100 die, 5 live stacks) matches it bit for bit — the
dead F slots land on FBP 6/11 on both. CFG1 liveness is the ground truth;
the fuse words only classify WHY a slot is dark (harvested vs defective).
"""
import fcntl
import mmap
import os
import re
import struct
import subprocess
from datetime import datetime

from ..barwindow import check_open
from ..fusedump import find_ga100s
from . import hbmmap as hm

GP_IOC_MAGIC = 0x47
GP_IOC_INFO = (0 << 30) | (0 << 16) | (GP_IOC_MAGIC << 8) | 1
GP_IOC_READ32 = (3 << 30) | (12 << 16) | (GP_IOC_MAGIC << 8) | 2

OFF_CHIPID = 0x00000000
OFF_GPC_DIS, OFF_GPC_DEF = 0x00820350, 0x008205C4
OFF_FBP_DIS, OFF_FBP_DEF = 0x00820364, 0x008205CC
OFF_NVL_DIS, OFF_NVL_DEF = 0x00820684, 0x0082068C
OFF_PCIE_DIS = 0x00820394
OFF_GEN3_DIS = 0x00820580
OFF_TPC_STATUS = 0x00820C38          # + i*4, one dword per GPC

FBPA_UC_BASE, FBPA_UC_STRIDE = 0x00900000, 0x00004000
FBPA_UC_COUNT = 24
FBPA_UC_CFG1, FBPA_UC_DATA = 0x0204, 0x3CBC

# measured GA100 FBPA->stack map (hbmmon): letter -> (FBP, FBP)
STACKS = (
    ("A", (0, 2)),    # FBPA 0,1,4,5
    ("B", (3, 5)),    # FBPA 6,7,10,11
    ("C", (7, 9)),    # FBPA 14,15,18,19
    ("D", (8, 10)),   # FBPA 16,17,20,21
    ("E", (1, 4)),    # FBPA 2,3,8,9
    ("F", (6, 11)),   # FBPA 12,13,22,23
)

BDF_RE = re.compile(r"([0-9a-fA-F]{4}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})"
                    r"\.([0-7])")

# WHOLE-string PCI address: optional 4-hex (sysfs) or 8-hex (nvidia-smi)
# domain. Strict on purpose — hbm_info must never let prose through.
BDF_STRICT_RE = re.compile(
    r"\A(?:([0-9a-fA-F]{4}|[0-9a-fA-F]{8}):)?"
    r"([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])\Z")


def canonical_bdf(raw):
    """Validate `raw` as a PCI address, canonicalized to the sysfs form.

    Accepts nvidia-smi's 8-hex-domain spelling 00000000:03:00.0 and the
    plain 0000:03:00.0; returns the lowercased 4-domain address, or None
    when raw is not exactly an address. A driver-less host's
    'NVIDIA-SMI has failed...' banner must never become a bdf (the bench
    2026-12-07 incident that made the banner a sysfs device name).
    """
    s = (raw or "").strip().lower()
    m = BDF_STRICT_RE.match(s)
    if not m:
        return None
    dom = (m.group(1) or "0000")[-4:]
    return f"{dom}:{m.group(2)}:{m.group(3)}.{m.group(4)}"


def default_bdf(sysfs_root="/sys/bus/pci/devices"):
    """Resolve the target bdf when no ?bdf= was given: (bdf, note, error).

    nvidia-smi is only trusted when it RAN (returncode 0) AND its
    pci.bus_id parses as a real address. On driver-less hosts — the
    NORMAL surgery state — nvidia-smi exits non-zero with a banner, so
    fall back to a sysfs GA100 scan: find_ga100s from fusedump, the
    same helper service.valid_bdf uses (vendor 0x10de + GA100 device
    ids; importable stdlib-only, no scan duplicated here). Multiple
    GA100s: take the first, sorted (find_ga100s returns sorted), with
    an honest note — mirroring service.effective_bdf/default_note.
    """
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id,name",
                            "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        if p.returncode == 0:
            for line in p.stdout.strip().splitlines():
                bdf = canonical_bdf(line.split(",")[0])
                if bdf:
                    return bdf, None, None
    except (OSError, subprocess.TimeoutExpired):
        pass
    cards = find_ga100s(sysfs_root)
    if cards:
        note = (f"{len(cards)} GA100s present ({', '.join(cards)}) — "
                f"using {cards[0]}; pass ?bdf= to pick another"
                if len(cards) > 1 else None)
        return cards[0], note, None
    return None, None, ("no GA100 found on this host — insert the card "
                        "or pass ?bdf=")


def _bdf_key(bdf):
    m = BDF_RE.search(bdf or "")
    if not m:
        return None
    bus = int(m.group(2), 16)
    devfn = (int(m.group(3), 16) << 3) | int(m.group(4), 16)
    return (bus << 8) | devfn


def _reader_gpcprobe(bdf):
    """(rd, source, closer) via /dev/gpcprobe; raises OSError if absent."""
    fd = os.open("/dev/gpcprobe", os.O_RDWR)
    try:
        buf = bytes(4 * 17)
        out = fcntl.ioctl(fd, GP_IOC_INFO, buf, True)
        count = struct.unpack_from("<I", out, 0)[0]
        bdfs = struct.unpack_from("<16I", out, 4)
        want = _bdf_key(bdf)
        if want is None or want not in bdfs[:count]:
            raise OSError("bdf not mapped by gpcprobe.ko")
        idx = bdfs[:count].index(want)
    except OSError:
        os.close(fd)
        raise

    def rd(off):
        b = struct.pack("<III", idx, off, 0)
        o = fcntl.ioctl(fd, GP_IOC_READ32, b, True)
        return struct.unpack("<III", o)[2]

    return rd, "gpcprobe", lambda: os.close(fd)


def _reader_resource0(bdf):
    """(rd, source, closer) via sysfs resource0 (driver must be unbound)."""
    path = f"/sys/bus/pci/devices/{bdf}/resource0"
    check_open()
    f = os.open(path, os.O_RDWR | os.O_SYNC | os.O_CLOEXEC)
    try:
        mm = mmap.mmap(f, 0x1000000, mmap.MAP_SHARED, mmap.PROT_READ)
    except (OSError, ValueError):
        os.close(f)
        raise

    def rd(off, _mm=mm):
        return struct.unpack_from("<I", _mm, off)[0]

    if rd(OFF_CHIPID) == 0xFFFFFFFF:
        mm.close()
        os.close(f)
        raise OSError("BAR0 unreadable (link down / bus hung)")
    return rd, "resource0", lambda: (mm.close(), os.close(f))


def _smi(bdf):
    try:
        p = subprocess.run(
            ["nvidia-smi", f"--id={bdf}", "--query-gpu=name,memory.total,"
             "driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if p.returncode or "," not in p.stdout:
            return {"error": (p.stdout + p.stderr).strip()[:200]}
        name, mem, drv = [s.strip() for s in p.stdout.split(",", 2)]
        return {"name": name, "mem_total_mib": int(mem), "driver": drv}
    except (OSError, subprocess.TimeoutExpired, ValueError) as e:
        return {"error": str(e)}


def collect(rd, bdf, smi):
    """One card's read-only HBM picture. No writes, ever."""
    live = []
    for f in range(FBPA_UC_COUNT):
        cfg1 = rd(FBPA_UC_BASE + f * FBPA_UC_STRIDE + FBPA_UC_CFG1)
        if (cfg1 & 0xFFFF0000) != 0xBADF0000:
            live.append(f)
    live_set = set(live)
    fbp_dis = rd(OFF_FBP_DIS)
    fbp_def = rd(OFF_FBP_DEF)

    stacks = []
    for letter, (f0, f1) in STACKS:
        fbpas = sorted({2 * f0, 2 * f0 + 1, 2 * f1, 2 * f1 + 1})
        live_f = [f for f in fbpas if f in live_set]
        dead_f = [f for f in fbpas if f not in live_set]
        if not live_f:
            state = ("defective" if ((fbp_def >> f0) & 1) or ((fbp_def >> f1) & 1)
                     else "harvested")
            temp = None
        else:
            data = rd(FBPA_UC_BASE + live_f[0] * FBPA_UC_STRIDE + FBPA_UC_DATA)
            hi = data >> 24
            temp = (hi & 0x7F) if (hi & 0x80) == 0 else None
            # a stack can lose ONE of its two FBP pairs (harvest lands on
            # different FBP pairs per die) — that is degraded, not active
            state = "active" if not dead_f else "degraded"
        stacks.append({"letter": letter, "fbp": [f0, f1], "state": state,
                       "temp": temp, "live_fbpas": live_f,
                       "dead_fbpas": dead_f,
                       # "SK Hynix 16Gb HBM2E · 2022-W31 · serial ..." once a
                       # DEVICE_ID decode exists (needs sweep writes + a
                       # driver that passes them); None -> UI hides the row
                       "identity": None,
                       # FBPA f belongs to FBP f//2 — name the dead FBP
                       "dead_fbps": sorted({f // 2 for f in dead_f})})

    def fbp_state(f):
        if fbp_def >> f & 1:
            return "defective"
        if fbp_dis >> f & 1:
            return "harvested"
        return "active"

    return {
        "bdf": bdf,
        "chipid": rd(OFF_CHIPID),
        "ga100": (rd(OFF_CHIPID) >> 24) & 0xFF == 0x17,   # GA100 chip id 0x17xxxxxx
        "live_fbpas": live,
        "stacks": stacks,
        "fbp_dis": fbp_dis, "fbp_def": fbp_def,
        "fbp_state": [fbp_state(f) for f in range(12)],
        "gpc_dis": rd(OFF_GPC_DIS), "gpc_def": rd(OFF_GPC_DEF),
        "tpc": [rd(OFF_TPC_STATUS + 4 * i) & 0xFF for i in range(8)],
        # the word is a remove-only bitmask of DEAD TPCs: live = 8 - popcount
        "tpc_live": [8 - bin(rd(OFF_TPC_STATUS + 4 * i) & 0xFF).count("1")
                     for i in range(8)],
        "nvl_dis": rd(OFF_NVL_DIS), "nvl_def": rd(OFF_NVL_DEF),
        "pcie_lanes_on": 16 - bin(rd(OFF_PCIE_DIS) & 0xFFFF).count("1"),
        "gen3_dis": rd(OFF_GEN3_DIS) & 1,
        "smi": smi,
    }


def read_stack_temps(rd):
    """[{stack, state, temp}] with as few reads as possible: the first
    memory controller that answers speaks for its stack. No writes."""
    fbp_def, out = rd(OFF_FBP_DEF), []
    for letter, (f0, f1) in STACKS:
        temp, state = None, "defective" if (fbp_def >> f0 | fbp_def >> f1) & 1 \
            else "harvested"
        for f in sorted((2 * f0, 2 * f0 + 1, 2 * f1, 2 * f1 + 1)):
            base = FBPA_UC_BASE + f * FBPA_UC_STRIDE
            if rd(base + FBPA_UC_CFG1) & 0xFFFF0000 == 0xBADF0000:
                continue
            state, hi = "active", rd(base + FBPA_UC_DATA) >> 24
            # bit 7 set: not a valid reading
            temp = hi if 0 < hi < 0x80 else None
            break
        out.append({"stack": letter, "state": state, "temp": temp})
    return out


def read_sm_count(rd):
    """Working SMs: each GPC word marks its missing TPCs, a TPC has 2 SMs.
    None when any word is not a real reading."""
    words = [rd(OFF_TPC_STATUS + 4 * i) for i in range(8)]
    if any(w > 0xFF for w in words):
        return None
    return sum(8 - bin(w).count("1") for w in words) * 2


def live_details(bdf):
    """{stacks, sm}: memory temperature of every stack and the SM count, or
    {} when the card cannot be read. Only call it while the driver runs: the
    chip does not refresh the temperatures without it."""
    try:
        rd, _source, close = _reader_resource0(bdf)
    except (OSError, ValueError):
        return {}
    try:
        return {"stacks": read_stack_temps(rd), "sm": read_sm_count(rd)}
    finally:
        close()


def hbm_info(bdf=None, sysfs_root="/sys/bus/pci/devices"):
    """GET /api/hbm payload. Tries gpcprobe (driver bound) then resource0.

    Response hygiene: the 'bdf' field is always null or a valid canonical
    address — never prose. 'tried' names every reader that failed and why.
    """
    note = None
    if bdf:
        cand = canonical_bdf(bdf)
        if cand is None:
            return {"bdf": None,
                    "error": f"not a PCI address: {str(bdf)[:160]}"}
        bdf = cand
    else:
        bdf, note, error = default_bdf(sysfs_root)
        if bdf is None:
            return {"bdf": None, "error": error}
    err = []
    for opener in (_reader_gpcprobe, _reader_resource0):
        try:
            rd, source, closer = opener(bdf)
        except OSError as e:
            err.append(f"{opener.__name__}: {e}")
            continue
        try:
            out = collect(rd, bdf, _smi(bdf))
            out["source"] = source
            if note:
                out["note"] = note
            out["ts"] = datetime.now().isoformat(timespec="seconds")
            # live stats for the consolidated die map: temps, util, power,
            # PCIe link + throughput (one nvidia-smi call, pure reads)
            try:
                out["stats"] = hm.smi_query().get(bdf) or {}
            except Exception as e:                      # never sink the tab
                out["stats_err"] = f"{type(e).__name__}: {e}"
            return out
        finally:
            closer()
    return {"bdf": bdf,
            "error": "no BAR0 reader — load gpcprobe.ko (driver bound) or "
                     "unload the nvidia stack (surgery mode)",
            "tried": err}
