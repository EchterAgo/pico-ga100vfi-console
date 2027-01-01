"""BAR0 access and post-reset PCIe restore for a GA100 function."""
from __future__ import annotations

import mmap
import os
import re
import struct
import time

from .barwindow import check_open

DEFAULT_BDF = "0000:1a:00.0"
DEFAULT_SIZE = 16 << 20  # 16 MiB, the GA100 BAR0 window


def _resource0_start(bdf: str,
                     sysfs_root: str = "/sys/bus/pci/devices") -> int:
    path = f"{sysfs_root}/{bdf}/resource"
    try:
        with open(path) as f:
            return int(f.readline().split()[0], 16)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"PCI device {bdf} not found ({path})") from e


def _other_bar_words(bdf: str, sysfs_root: str) -> list[tuple[int, int]]:
    """(config offset, value) for the memory BARs after BAR0, as Linux
    assigned them. Empty when BAR0 sits above 4 GiB: such a host translates
    PCI addresses, so the resource table does not hold the bus address."""
    with open(f"{sysfs_root}/{bdf}/resource") as f:
        res = [tuple(int(x, 16) for x in line.split()[:3])
               for line in f.read().splitlines()[:6]]
    if not res or res[0][0] > 0xFFFFFFFF:
        return []
    words = []
    for i, (start, _end, flags) in enumerate(res):
        if i == 0 or not start or not flags & 0x200:
            continue
        words.append((0x10 + 4 * i, (start & 0xFFFFFFF0) | (flags & 0xF)))
        if flags & 0x4 and i < 5:                    # 64-bit: upper half
            words.append((0x14 + 4 * i, start >> 32))
    return words


def restore(bdf: str = DEFAULT_BDF, wait_s: float = 0.25,
            settle_s: float = 0.15,
            sysfs_root: str = "/sys/bus/pci/devices") -> bool:
    """Wait for PCIe link after PEX_RST, reprogram the BARs, and enable mem
    decode. The reset clears every BAR: restoring BAR0 alone keeps register
    reads working but makes the planner's PCI check refuse the card.

    Returns False if the GPU never came back on PCIe config space within wait_s
    (normal on a failed glitch shot; caller should issue the next reset).
    """
    if settle_s > 0:
        time.sleep(min(settle_s, wait_s))
    start = _resource0_start(bdf, sysfs_root)
    others = _other_bar_words(bdf, sysfs_root)
    cfg_path = f"{sysfs_root}/{bdf}/config"
    deadline = time.monotonic() + max(0.0, wait_s - settle_s)
    try:
        fd = os.open(cfg_path, os.O_RDWR)
    except PermissionError as e:
        raise PermissionError(f"cannot open {cfg_path} (run with sudo)") from e
    except FileNotFoundError as e:
        raise FileNotFoundError(f"PCI device {bdf} not found ({cfg_path})") from e
    try:
        while True:
            vd = struct.unpack("<I", os.pread(fd, 4, 0x00))[0]
            if vd != 0xFFFFFFFF:
                break
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        bar0 = struct.unpack("<I", os.pread(fd, 4, 0x10))[0]
        if (bar0 & 0xFFFFFFF0) != (start & 0xFFFFFFF0):
            os.pwrite(fd, struct.pack("<I", start & 0xFFFFFFFF), 0x10)
        cmd = struct.unpack("<H", os.pread(fd, 2, 0x04))[0]
        wrong = [(off, val) for off, val in others
                 if struct.unpack("<I", os.pread(fd, 4, off))[0] != val]
        if wrong and cmd != 0xFFFF:
            if cmd & 0x0002:             # never move a BAR that is decoding
                cmd &= ~0x0002
                os.pwrite(fd, struct.pack("<H", cmd), 0x04)
            for off, val in wrong:
                os.pwrite(fd, struct.pack("<I", val), off)
        if (cmd & 0x0002) == 0:
            os.pwrite(fd, struct.pack("<H", cmd | 0x0002), 0x04)
        return struct.unpack("<I", os.pread(fd, 4, 0x00))[0] != 0xFFFFFFFF
    finally:
        os.close(fd)


def _find_cap(rd, want: int) -> int:
    """Offset of a PCI capability, or 0."""
    if not rd(0x06, 2) & 0x10:
        return 0
    at = rd(0x34, 1) & 0xFC
    for _ in range(48):
        if at < 0x40:
            return 0
        if rd(at, 1) == want:
            return at
        at = rd(at + 1, 1) & 0xFC
    return 0


def _find_ext_cap(rd, want: int) -> int:
    """Offset of a PCIe extended capability, or 0."""
    at = 0x100
    for _ in range(96):
        head = rd(at, 4)
        if head in (0, 0xFFFFFFFF):
            return 0
        if head & 0xFFFF == want:
            return at
        at = head >> 20 & 0xFFC
        if at < 0x100:
            return 0
    return 0


def quiet_link_errors(bdf: str, sysfs_root: str = "/sys/bus/pci/devices"
                      ) -> list[tuple[str, str | None]]:
    """Keep a glitch shot from crashing the computer. Every shot resets the
    card, so its PCIe link drops without warning. Some motherboards report
    that as a fatal hardware error and Linux panics ("GHES: Fatal hardware
    error") or the board hangs. On every bridge above the card this clears
    SERR# and fatal error reporting, and masks Surprise Down and Completion
    Timeout. A restart sets them back.

    Returns [(bridge, problem or None)], nearest to the computer first."""
    path = os.path.realpath(f"{sysfs_root}/{bdf}")
    chain = [p for p in path.split("/")
             if re.fullmatch(r"[0-9a-f]{4,}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", p)]
    done = []
    for bridge in chain[:-1]:
        try:
            done.append((bridge, _quiet_bridge(f"{sysfs_root}/{bridge}/config")))
        except (OSError, struct.error) as e:
            done.append((bridge, str(e) or type(e).__name__))
    return done


def _quiet_bridge(path: str) -> str | None:
    fd = os.open(path, os.O_RDWR)
    try:
        def rd(off, size):
            return struct.unpack({1: "<B", 2: "<H", 4: "<I"}[size],
                                 os.pread(fd, size, off))[0]

        def change(off, size, clear, put, name):
            old = rd(off, size)
            new = old & ~clear | put
            if new != old:
                os.pwrite(fd, struct.pack({2: "<H", 4: "<I"}[size], new), off)
            if rd(off, size) & (clear | put) != put:
                failed.append(name)

        failed = []
        if rd(0x00, 4) == 0xFFFFFFFF:
            return "the bridge does not answer"
        change(0x04, 2, 0x0400, 0, "SERR#")
        cap = _find_cap(rd, 0x10)
        if cap:
            change(cap + 8, 2, 0x0004, 0, "fatal error reporting")
        aer = _find_ext_cap(rd, 0x0001) if os.fstat(fd).st_size > 256 else 0
        if aer:
            change(aer + 8, 4, 0, 0x4020, "link error mask")
        return ", ".join(failed) + " could not be changed" if failed else None
    finally:
        os.close(fd)


def ensure_mem_decode(bdf: str,
                      sysfs_root: str = "/sys/bus/pci/devices") -> bool:
    """Set PCI COMMAND memory-enable (bit 1) if clear; True only when this
    call wrote it (idempotent — a no-op once the bit is set).

    Fresh cold boot with no driver bound leaves the kernel with BAR memory
    decode DISABLED (lspci: "Region 0 ... [disabled]") — BAR0 reads then
    return garbage (bench-host, 2026-11-23; manual setpci fixed it instantly).
    Raises OSError if config space cannot be opened/written or the bit
    stays clear after the write (caller keeps its honest error path).
    """
    path = f"{sysfs_root}/{bdf}/config"
    cfg = os.open(path, os.O_RDWR)
    try:
        cmd = struct.unpack("<H", os.pread(cfg, 2, 0x04))[0]
        if cmd & 0x0002:
            return False
        os.pwrite(cfg, struct.pack("<H", cmd | 0x0002), 0x04)
        back = struct.unpack("<H", os.pread(cfg, 2, 0x04))[0]
        if not back & 0x0002:
            raise OSError(f"{path}: COMMAND memory-enable still clear "
                          f"after write (read back 0x{back:04x})")
        return True
    finally:
        os.close(cfg)


class Bar0:
    """mmap of /sys/bus/pci/devices/<bdf>/resource0."""

    def __init__(self, bdf: str = DEFAULT_BDF, size: int = DEFAULT_SIZE):
        self.bdf = bdf
        self.path = f"/sys/bus/pci/devices/{bdf}/resource0"
        check_open()
        self.fd = os.open(self.path, os.O_RDWR | os.O_SYNC)
        try:
            self.mm = mmap.mmap(self.fd, size, mmap.MAP_SHARED,
                                mmap.PROT_READ | mmap.PROT_WRITE)
        except Exception:
            os.close(self.fd)
            raise

    def rd32(self, off: int) -> int:
        return struct.unpack_from("<I", self.mm, off)[0]

    def wr32(self, off: int, value: int) -> None:
        # ONE aligned 32-bit store. struct.pack_into memsets its destination
        # before packing (Modules/_struct.c s_pack_internal) — on this mmap
        # that is a PCIe write of 0x00000000 to the register followed by the
        # value, and a concurrent reader on the shared mapping can catch the
        # zero (measured ~1% cross-process, both CPython 3.12 and 3.14).
        # memoryview.cast does one native-endian store and nothing between;
        # bench hosts are little-endian, offsets are 4-aligned.
        mv = memoryview(self.mm)[off:off + 4].cast("I")
        mv[0] = value & 0xFFFFFFFF
        mv.release()

    def close(self) -> None:
        self.mm.close()
        os.close(self.fd)

    def __enter__(self) -> "Bar0":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# The PROM (VBIOS + InfoROM flash) is shadowed at BAR0 + 0x300000; the InfoROM lives
# at PROM offset 0xC0000-0x100000. Its BRD object carries the board serial as ASCII
# digits 0x28 bytes into the object, behind a 0x10-byte wrapper.
PROM = 0x300000
PROM_SIZE = 0x100000
INFOROM_START, INFOROM_END = 0xC0000, 0x100000
BRD_MAGIC = b"\x02BRD"
BRD_SERIAL = 0x10 + 0x28


def brd_serial(mm) -> str | None:
    """Board serial from the InfoROM BRD object, or None if there is none.
    `mm` is a BAR0 mmap (Bar0.mm or any read-only mapping of resource0
    covering the PROM shadow) so pure-read probes can use it too."""
    rom = bytes(mm[PROM:PROM + PROM_SIZE])
    if rom[:4] != b"NVGI":
        return None
    i = rom.find(BRD_MAGIC, INFOROM_START, INFOROM_END)
    while i >= 0:
        serial = rom[i + BRD_SERIAL:i + BRD_SERIAL + 16].rstrip(b"\0")
        if serial.isdigit() and 8 <= len(serial) <= 15:
            return serial.decode()
        i = rom.find(BRD_MAGIC, i + 1, INFOROM_END)
    return None
