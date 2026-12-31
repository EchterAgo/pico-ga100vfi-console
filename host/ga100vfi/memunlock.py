#!/usr/bin/env python3
"""Open the memory clock lock of A100-ID cards at startup.

The lock can only be opened from inside the card, before the NVIDIA driver
starts it. The gpu_unlock kernel module (GPL-2.0, Zagitta/gpu-unlock) does
that: on a card with the A100 80GB PCIe ID it opens write access to the memory
controller settings and the memory clock, and nothing else. Fuses and flash
are not written, and a power-off closes the lock again.

Order matters, so the module is not left to load by itself. The memory window
startup job calls this file after the window is set and before it attaches the
driver. The source and NVIDIA's firmware are downloaded when the user installs
this; every file is checked against a fixed checksum.

Standard library only: the startup job runs a plain copy of this file.
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

PIN = "9c121fc27ff3f1df7f624fba2abf4d2bb7048e49"
URL = f"https://codeload.github.com/Zagitta/gpu-unlock/tar.gz/{PIN}"
SRC_SHA = "70b07a9140356119ce90daef4a49ce95644c230b3913ac38b56ab52e6c58f106"
VERSION, NV = "3.0.0", "610.43.03"
INPUTS = {
    f"NVIDIA-kernel-module-source-{NV}.tar.xz":
        "7e118923c7a23edc36114d63273a46e3e04e9af98695a42203e7ac2dfe9fc1dc",
    f"NVIDIA-Linux-x86_64-{NV}-no-compat32.run":
        "e084451db730a6df29d3d74f655749c4d236e3c945f7d94b5205e84318fe2f90"}
# the files the module asks for on a GA100 card
FIRMWARE = {
    "gsp_tu10x.bin":
        "73065619db9ec921d19fc4e519dd04d91a9199b525eaca9b257b89fb8c5ec52c",
    "gsp_boot_ga100.bin":
        "b80c6623f09df2f155ab335095575c637aef5e66cba6542e047422a6bab094e4",
    "gsp_boot_desc_ga100.bin":
        "9e7cca2cfdc5ce601b0adba39967850046108df6c2d23fff95578ca3f0ccbe01",
    "falcon_loader.bin":
        "f21f1cfbb8fffa8067685314367fc4c50f3f84dd99eda7c19db4292d9269b9d9",
    "booter_load_ga100.bin":
        "b6e70d37fdbd23f3dee008165d9b3510e8faeb32a60a1689fb098e18d0c721bf"}
DEVICE = "0x20b5"               # other IDs would get many more writes
PCI = "/sys/bus/pci/devices"
SCRIPT_PATH = "/usr/local/sbin/ga100-memory-unlock"
STATE = "/var/lib/ga100-memory-unlock"
SRC_DIR = f"/usr/src/gpu-unlock-{VERSION}"
FW_ROOT = "/lib/firmware/gpu-unlock"
OTHER = ("/usr/lib/gpu-unlock", "/usr/lib/modprobe.d/gpu-unlock.conf")
SETTLED = 120                   # seconds up before a startup counts as good

# nvidia-smi repeats the clock from the VBIOS, not the one the card runs at.
# This small library, loaded into nvidia-smi only, answers with the card's
# own setting. Reading the card needs root; other users get the value the
# console last read back, which is gone after a restart.
SMI_LIB = "/usr/local/lib/ga100-memory-clock/smi.so"
SMI = "/usr/local/bin/nvidia-smi"
SMI_REAL = "/usr/bin/nvidia-smi"
SMI_MARK = "# ga100 memory clock"
SMI_SOURCE = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

struct pci { char old[16]; unsigned dom, bus, dev, id, sub; char bdf[32]; };
typedef void *(*dlsym_t)(void *, const char *);
static int (*info)(void *, int, unsigned *);
static int (*clk)(void *, int, int, unsigned *);
static int (*pci_info)(void *, struct pci *);

static unsigned card(const char *bdf)
{
	char path[96];
	unsigned mhz = 0, c, k, i;
	int fd;
	volatile uint32_t *r;

	snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/resource0", bdf);
	fd = open(path, O_RDONLY | O_SYNC | O_CLOEXEC);
	if (fd >= 0) {
		r = mmap(0, 0x960000, PROT_READ, MAP_SHARED, fd, 0);
		close(fd);
		if (r == MAP_FAILED)
			return 0;
		if (r[0] >> 20 == 0x170) {	/* GA100 only */
			/* any of the 24 memory partitions can be off */
			for (i = 0; i < 24; i++) {
				c = r[(0x903c98 + i * 0x4000) / 4];
				if (c && c != 0xffffffff && c >> 20 != 0xbad)
					break;
			}
			i %= 24;
			k = r[(0x903c90 + i * 0x4000) / 4];
			c = r[(0x903c98 + i * 0x4000) / 4];
			if (k != 0xffffffff && k >> 20 != 0xbad && (k & 0x20) &&
			    c != 0xffffffff && c >> 20 != 0xbad)
				mhz = (c >> 8 & 0xff) * 27;
		}
		munmap((void *)r, 0x960000);
		return mhz;
	}
	snprintf(path, sizeof(path), "/run/ga100-memory-clock/%s", bdf);
	FILE *f = fopen(path, "r");
	if (f) {
		if (fscanf(f, "%u", &mhz) != 1)
			mhz = 0;
		fclose(f);
	}
	return mhz;
}

/* only ever a raised clock; anything else stays the driver's answer */
static void fix(void *h, unsigned *v)
{
	struct pci p;
	char bdf[32];
	unsigned mhz;

	memset(&p, 0, sizeof(p));
	if (!pci_info || pci_info(h, &p) || (p.id & 0xffff) != 0x10de)
		return;
	snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.0", p.dom, p.bus, p.dev);
	mhz = card(bdf);
	if (mhz > *v && mhz <= 80 * 27)
		*v = mhz;
}

static int my_info(void *h, int type, unsigned *v)
{
	int rc = info(h, type, v);

	if (!rc && type == 2)
		fix(h, v);
	return rc;
}

static int my_clk(void *h, int type, int id, unsigned *v)
{
	int rc = clk(h, type, id, v);

	if (!rc && type == 2 && id == 0)
		fix(h, v);
	return rc;
}

void *dlsym(void *lib, const char *name)
{
	static dlsym_t real;
	void *p;

	if (!real)
		real = (dlsym_t)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
	p = real(lib, name);
	if (!p || strncmp(name, "nvmlDeviceGetClock", 18))
		return p;
	if (!pci_info)
		*(void **)&pci_info = real(lib, "nvmlDeviceGetPciInfo_v3");
	if (!strcmp(name, "nvmlDeviceGetClockInfo")) {
		*(void **)&info = p;
		return my_info;
	}
	if (!strcmp(name, "nvmlDeviceGetClock")) {
		*(void **)&clk = p;
		return my_clk;
	}
	return p;
}
"""


class UnlockError(Exception):
    """A message meant for the reader."""


def _read(path, default=""):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return default


def _write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".new"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def _rm(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _run(args, timeout=60, **kw):
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, text=True,
                           stderr=subprocess.STDOUT, timeout=timeout, **kw)
        return p.returncode, p.stdout
    except FileNotFoundError:
        return 127, f"{args[0]} is not installed"
    except subprocess.TimeoutExpired:
        return 124, f"{args[0]} did not finish in time"


def _boot():
    return _read("/proc/sys/kernel/random/boot_id").strip()


def _json(name):
    try:
        return json.loads(_read(f"{STATE}/{name}.json") or "{}")
    except ValueError:
        return {}


def supported():
    """Every card this can be used on."""
    return [os.path.basename(d) for d in sorted(glob.glob(PCI + "/*"))
            if _read(f"{d}/vendor").strip() == "0x10de"
            and _read(f"{d}/device").strip().lower() == DEVICE]


def installed():
    return os.path.exists(f"{STATE}/installed.json")


def status():
    """state: off, waiting (for a restart), done, failed or skipped. Whether a
    card's lock is open is read from the card, not from here."""
    if not installed():
        return {"state": "off", "why": None}
    last = _json("last")
    if last.get("boot") != _boot():
        return {"state": "waiting", "why": None}
    return {"state": last["state"], "why": last.get("why")}


# ---- startup, called by the memory window job ----

def startup(names):
    """0: go on and attach the driver. 2: the module is stuck, do not."""
    names = [n for n in names if n in supported()]
    if not installed() or not names:
        return 0

    def done(state, why=None):
        _write(f"{STATE}/last.json", json.dumps(
            {"boot": _boot(), "state": state, "why": why}))
        print(f"memory clock lock: {state}" + (f", {why}" if why else ""))
    flag = f"{STATE}/trying"
    if os.path.exists(flag):
        done("skipped", "the computer stopped during or soon after the last "
             "try")
        return 0
    if os.path.isdir("/sys/module/gpu_unlock"):
        done("failed", "gpu_unlock was already loaded by something else")
        return 0
    _write(flag, time.strftime("%F %T"))
    os.sync()
    # only these cards, nothing after sleep, no idle clock control
    args = [f"gpu={n},unlock=1,resume=0,vram_temps=0,hbm_idle=off"
            for n in names]
    rc, out = _run(["modprobe", "gpu_unlock", "vram_temps=0", *args], 60)
    if rc == 124:
        done("failed", "gpu_unlock did not finish; do a cold restart")
        return 2
    _rc, text = _run(["dmesg"], 10)
    bad = [n for n in names
           if not re.search(re.escape(n) + r": gpu_unlock: unlocked", text)]
    if rc or bad:
        lines = [x.split("gpu_unlock: ", 1)[1] for x in text.splitlines()
                 if "gpu_unlock: " in x and re.search(
                     "fail|power off|remains|error", x)]
        done("failed", (lines[0] if lines else out.strip()[-200:])
             or "no reason was given")
    else:
        done("done")
    # a crash once the driver runs must count too, so the mark stays a while
    _run(["systemd-run", "--quiet", "--collect", f"--on-active={SETTLED}",
          "/bin/rm", "-f", flag])
    return 0


# ---- nvidia-smi ----

def smi_on():
    return SMI_MARK in _read(SMI) and os.path.exists(SMI_LIB)


def smi_install():
    """Why nvidia-smi keeps showing the normal clock, or None when done."""
    if os.path.lexists(SMI) and SMI_MARK not in _read(SMI):
        return f"{SMI} belongs to something else"
    if not os.path.exists(SMI_REAL):
        return f"{SMI_REAL} is missing"
    os.makedirs(os.path.dirname(SMI_LIB), exist_ok=True)
    tmp = SMI_LIB + ".new"
    try:
        rc, out = _run(["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-x", "c",
                        "-", "-o", tmp, "-ldl"], input=SMI_SOURCE)
        if rc:
            return "it could not be built: " + out.strip()[-200:]
        # must still answer before anyone gets it
        rc, out = _run([SMI_REAL, "-L"], 30,
                       env={**os.environ, "LD_PRELOAD": tmp})
        if rc or "ERROR: ld.so" in out:
            return "nvidia-smi did not work with it"
        os.replace(tmp, SMI_LIB)
    finally:
        _rm(tmp)
    _write(SMI, f"""#!/bin/sh
{SMI_MARK}: shows the clock the card runs at; the fuse console removes it
export LD_PRELOAD="{SMI_LIB}${{LD_PRELOAD:+:$LD_PRELOAD}}"
exec {SMI_REAL} "$@"
""", 0o755)
    return None


def smi_remove():
    if SMI_MARK in _read(SMI):
        _rm(SMI)
    shutil.rmtree(os.path.dirname(SMI_LIB), ignore_errors=True)


# ---- install and remove ----

def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def _check(path, want):
    if not os.path.exists(path) or _sha(path) != want:
        raise UnlockError(f"{os.path.basename(path)} is not the expected "
                          "file; nothing was installed")


def _secure_boot():
    for p in glob.glob("/sys/firmware/efi/efivars/SecureBoot-*"):
        try:
            with open(p, "rb") as f:
                return f.read()[4:5] == b"\x01"
        except OSError:
            pass
    return False


def obstacle(window_job):
    """Why it cannot be installed here, or None."""
    if not supported():
        return ("no card here has the A100 80GB PCIe ID this is made for")
    if not window_job:
        return ("this needs the memory window startup job, which this "
                "computer does not use. Without it the driver starts the card "
                "before the lock can be opened")
    if any(os.path.exists(p) for p in OTHER) or (
            os.path.exists(SRC_DIR) and not installed()):
        return "gpu-unlock is already installed here by another tool"
    if platform.machine() != "x86_64":
        return "this needs a 64-bit Intel or AMD computer"
    if _secure_boot():
        return ("Secure Boot is on, and it blocks this module. Turn it off "
                "in the computer's BIOS first")
    return None


def _built():
    return _run(["modinfo", "-F", "version", "gpu_unlock"])[1].strip() \
        == VERSION


def install(window_job, log=lambda m: None):
    """Build and install; it works from the next cold restart. Any failure
    removes what was added."""
    why = obstacle(window_job)
    if why:
        raise UnlockError(why)
    if not (installed() and _built()):
        need = {"make": "make", "gcc": "gcc", "dkms": "dkms", "xz":
                "xz-utils", "zstd": "zstd"}
        missing = [p for t, p in need.items() if not shutil.which(t)]
        if not os.path.isdir(f"/lib/modules/{os.uname().release}/build"):
            missing.append(f"linux-headers-{os.uname().release}")
        if missing:
            raise UnlockError("install these packages first: "
                              + " ".join(missing))
        try:
            _build(log)
        except (OSError, tarfile.TarError, UnlockError) as e:
            _uninstall()
            raise e if isinstance(e, UnlockError) else UnlockError(
                f"it could not be installed: {e}")
    with open(os.path.abspath(__file__)) as f:
        _write(SCRIPT_PATH, f.read(), 0o755)
    for n in ("trying", "last.json"):
        _rm(f"{STATE}/{n}")
    _write(f"{STATE}/installed.json", json.dumps({"source": PIN}))
    why = smi_install()
    log("nvidia-smi will show the real memory clock" if why is None else
        f"nvidia-smi will keep showing the normal memory clock: {why}")


def _build(log):
    os.makedirs(STATE, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=STATE, prefix="build-") as work:
        log("Downloading gpu-unlock")
        tar = f"{work}/src.tar.gz"
        with urllib.request.urlopen(URL, timeout=60) as r, \
                open(tar, "wb") as f:
            shutil.copyfileobj(r, f)
        _check(tar, SRC_SHA)
        with tarfile.open(tar) as t:
            t.extractall(work, filter="data")
        src = f"{work}/gpu-unlock-{PIN}"

        def make(target, minutes):
            rc, out = _run(["make", "-C", src, f"CACHE={work}/cache", target],
                           minutes * 60)
            if rc:
                raise UnlockError("a build step failed: "
                                  + out.strip()[-300:])
        log("Downloading NVIDIA's files, about 200 MB")
        make("inputs", 60)
        for n, h in INPUTS.items():
            _check(f"{work}/cache/inputs/{n}", h)
        log("Preparing the firmware")
        make("firmware", 15)
        for n, h in FIRMWARE.items():
            _check(f"{work}/cache/assets/{n}", h)
        os.makedirs(f"{FW_ROOT}/{NV}", exist_ok=True)
        for n in (*FIRMWARE, "NVIDIA-LICENSE"):
            shutil.copyfile(f"{work}/cache/assets/{n}", f"{FW_ROOT}/{NV}/{n}")
        os.makedirs(SRC_DIR, exist_ok=True)
        for p in _read(f"{src}/packaging/source-files").split():
            if p.startswith("kernel/gpu_unlock/"):
                shutil.copyfile(f"{src}/{p}",
                                f"{SRC_DIR}/{os.path.basename(p)}")
        shutil.copyfile(f"{src}/licenses/GPL-2.0.txt", f"{SRC_DIR}/COPYING")
    log("Building the kernel module")
    rc, out = _run(["dkms", "install", "--force", f"gpu-unlock/{VERSION}"],
                   900)
    if rc or not _built():
        raise UnlockError("the kernel module could not be built: "
                          + out.strip()[-300:])


def _uninstall():
    smi_remove()
    if os.path.isdir(SRC_DIR):
        _run(["dkms", "remove", f"gpu-unlock/{VERSION}", "--all"], 300)
    for d in (SRC_DIR, FW_ROOT, STATE):
        shutil.rmtree(d, ignore_errors=True)
    _rm(SCRIPT_PATH)


def remove():
    """The lock of a running card stays open until the next power-off."""
    if installed():
        _uninstall()


def main():
    ap = argparse.ArgumentParser(description="GA100 memory clock lock")
    ap.add_argument("--startup", nargs="+", metavar="CARD",
                    help="open the lock; the memory window job calls this")
    a = ap.parse_args()
    if a.startup:
        return startup(a.startup)
    print(json.dumps(status()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
