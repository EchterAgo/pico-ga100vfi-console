# GA100 Fuse Console

A web console for the 8 GB version of the NVIDIA CMP 170HX. It turns the
healthy parts the factory switched off back on, guides you through the A100
conversion, and then monitors, overclocks and tests the card.

> **Burning fuses is permanent and can destroy your card.** There is no undo.
> You use this tool at your own risk. The developers accept no responsibility
> for damaged cards, computers or data.

> **Not for the 10 GB CMP 170HX.** The unlock is made for the 8 GB version only
> and can destroy a 10 GB card. The console does not check this for you, so
> [check which version you have](docs/USER-GUIDE.md#check-which-version-you-have)
> before you burn anything.

![The plan step: what will be unlocked on this card](docs/images/guide-plan.png)

## Start here

**[User guide](docs/USER-GUIDE.md):** wiring, installation and every step from
a stock card to a finished one, with pictures.

**[Advanced mode guide](docs/ADVANCED-GUIDE.md):** single changes, hunt settings,
the burn queue, and VBIOS and InfoROM tools.

**[Features and questions](docs/FEATURES.md):** what each feature does, what it
needs, and answers to common questions.

## What it does

| Area | What you get |
|---|---|
| Guided unlock | Eight steps, one action each. Nothing burns until you type `BURN` |
| A100 conversion | A100 device ID, VBIOS flash with live progress, and ECC memory |
| BAR resize | Makes the card usable in computers that cannot give it a 128 GB BAR, and repeats it at every startup ([how to](docs/USER-GUIDE.md#resize-the-bar-memory-window)) |
| Monitoring | Temperatures, power, load, clocks and ECC errors for every GPU in the computer |
| Overclocking | Core offset, power limit up to 350 W, and memory clock with a memory test at every step. The core offset and higher power limits need NVIDIA driver 615 or newer |
| Benchmark | Compute, card memory and PCIe speed in about 10 seconds, with history |
| Stress test | Memory test and full load test that check every result ([how to](docs/USER-GUIDE.md#run-a-stress-test)) |
| System log | Errors, warnings and GPU faults of this and earlier startups ([how to](docs/USER-GUIDE.md#look-in-the-system-log)) |
| Support bundle | One file with everything needed for a problem report ([how to](docs/USER-GUIDE.md#get-help)) |

## What you need

- An 8 GB CMP 170HX in a Linux computer that starts with systemd
- A Raspberry Pi Pico 2 or Pico 2 W and four short wires
- A soldering iron, or a 3D-printed
  [solderless jig](docs/USER-GUIDE.md#option-b-use-a-solderless-jig)
- A fan that blows air over the card
- For the core offset and higher power limits: NVIDIA driver 615 or newer
- For the A100 conversion only: a signed A100 80GB PCIe VBIOS file, which is
  not included

## Quick start

**Flash the Pico before you connect it to the card**, then wire it ([user guide, part 1](docs/USER-GUIDE.md#1-wire-the-pico-to-the-card)).
Then, on Ubuntu or Debian:

```sh
sudo apt install git python3 python3-serial pciutils
git clone https://github.com/portz3r0/pico-ga100vfi-console.git
cd pico-ga100vfi-console
sudo env PYTHONPATH=host python3 -m ga100vfi.console --port 8790
```

Open `http://localhost:8790` on that computer. From another computer, use its
IP address instead of `localhost`.

> The console has no password. Use it only on a network you trust.

## Tested on

The whole path in the user guide, from a stock CMP 170HX to an 80 GB A100 with
ECC, was completed on one card with Ubuntu 26.04 and NVIDIA driver 615.71.09.
On that card:

| | Before | After |
|---|---|---|
| Compute units (SMs) | 70 | 122 |
| Memory groups | 8 | 10 |
| Memory clock | 1512 MHz | 1809 MHz |

Your card has its own limits. The console reads them and never plans past them.
Using several cards at once has only been tested with simulated cards.

## Documentation

| Document | For |
|---|---|
| [User guide](docs/USER-GUIDE.md) | Everyone |
| [Features and questions](docs/FEATURES.md) | Looking up one feature or a common question |
| [Advanced mode guide](docs/ADVANCED-GUIDE.md) | Users who want full control |
| [Console reference](docs/CONSOLE.md) | Options, safety checks, files and web API |
| [Firmware build](docs/BUILD.md) | Building the Pico firmware yourself |
| [Automatic search](docs/ADAPTIVE.md) | How the hunt chooses its settings |
| [Serial protocol](docs/PROTOCOL.md) and [timing](docs/TIMING_DIAGNOSTIC.md) | Firmware developers |

## Command line

The console is optional. The original command-line tools are still included:

```sh
sudo env PYTHONPATH=host python3 -m ga100vfi campaign --adaptive --bdf 0000:03:00.0
sudo env PYTHONPATH=host python3 -m ga100vfi revert      # return voltage control to the card
sudo env PYTHONPATH=host python3 -m ga100vfi.fusedump    # save a full fuse scan
```

Replace `0000:03:00.0` with your card's PCI address from `lspci`.

## Credits

- [dalzyu](https://github.com/dalzyu/pico-ga100vfi): the original glitch
  toolchain and firmware this project is built on
- [kate-land](https://github.com/kate-land/ga100vfi): discovery of the method,
  the fuse controller map and the first tools
  ([write-up](https://blog.kate.land/posts/using-voltage-glitching-to-unlock-the-a100/))
- [mellojello_](https://github.com/JosiahWhite): first proof of the I2C and
  `PEX_RST` approach
- [matstatman/hbmmon](https://github.com/matstatman/hbmmon) (MIT): the method
  and decoder behind the HBM Topology tab
- [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) (GPL-2.0): the
  kernel module used for the memory clock. It is downloaded only when you
  install that option

The Fuse Console is maintained by [Razk](https://github.com/portz3r0). If it
helped you, you can [buy me a coffee](https://buymeacoffee.com/razk).

MIT licensed. See [LICENSE](LICENSE).
