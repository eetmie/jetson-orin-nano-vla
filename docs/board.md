# The board

The numbers are from a Jetson Orin Nano 8 GB developer kit (Super) on JetPack 7.2.1.

## tune-board.sh

`./tune-board.sh` puts the board in the state the tables use:

1. Starts NVIDIA's container GPU scan (`nvidia-cdi-refresh`) after `nvpmodel` at boot, with a
   systemd drop-in. Without it the scan can open the GPU first, and `nvpmodel` cannot apply the
   power mode's GPU layout (see the quirks below).
2. Sets the MAXN_SUPER power mode and checks that the GPU actually got its power masks this boot,
   not only that `nvpmodel` saved the mode.
3. Pins the CPU, GPU and memory clocks at the mode's maximum.
4. Offers to pin them at every boot (a small systemd service) and to boot without the desktop.

`run.sh` warns when the GPU layout is wrong, and every result records the power masks, whether
`nvpmodel` succeeded, and the boot id.

## Experimental: the full L2 cache

`./tune-board.sh --experimental-l2`, then a reboot, switches to a copy of MAXN_SUPER that leaves the
GPU's second L2 cache slice on. Models run ~5-15 % faster, use more power and generate more heat.
Long term stability not tested. It is outside the Orin Nano spec, so the tables don't use it.
Plain `./tune-board.sh` and a reboot switch back.

The GPU has two frame-buffer partitions, each with half of the L2 cache. MAXN_SUPER switches one
off (`FBP_PG_MASK 2` in `/etc/nvpmodel.conf`). That halves the GPU's L2 bandwidth, about 250 vs
480 GB/s measured, even for data that fits either cache; DRAM bandwidth stays at 101 GB/s. The mask
can only change before the GPU is first used, so `nvpmodel -m` cannot switch it live. The script
saves the mode instead, and `nvpmodel` applies it early at the next boot.

## Quirks seen on JetPack 7.2.1

- Some boots the GPU firmware fails to load: `dmesg` shows "ACR bootstrap failed", CUDA fails with
  "NvRmGpuLibOpen failed" and `jetson-clocks.service` times out. Reboot. `tune-board.sh` checks for it.
- On some boots NVIDIA's container GPU scan (`nvidia-cdi-refresh`) opened the GPU before `nvpmodel`, which
  then failed to apply MAXN_SUPER's GPU layout ("Reboot required" in `journalctl -u nvpmodel`), while
  `nvpmodel -q` still said MAXN_SUPER. `jetson_clocks --show` then reports 8 "Active GPU TPCs" instead of 4,
  the L2 cache doubles, and models run 4-15 % faster than a stock Orin Nano (the
  `--experimental-l2` mode, by accident). `tune-board.sh` starts that
  scan after `nvpmodel` and stops on a wrong layout; `run.sh` warns about it.
- After every reboot TensorRT warns that the engine was built "across different models of devices",
  even for engines built on the same board. It is harmless; no rebuild is needed.
- Under load the board runs at its 25 W input limit and throttles on over-current. Compare two variants
  within one boot.
