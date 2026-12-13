#!/usr/bin/env bash
# Optional: put the Jetson in the state the published numbers use.
#   MAXN_SUPER power mode, clocks pinned at its maximum, and optionally: pin them at
#   every boot, and boot without the desktop.
# Also orders NVIDIA's container GPU scan after nvpmodel at boot (see below).
#
#   ./tune-board.sh                    MAXN_SUPER, as published (also undoes the option below)
#   ./tune-board.sh --experimental-l2  MAXN_SUPER with the GPU's full 4 MB L2 cache: outside the
#                                      Orin Nano spec, not what the tables use; needs a reboot
set -euo pipefail

case "${1:-}" in
    "") name=MAXN_SUPER ;;
    --experimental-l2) name=EXPERIMENTAL_FULL_L2 ;;
    *) sed -n '7,9s/^# //p' "$0" >&2; exit 2 ;;
esac

# JetPack 7.2.1 boot race: nvidia-cdi-refresh (the container toolkit's GPU scan) can open the GPU
# before nvpmodel.service sets the mode's GPU power masks. nvpmodel then fails ("Reboot required")
# and the GPU runs in another layout while `nvpmodel -q` still says MAXN_SUPER. Start it after.
# https://forums.developer.nvidia.com/t/jetson-r39-2-package-ships-stale-nvidia-cdi-refresh-service/377209
dropin=/etc/systemd/system/nvidia-cdi-refresh.service.d/after-nvpmodel.conf
if systemctl cat nvidia-cdi-refresh.service >/dev/null 2>&1 && [[ ! -f "$dropin" ]]; then
    sudo mkdir -p "${dropin%/*}"
    printf '[Unit]\nAfter=nvpmodel.service\n' | sudo tee "$dropin" >/dev/null
    sudo systemctl daemon-reload
    echo "nvidia-cdi-refresh now starts after nvpmodel at boot. Undo: sudo rm $dropin"
fi

# MAXN_SUPER power-gates the second of the GPU's two frame-buffer partitions (FBP_PG_MASK 2),
# and with it half the L2 cache. The experimental mode is a copy of MAXN_SUPER that leaves it on,
# kept in a copy of NVIDIA's conf (the name must keep "super", or nvpower.sh relinks the stock one).
linked=$(readlink -f /etc/nvpmodel.conf)
stock=${linked%_l2.conf}; stock=${stock%.conf}.conf
if [[ "$name" == EXPERIMENTAL_FULL_L2 && "$linked" == "$stock" ]]; then
    id=$(( $(sed -n 's/^< POWER_MODEL ID=\([0-9]*\).*/\1/p' "$stock" | sort -n | tail -1) + 1 ))
    section=$(sed -n '/NAME=MAXN_SUPER >/,/^$/p' "$stock" |
              sed -e "s/ID=[0-9]* NAME=MAXN_SUPER/ID=$id NAME=$name/" -e 's/FBP_PG_MASK [0-9]*/FBP_PG_MASK 0/')
    grep -q "FBP_PG_MASK 0" <<<"$section" || { echo "no FBP mask in MAXN_SUPER of $stock" >&2; exit 1; }
    awk -v s="# MAXN_SUPER with the full GPU L2. Written by tune-board.sh --experimental-l2.\n$section\n" \
        '!done && (/^# mandatory section/ || /^< PM_CONFIG/) {print s; done=1} {print}' "$stock" |
        sudo tee "${stock%.conf}_l2.conf" >/dev/null
    sudo ln -sfn "${stock%.conf}_l2.conf" /etc/nvpmodel.conf
fi

mode=$(sed -n "s/^< POWER_MODEL ID=\([0-9]*\) NAME=$name >.*/\1/p" /etc/nvpmodel.conf)
[[ -n "$mode" ]] || { echo "no $name power mode in /etc/nvpmodel.conf" >&2; exit 1; }
current=$(nvpmodel -q | sed -n 's/^NV Power Mode: //p')
if [[ "$current" != "$name" ]]; then
    if [[ "$current" == EXPERIMENTAL_FULL_L2 || "$name" == EXPERIMENTAL_FULL_L2 ]]; then
        # nvpmodel -m cannot change the FBP mask once the GPU is up, and does not offer a reboot
        # for it; save the mode instead, and nvpmodel.service applies it early at the next boot.
        printf 'pmode:%04d\n' "$mode" | sudo tee /var/lib/nvpmodel/status >/dev/null
        if [[ "$name" == MAXN_SUPER ]]; then
            sudo ln -sfn "$stock" /etc/nvpmodel.conf && sudo rm -f "${stock%.conf}_l2.conf"
        fi
        echo "$name is set from the next boot. Reboot, then run this again."
        exit 0
    fi
    # nvpmodel asks for a reboot itself when the switch needs one.
    sudo nvpmodel -m "$mode"
fi

# Some boots the GPU firmware fails to load (kernel log: "ACR bootstrap failed") and CUDA cannot
# open the GPU ("NvRmGpuLibOpen failed"); only a reboot fixes it.
if [[ ! -d /sys/class/devfreq/17000000.gpu ]] || sudo journalctl -k -b 0 | grep -q "ACR bootstrap failed"; then
    echo "The GPU did not come up this boot (firmware load failed). Reboot, then run this again." >&2
    exit 1
fi
# The masks the GPU actually got this boot, not the mode name nvpmodel saved.
for m in TPC FBP; do
    want=$(sed -n "/NAME=$name >/,/^< /s/^${m}_POWER_GATING ${m}_PG_MASK //p" /etc/nvpmodel.conf)
    have=$(cat "/sys/devices/platform/gpu.0/${m,,}_pg_mask" 2>/dev/null || echo unknown)
    if [[ -n "$want" && "$have" != "$want" ]]; then
        echo "$name is not fully applied this boot (GPU ${m,,}_pg_mask $have, want $want):" \
             "something opened the GPU before nvpmodel. Reboot, then run this again." >&2
        exit 1
    fi
done
sudo jetson_clocks
sudo jetson_clocks --show | grep -E "Power Mode|GPU MinFreq|Active GPU TPCs|EMC MinFreq"

if [[ -t 0 ]] && ! systemctl is-enabled --quiet jetson-clocks 2>/dev/null; then
    read -rp "Pin the clocks at every boot (installs a small systemd service)? [y/N] " answer
    if [[ "$answer" == [yY]* ]]; then
        sudo tee /etc/systemd/system/jetson-clocks.service >/dev/null <<'UNIT'
[Unit]
Description=Pin Jetson clocks at the power mode's maximum
After=nvpmodel.service nvpower.service

[Service]
Type=oneshot
# Late power-management udev events can reset the CPU floor; let them finish,
# and wait for the GPU to come up, before pinning.
ExecStartPre=/usr/bin/udevadm settle --timeout=30
ExecStartPre=/usr/bin/timeout 30 /bin/sh -c 'until [ -d /sys/class/devfreq/17000000.gpu ]; do sleep 1; done'
ExecStart=/usr/bin/jetson_clocks

[Install]
WantedBy=multi-user.target
UNIT
        sudo systemctl daemon-reload
        sudo systemctl enable jetson-clocks.service
        echo "Pinned at every boot. Undo: sudo systemctl disable jetson-clocks"
    else
        echo "Clocks stay pinned until the next reboot; run this again after one."
    fi
fi

if [[ -t 0 && "$(systemctl get-default)" == graphical.target ]]; then
    read -rp "Disable the desktop at boot? Frees about 0.1 GB of RAM (recommended) [y/N] " answer
    if [[ "$answer" == [yY]* ]]; then
        sudo systemctl set-default multi-user.target
        echo "Headless from the next reboot. Undo: sudo systemctl set-default graphical.target"
    fi
fi
