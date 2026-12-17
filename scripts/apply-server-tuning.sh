#!/usr/bin/env bash
# Strata server tuning
# Run once with sudo.  Safe/undoable; see strata--performance.md for what and why.
set -euo pipefail
[ "$EUID" -eq 0 ] || { echo "run as: sudo bash ~/Desktop/apply-server-tuning.sh"; exit 1; }

# 1. NUMA balancing OFF. The  engine prints this at every start and asks for it:
#    "numa: kernel.numa_balancing is on: ... the kernel scans the memory the GPU reads,
#     which stalled the GPU queues"
sysctl -w kernel.numa_balancing=0

# 2. Keep the ~100 GB expert arena + engram page cache resident (8 GB file-swap only
#    under real pressure)
sysctl -w vm.swappiness=10

# persist both
printf 'kernel.numa_balancing = 0\nvm.swappiness = 10\n' > /etc/sysctl.d/99-strata.conf

# 3. Frequency governor: schedutil -> performance. Holds the EPs at their fused boost
#    ratios under steady AVX2 decode instead of letting them sag between chunks.
#    Turbo stays enabled (intel_pstate/no_turbo unchanged).
for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$c"; done

cat > /etc/systemd/system/strata-cpu-performance.service <<'EOF'
[Unit]
Description=CPU governor performance for Strata inference
[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$c"; done'
RemainAfterExit=yes
[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now strata-cpu-performance.service

echo
echo "now: numa_balancing=$(sysctl -n kernel.numa_balancing)  swappiness=$(sysctl -n vm.swappiness)  governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)  turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo) (0=on)"
