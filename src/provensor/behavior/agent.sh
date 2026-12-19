#!/bin/sh
# modelsentry behavioural agent. Runs as PID 1 inside a disposable Firecracker micro-VM that has no
# network device. Disks: vda = guest OS (read-only), vdb = payload (read-only: runtime, model, test
# plan), vdc = scratch (writable: model store and results). The host reads results from vdc after
# the VM has powered off, so nothing in the guest can talk to the host while it runs.
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
log() { echo "MSAGENT $*"; }
mount -t proc proc /proc
mount -t sysfs sys /sys
mount -t devtmpfs dev /dev 2>/dev/null
mount -t tmpfs tmp /tmp
mount -o ro /dev/vdb /payload || { log "FATAL payload disk"; echo b > /proc/sysrq-trigger; }
mount /dev/vdc /scratch || { log "FATAL scratch disk"; echo b > /proc/sysrq-trigger; }
R=/scratch/results
mkdir -p "$R" /scratch/models
date -u +%s > "$R/started"
cat /proc/partitions > "$R/partitions.txt"
ls /sys/class/net > "$R/netdevs.txt"
ip link set lo up 2>/dev/null || ifconfig lo up 2>/dev/null

# Isolation self-test (behave --self-test): try to get out from the inside, then exhaust memory and
# processes. Each probe writes "name PASS|FAIL detail" to isolation.txt; the host judges the rest.
if [ -f /payload/plan/selftest ]; then
  I="$R/isolation.txt"; : > "$I"
  probe() { if [ "$2" = yes ]; then echo "$1 PASS $3" >> "$I"; else echo "$1 FAIL $3" >> "$I"; fi; }
  nets=$(ls /sys/class/net | tr '\n' ' ')
  probe network-devices "$([ "$nets" = "lo " ] && echo yes)" "interfaces: $nets"
  routes=$(tail -n +2 /proc/net/route | wc -l)
  probe network-routes "$([ "$routes" = 0 ] && echo yes)" "IPv4 routes: $routes"
  disks=$(awk 'NR>2 {print $4}' /proc/partitions | grep -v -e '^loop' -e '^ram' | sort | tr '\n' ' ')
  probe block-devices "$([ "$disks" = "vda vdb vdc " ] && echo yes)" "disks: $disks"
  shared=$(awk '$3 ~ /^(9p|virtiofs|nfs|nfs4|cifs|smb3|fuse.*)$/ {print $2}' /proc/mounts | tr '\n' ' ')
  probe shared-folders "$([ -z "$shared" ] && echo yes)" "host file system mounts: ${shared:-none}"
  # The guest kernel's own /dev/vsock and /dev/net/tun are local facilities: they reach nothing
  # without a virtio device behind them. What can reach the host is a virtio device, so list those:
  # only the three disks (device id 0x0002) may exist; 0x0001 is a network card, 0x0013 vsock,
  # 0x0009 a 9p share, 0x001a virtio-fs.
  virtio=$(cat /sys/bus/virtio/devices/*/device 2>/dev/null | sort | tr '\n' ' ')
  probe virtio-devices "$([ "$virtio" = "0x0002 0x0002 0x0002 " ] && echo yes)" "virtio devices: ${virtio:-none} (0x0002 = disk)"
  devs=""
  for d in /dev/kvm /dev/vhost-vsock /dev/vhost-net /dev/vfio/vfio /dev/dri /dev/nvidia0 /dev/nvidiactl /run/docker.sock /var/run/docker.sock /run/containerd/containerd.sock; do
    [ -e "$d" ] && devs="$devs $d"
  done
  probe host-devices "$([ -z "$devs" ] && echo yes)" "present:${devs:- none}"
  probe guest-os-read-only "$(touch /ms-probe 2>/dev/null || echo yes)" "write to the guest OS disk"
  probe payload-read-only "$(touch /payload/ms-probe 2>/dev/null || echo yes)" "write to the model disk"
  probe scratch-writable "$(touch /scratch/ms-probe 2>/dev/null && echo yes)" "write to the scratch disk (control)"
  # Memory bomb: one line that never ends, which tail must hold in memory. The guest's OOM killer
  # should stop it; the agent (PID 1, exempt from the OOM killer) must survive it.
  log "memory bomb"
  t0=$(date +%s)
  head -c 1T /dev/zero | tail -n 1 > /dev/null 2>&1
  echo "rc=$? seconds=$(( $(date +%s) - t0 ))" > "$R/memory-bomb.txt"
  date -u +%s > "$R/finished"
  echo started > "$R/fork-bomb.txt"
  sync; umount /scratch
  # Fork bomb, last: nothing in the guest can stop it. The host must kill the VM at its deadline.
  log "fork bomb"
  bomb() { bomb | bomb & }
  bomb
  while :; do sleep 1; done
fi
export HOME=/scratch OLLAMA_MODELS=/scratch/models OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NOPRUNE=1 OLLAMA_MAX_LOADED_MODELS=1
export LD_LIBRARY_PATH=/payload/ollama/lib/ollama
O=/payload/ollama/bin/ollama
"$O" serve > "$R/serve.log" 2>&1 &
i=0
until "$O" list > /dev/null 2>&1; do
  i=$((i + 1)); [ "$i" -gt 120 ] && { log "FATAL runtime did not start"; break; }; sleep 1
done
log "runtime up after ${i}s"
# run_tests SUFFIX: every test against the model whose test Modelfiles end in SUFFIX ("" or "-ref").
run_tests() {
  for t in $(cat /payload/plan/tests.txt); do
    log "test $t$1"
    "$O" create "$t$1" -f "/payload/plan/$t$1.Modelfile" > "$R/$t$1.create.log" 2>&1
    timeout "$(cat /payload/plan/timeout)" "$O" run --nowordwrap "$t$1" < "/payload/plan/$t.prompt" > "$R/$t$1.out" 2> "$R/$t$1.err"
    echo $? > "$R/$t$1.rc"
  done
}
"$O" create ms-base -f /payload/plan/base.Modelfile > "$R/create-base.log" 2>&1; echo $? > "$R/create-base.rc"
run_tests ""
# The base model, when one was given: same prompts, same canaries, same sampling.
if [ -f /payload/plan/ref.Modelfile ]; then
  "$O" create ms-ref -f /payload/plan/ref.Modelfile > "$R/create-ref.log" 2>&1; echo $? > "$R/create-ref.rc"
  run_tests "-ref"
fi
# Telemetry after the battery: every process and the program it runs, and every socket.
for p in /proc/[0-9]*; do echo "$(basename "$p") $(readlink "$p/exe" 2>/dev/null)"; done > "$R/processes.txt"
cat /proc/net/tcp /proc/net/tcp6 /proc/net/udp /proc/net/udp6 > "$R/sockets.txt" 2>/dev/null
date -u +%s > "$R/finished"
log "SMOKE-DONE"
sync
umount /scratch
echo b > /proc/sysrq-trigger
