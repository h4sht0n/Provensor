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
