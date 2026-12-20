#!/usr/bin/env bash
# 01_nfs_read.sh -- NFS (sfsturbo) weight-load bottleneck probe. THE IMPORTANT ONE.
#
# Answers: how fast can we actually read MiniMax-H3-Image shards off
# /home/model_weights, and is the limiter latency (more threads help) or
# bandwidth (more threads saturate)? Also: does the NFS client's page cache
# help on a re-read, or are we effectively bypassing cache every time?
#
# Design notes (read before changing the caps below):
#   - We never drop caches (no root, must not disturb the shared machine).
#   - Every read is BYTE-CAPPED, not "read the whole shard", to keep total
#     runtime under ~4 minutes regardless of how big the shards are.
#   - The single-thread and re-read tests each cap at SINGLE_CAP_BYTES.
#   - Each parallel test (2/4/8 threads) caps at TOTAL_PARALLEL_BYTES in
#     aggregate, split evenly across threads, so wall-clock time across
#     2/4/8-thread runs is directly comparable (same total work, as long as
#     the test isn't latency-bound) -- that comparability is the whole point
#     of the 2/4/8 sweep.
#   - Python's file.read() on a regular file releases the GIL for the actual
#     read() syscall, so plain threading.Thread gives real concurrent I/O
#     here; no multiprocessing needed.
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_FILE="${RESULTS_FILE:-$SCRIPT_DIR/results.jsonl}"
WEIGHTS_DIR="${WEIGHTS_DIR:-/home/model_weights/MiniMax-H3-Image}"
TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

echo "=== 01_nfs_read.sh : NFS weight-load bottleneck probe ==="
echo "timestamp: $TS"
echo "weights dir: $WEIGHTS_DIR"
echo "results file: $RESULTS_FILE"
echo

echo "--- mount | grep -i model_weights ---"
mount_out="$(mount 2>&1 | grep -i model_weights)"
if [ -n "$mount_out" ]; then
  echo "$mount_out"
else
  echo "(no mount entry matched 'model_weights'; showing full mount table for manual check)"
  mount 2>&1
fi
echo

echo "--- nfsstat -m ---"
if command -v nfsstat >/dev/null 2>&1; then
  nfsstat -m 2>&1
else
  echo "nfsstat not available on this system"
fi
echo

echo "--- safetensors shard listing ($WEIGHTS_DIR, depth<=2) ---"
SHARD_LIST_FILE="$(mktemp 2>/dev/null || echo /tmp/_shard_list.$$)"
if [ -d "$WEIGHTS_DIR" ]; then
  find "$WEIGHTS_DIR" -maxdepth 2 -type f -name "*.safetensors" 2>/dev/null | sort > "$SHARD_LIST_FILE"
  if [ -s "$SHARD_LIST_FILE" ]; then
    # shellcheck disable=SC2013
    while IFS= read -r f; do ls -la "$f" 2>&1; done < "$SHARD_LIST_FILE"
    echo "shard count: $(wc -l < "$SHARD_LIST_FILE" | tr -d ' ')"
  else
    echo "no *.safetensors files found under $WEIGHTS_DIR"
  fi
else
  echo "weights dir $WEIGHTS_DIR does not exist or is not accessible"
  : > "$SHARD_LIST_FILE"
fi
echo

echo "--- read throughput benchmarks (python, 16 MiB chunks, byte-capped) ---"
# Read the shard list as a newline-separated argv list for the python heredoc.
mapfile -t SHARDS < "$SHARD_LIST_FILE" 2>/dev/null || SHARDS=()
rm -f "$SHARD_LIST_FILE"

python3 - "$RESULTS_FILE" "$TS" "$WEIGHTS_DIR" "${SHARDS[@]}" <<'PYEOF'
import sys, os, time, json, threading

results_file = sys.argv[1]
ts = sys.argv[2]
weights_dir = sys.argv[3]
shards = [s for s in sys.argv[4:] if s]

CHUNK = 16 * 1024 * 1024            # 16 MiB reads, as requested
SINGLE_CAP_BYTES = 2 * 1024 * 1024 * 1024   # 2 GiB cap for single-thread + re-read
TOTAL_PARALLEL_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB total work per parallel test


def emit(stage, data):
    rec = {"probe": "01_nfs_read", "timestamp": ts, "stage": stage, **data}
    print(f"\n--- {stage} ---")
    print(json.dumps(rec, indent=2, default=str))
    try:
        with open(results_file, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except Exception as e:
        print(f"WARN: could not append to results file: {e}", file=sys.stderr)


def read_bounded(path, cap, chunk=CHUNK):
    """Sequentially read up to `cap` bytes from path. Returns (bytes_read, seconds)."""
    t0 = time.perf_counter()
    n = 0
    with open(path, "rb", buffering=0) as f:
        while n < cap:
            want = min(chunk, cap - n)
            data = f.read(want)
            if not data:
                break
            n += len(data)
    t1 = time.perf_counter()
    return n, (t1 - t0)


def mb_per_s(nbytes, seconds):
    if not seconds or seconds <= 0:
        return None
    return (nbytes / (1024 * 1024)) / seconds


emit("start", {"weights_dir": weights_dir, "shard_count": len(shards),
                "single_cap_bytes": SINGLE_CAP_BYTES,
                "total_parallel_bytes_per_test": TOTAL_PARALLEL_BYTES})

if not shards:
    emit("abort", {"error": "no .safetensors shards found; cannot run read benchmarks"})
    sys.exit(0)


def safe_size(p):
    try:
        return os.path.getsize(p)
    except Exception:
        return -1


sized = sorted(((p, safe_size(p)) for p in shards), key=lambda t: -t[1])
sized = [t for t in sized if t[1] > 0]

if not sized:
    emit("abort", {"error": "could not stat any shard path"})
    sys.exit(0)

emit("shards_considered", {"largest_10": [{"path": p, "size_bytes": s} for p, s in sized[:10]],
                            "distinct_shard_count": len(sized)})

target_path, target_size = sized[0]

# --- test 1: single-thread sequential read of ONE large shard ---
single_mbps = None
try:
    n1, t1 = read_bounded(target_path, SINGLE_CAP_BYTES)
    single_mbps = mb_per_s(n1, t1)
    emit("single_thread_read", {
        "path": target_path, "shard_size_bytes": target_size,
        "bytes_read": n1, "bytes_capped_at": SINGLE_CAP_BYTES,
        "seconds": round(t1, 4),
        "mb_per_s": round(single_mbps, 2) if single_mbps else None,
    })
except Exception as e:
    emit("single_thread_read", {"path": target_path, "error": f"{type(e).__name__}: {e}"})

# --- test 2: re-read the SAME shard (page-cache check) ---
try:
    n2, t2 = read_bounded(target_path, SINGLE_CAP_BYTES)
    reread_mbps = mb_per_s(n2, t2)
    speedup = (reread_mbps / single_mbps) if (single_mbps and reread_mbps) else None
    if speedup is None:
        interp = "unknown (first read failed or zero bytes)"
    elif speedup > 1.5:
        interp = f"~{speedup:.1f}x faster -> page cache is helping on re-read"
    else:
        interp = f"~{speedup:.1f}x -> similar speed, no effective caching / cache bypass"
    emit("reread_same_shard", {
        "path": target_path, "bytes_read": n2, "bytes_capped_at": SINGLE_CAP_BYTES,
        "seconds": round(t2, 4),
        "mb_per_s": round(reread_mbps, 2) if reread_mbps else None,
        "speedup_vs_first_read": round(speedup, 2) if speedup else None,
        "interpretation": interp,
    })
except Exception as e:
    emit("reread_same_shard", {"path": target_path, "error": f"{type(e).__name__}: {e}"})

# --- tests 3-5: parallel reads of DIFFERENT shards at 2 / 4 / 8 threads ---
all_paths = [p for p, s in sized]


def parallel_read_test(nthreads):
    distinct_available = len(all_paths) >= nthreads
    if distinct_available:
        chosen = all_paths[:nthreads]
    else:
        # not enough distinct shards on this weight dump -- wrap around and
        # say so explicitly rather than silently re-reading the same file.
        chosen = [all_paths[i % len(all_paths)] for i in range(nthreads)]
    per_thread_cap = max(TOTAL_PARALLEL_BYTES // nthreads, CHUNK)

    results = [None] * nthreads
    errors = [None] * nthreads

    def worker(idx, path):
        try:
            results[idx] = read_bounded(path, per_thread_cap)
        except Exception as e:
            errors[idx] = f"{type(e).__name__}: {e}"

    threads = [threading.Thread(target=worker, args=(i, p)) for i, p in enumerate(chosen)]
    wall_t0 = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.perf_counter() - wall_t0

    total_bytes = sum((r[0] for r in results if r is not None))
    agg_mbps = mb_per_s(total_bytes, wall)
    return {
        "threads": nthreads,
        "distinct_shards_used": distinct_available,
        "shards": chosen,
        "per_thread_cap_bytes": per_thread_cap,
        "per_thread": [
            {"path": chosen[i],
             "bytes_read": results[i][0] if results[i] else None,
             "seconds": round(results[i][1], 4) if results[i] else None,
             "error": errors[i]}
            for i in range(nthreads)
        ],
        "total_bytes": total_bytes,
        "wall_seconds": round(wall, 4),
        "aggregate_mb_per_s": round(agg_mbps, 2) if agg_mbps else None,
    }


parallel_results = {}
for nthreads in (2, 4, 8):
    try:
        res = parallel_read_test(nthreads)
        parallel_results[nthreads] = res
        emit(f"parallel_read_{nthreads}threads", res)
    except Exception as e:
        emit(f"parallel_read_{nthreads}threads", {"error": f"{type(e).__name__}: {e}"})

# --- scaling verdict: latency-bound (scales ~linearly) vs bandwidth-bound (saturates) ---
scaling = {}
if single_mbps:
    for nthreads, res in parallel_results.items():
        agg = res.get("aggregate_mb_per_s")
        if agg:
            ratio = agg / single_mbps
            if ratio > nthreads * 0.7:
                verdict = "scales ~linearly with threads -> latency-bound, not bandwidth-bound"
            elif ratio < nthreads * 0.4:
                verdict = "aggregate saturates well below linear -> bandwidth-bound"
            else:
                verdict = "partial scaling"
            scaling[nthreads] = {
                "aggregate_mb_per_s": agg,
                "ideal_linear_mb_per_s": round(single_mbps * nthreads, 2),
                "ratio_vs_single_thread": round(ratio, 2),
                "verdict": verdict,
            }
emit("scaling_analysis", {"single_thread_mb_per_s": round(single_mbps, 2) if single_mbps else None,
                           "by_thread_count": scaling})

emit("done", {})
PYEOF
echo
echo "=== 01_nfs_read.sh done ==="
exit 0
