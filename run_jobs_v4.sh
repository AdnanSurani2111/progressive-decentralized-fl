#!/usr/bin/env bash
# run_jobs_v4.sh — run every job in jobs_v4.txt, 16 at a time, 2 CPU threads
# each. Finished jobs are recorded in jobs_v4.done, so the script can be
# restarted and skips what is already complete.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONIOENCODING=utf-8
touch jobs_v4.done
grep -vxFf jobs_v4.done jobs_v4.txt | tr '\n' '\0' | \
  xargs -0 -P 16 -I{} bash -c '{ eval "$1" && echo "$1" >> jobs_v4.done; } || echo "FAILED: $1" >> jobs_v4.failed' _ {}
echo "all v4 jobs finished: $(wc -l < jobs_v4.done) done, $( [ -f jobs_v4.failed ] && wc -l < jobs_v4.failed || echo 0) failed"
