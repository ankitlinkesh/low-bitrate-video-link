#!/bin/bash
# Fetch the 18 ladder files one by one (flaky link): retry each until its size matches the Jetson's sizes.txt.
K="$HOME/.ssh/id_ed25519_jetson"; cd "$(dirname "$0")/ladder"
S="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=3 -o ServerAliveCountMax=3 jetson@127.0.0.1"
for t in $(seq 1 30); do [ -s sizes.txt ] && break; timeout 40 $S 'cat ~/person_bench/ladder/sizes.txt' > sizes.txt 2>/dev/null; done
for round in $(seq 1 12); do
  left=0
  while read f size dur; do
    n=$(basename $f); have=$( [ -f $n ] && stat -c %s $n || echo 0 )
    [ "$have" = "$size" ] && continue
    timeout 60 $S "cat ~/person_bench/$f" 2>/dev/null > $n.part
    if [ "$(stat -c %s $n.part)" = "$size" ]; then mv $n.part $n; else rm -f $n.part; left=$((left+1)); fi
  done < sizes.txt
  echo "round $round: still missing $left"; [ $left = 0 ] && break
done
echo FETCH_DONE
