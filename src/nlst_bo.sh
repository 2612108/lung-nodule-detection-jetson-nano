#!/bin/bash
# board, main run: the 492 NLST scans once, in the locked random order, one process per scan. argv: scan_dir out_dir order_file
# A scan that ends without a result (error, out of memory, over 1800 s) is recorded as failed and never repeated. A scan cut off by a power loss or restart (started, no result, no failure record) is repeated once.
. ~/ai/env.sh; cd ~/bai10; IN=$1; O=$2; ORD=$3; mkdir -p $O $O/log one; md5sum -c --quiet KHOA_BO.md5 || { echo "LOCK BROKEN"; exit 1; }
while read k; do
  [ -f $O/$k.json ] && continue
  n=$(cat $O/log/$k.start 2>/dev/null | wc -l); [ $n -ge 2 ] && { echo "{\"case\": \"$k\", \"boxes\": [], \"err\": \"interrupted twice\", \"sec\": null}" > $O/$k.json; continue; }
  date +%s >> $O/log/$k.start; rm -f one/*; ln -s ../$IN/$k one/$k
  timeout -k 20 1800 python3 chay10.py one $O $CFG > $O/log/$k.log 2>&1; e=$?
  [ -f $O/$k.json ] || echo "{\"case\": \"$k\", \"boxes\": [], \"err\": \"exit $e\", \"sec\": null}" > $O/$k.json
  echo "$(date '+%d %H:%M:%S') $k exit $e $(grep -oE 'sec [0-9.]+|load s [0-9.]+|free [0-9]+|swap [0-9]+' $O/log/$k.log | tr '\n' ' ')" >> $O/log/tien_do.log
done < $ORD
echo DONE >> $O/log/tien_do.log
