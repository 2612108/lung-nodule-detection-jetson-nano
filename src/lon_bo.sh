#!/bin/bash
# board, amendment A-3: 160x160x112 tiles with the original and the rewritten convolution on 8 pilot scans, one process per scan
. ~/ai/env.sh; cd ~/bai10; md5sum -c --quiet KHOA_BO.md5 || { echo "LOCK BROKEN"; exit 1; }
while pgrep -f "^python3 do_nhu.py" > /dev/null; do timeout 30 tail -f /dev/null; done
L=moc/log/lon.log; mkdir -p one_l
for c in native16 fast16; do m=${c%16}; n=0; bad=0; O=moc/lon_$c; mkdir -p $O
  for k in $(ls dev); do n=$((n+1)); [ -f $O/$k.json ] && continue; [ $c = fast16 ] && [ $n -gt 2 ] && [ $bad -ge 2 ] && { echo "STOP $c" >> $L; break; }
    rm -f one_l/*; ln -s ../dev/$k one_l/$k; timeout -k 20 3600 python3 chay10.py one_l $O core=128x128x96 mar=16x16x8 half=1 gate=1 skip=1 mode=$m > moc/log/lon_${c}_$k.log 2>&1; e=$?
    [ -f $O/$k.json ] || echo "{\"case\": \"$k\", \"boxes\": [], \"err\": \"exit $e\", \"sec\": null}" > $O/$k.json; grep -q '"err": ""' $O/$k.json || bad=$((bad+1)); echo "$(date '+%d %H:%M:%S') $k $c exit $e $(grep -oE 'sec [0-9.]+|out of memory' moc/log/lon_${c}_$k.log | head -1)" >> $L; done; done; echo LON_DONE >> $L
