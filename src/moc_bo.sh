#!/bin/bash
# board: speed baselines, amendment A-2. One process per run; order file "scan config".
. ~/ai/env.sh; cd ~/bai10; md5sum -c --quiet KHOA_BO.md5 || { echo "LOCK BROKEN"; exit 1; }; mkdir -p one_m moc/log
while read k c; do
  O=moc/$c; mkdir -p $O; [ -f $O/$k.json ] && continue; B="core=96x96x64 mar=16x16x8"
  case $c in fast16) A="half=1 gate=1 skip=1 mode=fast";; fast32) A="half=0 gate=1 skip=1 mode=fast";; native16) A="half=1 gate=1 skip=1 mode=native";; native32) A="half=0 gate=1 skip=1 mode=native";; nogate16) A="half=1 gate=0 skip=1 mode=fast";; noskip16) A="half=1 gate=1 skip=0 mode=fast";; esac
  rm -f one_m/*; ln -s ../dev30/$k one_m/$k; timeout -k 20 3600 python3 chay10.py one_m $O $B $A > moc/log/${c}_$k.log 2>&1; e=$?
  [ -f $O/$k.json ] || echo "{\"case\": \"$k\", \"boxes\": [], \"err\": \"exit $e\", \"sec\": null}" > $O/$k.json
  echo "$(date '+%d %H:%M:%S') $k $c exit $e $(grep -oE 'sec [0-9.]+' moc/log/${c}_$k.log)" >> moc/log/tien_do.log
done < moc_thu_tu.txt
echo DONE >> moc/log/tien_do.log
