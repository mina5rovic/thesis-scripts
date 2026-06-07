#!/bin/bash
set -euo pipefail
set -x

mkdir -p /mloscratch/homes/petrovic/logs

cp -r /mloscratch/homes/petrovic/disco /home/petrovic/disco
cp /mloscratch/homes/petrovic/datasets/PHI512MedicineBALANCEDTrain.txt /home/petrovic/PHI512MedicineBALANCEDTrain.txt

cd /home/petrovic/disco

localRunDir="/mloscratch/homes/petrovic/logs/federatedRegular"
mkdir -p "$localRunDir"

( DEBUG=* npm -w server start 2>&1 | tee "$localRunDir/server.log" ) &
SERVER_PID=$!

trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

sleep 100

DEBUG=* npm -w cli start -- --task privacyrun \
-d /home/petrovic/PHI512MedicineBALANCEDTrain.txt \
-V /mloscratch/homes/petrovic/datasets/val_256_medicine_balanced.txt \
--testID phimedsurgvalidation -u 2 -e 1 -s true -v 0 -r 1 -b 8 -m true --roundIterations 15 -o "$localRunDir" \
2>&1 | tee "$localRunDir/client.log"

kill $SERVER_PID 2>/dev/null || true
wait $SERVER_PID 2>/dev/null || true

