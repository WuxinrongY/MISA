#!/bin/bash
models=(
    "MISA-r18"
    "MISA-yolo11"
    )
    
dataset=IRDST
GAP=1
#######################################################
# train
#######################################################
for m in ${models[*]}
do
    echo runing ${dataset}_${m}-GAP${GAP}
    python tools.py --mode train \
        --path_yaml ${m}.yaml \
        --data_path ../custom_data/${dataset}/dataset.yaml \
        --device 0 \
        --project ${dataset} \
        --name ${dataset}_${m}-GAP${GAP} \
        --init_weight ""
done
#######################################################
# val
#######################################################
for m in ${models[*]}
do
    echo runing ${dataset}_${m}
    python tools.py --mode val \
        --init_weight ${dataset}/${dataset}_${m}-GAP${GAP}/weights/best.pt \
        --data_path ../custom_data/${dataset}/dataset.yaml \
        --device 0 \
        --project ${dataset} \
        --name ${dataset}_${m}-GAP${GAP}
done