# unset_proxy
# conda activate EX


OUTPUT_DIR="results/BIND-8-20-base"
EX_CONTENT="
Swin-Base test
54c551ff5735ca94f1d89803912ea67636e3b65f
"

mkdir -p "${OUTPUT_DIR}"
printf '%s\n' "${EX_CONTENT}" > "${OUTPUT_DIR}/EX"

CUDA_VISIBLE_DEVICES=0,1,2,3 python train_net.py \
    --config-file configs/referring_swin_base.yaml \
    --num-gpus 4 --dist-url auto \
    MODEL.WEIGHTS model/pretrained/swin_base_patch4_window12_384_22k.pkl \
    OUTPUT_DIR "${OUTPUT_DIR}"
