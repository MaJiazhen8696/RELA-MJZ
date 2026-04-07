# unset_proxy
# conda activate EX

# CUDA_VISIBLE_DEVICES=

# python train_net.py \
#     --config-file configs/referring_swin_base.yaml \
#     --num-gpus 8 --dist-url auto \
#     MODEL.WEIGHTS pretrained/swin_base_patch4_window12_384_22k.pkl \
#     OUTPUT_DIR results

CUDA_VISIBLE_DEVICES=0,1,4,5 python train_net.py \
    --config-file configs/referring_swin_tiny.yaml \
    --num-gpus 4 --dist-url auto \
    MODEL.WEIGHTS pretrained/swin_tiny_patch4_window7_224.pkl \
    OUTPUT_DIR results/Baseline/SwinT
