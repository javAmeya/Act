# ACT for bimanual YAM (ABC sim)

ACT written from scratch, trained on the [ABC](https://github.com/amazon-far/abc) sim
episodes and evaluated in its MuJoCo simulator. State and action are 14D; cameras are
top, left and right.

## Setup (Linux + NVIDIA GPU)

Clone `abc` next to this repo and use its environment:

    cd ../abc && uv python pin 3.12 && uv sync
    uv pip install torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
    sudo apt-get install -y ffmpeg
    export ABC_CACHE=$PWD/cache
    uv run prepare.py --sim-data-list
    uv run prepare.py --sim-data sim_put_the_plastic_bottles_in_the_bin   # data + sim assets

## Train

    cd ../Act
    uv run --project ../abc python imitate_episode.py --ckpt_dir ckpt_bottles \
        --dataset_dir $ABC_CACHE/train_sim --val_dir $ABC_CACHE/val_sim \
        --task_name sim_put_the_plastic_bottles_in_the_bin

Add `--resume` to continue a stopped run.

## Evaluate

    uv run --project ../abc python imitate_episode.py --ckpt_dir ckpt_bottles --eval \
        --sim_task put_plastic_bottles_in_bin --save_video

## Limits

ACT has no language input, so train one model per task, and skip tasks where the
instruction changes between episodes (e.g. put_relative, multi_drawer_search).
Evaluation renders with `mujoco` and starts the arms at the mean first pose of the training
episodes. On a headless server set `MUJOCO_GL=egl`. If it is very slow, check that EGL is
using the NVIDIA GPU and not `llvmpipe` (CPU).