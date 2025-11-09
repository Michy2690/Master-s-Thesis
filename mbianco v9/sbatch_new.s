#!/bin/bash
#SBATCH --account=tesi_mbianco
#SBATCH --job-name=train_mbianco
#SBATCH --partition=all_usr_prod
#SBATCH --output=/homes/mbianco/new_logs/out_%A_%a.txt
#SBATCH --constraint="gpu_1080_8G|gpu_A40_48G|gpu_RTX5000_16G|gpu_RTX6000_24G|gpu_RTXA5000_24G"
##SBATCH --constraint="gpu_A40_48G"
#SBATCH --gpus=1
#SBATCH --array=[9]
#SBATCH --cpus-per-gpu=1
#SBATCH --mem-per-cpu=18G
#SBATCH --time=0-6:00

##[0-4] tentativi imsize 64 e 256, patch 16 e 64, mse 40%, ssim 60% classi 1 e 2
##_ ripetuto 0-1 con mse 60%, ssim 40% NO

##64 -> 86% -1 , 67% -2
##256 -> 76% -1
##messo mse 20%, ssim 80%
##[4-5] tentativo transformer classico, mse 20%, ssim 80%
##[6-9] tentativo chess_patch 64, transformer classico patch 16

args=(
'--model=dae --dataset=MVTEC --n_epochs=0 --batch_size=32 --save_weights=False --diffusion=False --load_weights=True --with_chessboard=False --loss=MSE --lr=1e-3 --virtual_bs=True --image_size=256 --ssim=False'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3 --start_class=4 --virtual_bs=True --image_size=64 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3 --start_class=11 --virtual_bs=True --image_size=64 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=1 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=4 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=2 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=3 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE_classic --dataset=MVTEC --save_weights=False --n_epochs=0 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=0 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE_S --dataset=MVTEC --save_weights=False --n_epochs=0 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=0 --virtual_bs=True --image_size=256 --ssim=True'
'--model=dae --dataset=MVTEC --save_weights=False --n_epochs=0 --batch_size=32 --diffusion_dim=512 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=0 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE_classic --dataset=MVTEC --save_weights=False --n_epochs=3500 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=11 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE_classic --dataset=MVTEC --save_weights=False --n_epochs=4100 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=14 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE_classic --dataset=MVTEC --save_weights=False --n_epochs=4100 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=11 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE_S --dataset=MVTEC --save_weights=False --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=6 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE_S --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=10 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE_S --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=3 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE_S --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=10 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=10 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=13 --virtual_bs=True --image_size=256 --ssim=True'
'--model=dae --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=12 --virtual_bs=True --image_size=256 --ssim=True'
'--model=dae --dataset=MVTEC --save_weights=False --n_epochs=0 --batch_size=32 --diffusion_dim=512 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=14 --virtual_bs=True --image_size=256 --ssim=True'
'--model=dae --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=1 --virtual_bs=True --image_size=256 --ssim=True'
'--model=dae --dataset=MVTEC --save_weights=False --n_epochs=0 --batch_size=32 --diffusion_dim=512 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=6 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=5 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=11 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=12 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=0 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=False --n_epochs=0 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=8 --virtual_bs=True --image_size=256 --ssim=True'
)

python -u main.py  ${args[$SLURM_ARRAY_TASK_ID]}
