#!/bin/bash
#SBATCH --account=tesi_mbianco
#SBATCH --job-name=train_mbianco
#SBATCH --partition=all_usr_prod
#SBATCH --output=/homes/mbianco/logs/out_%A_%a.txt
#SBATCH --constraint="gpu_1080_8G|gpu_2080Ti_11G|gpu_A40_48G|gpu_RTX5000_16G|gpu_RTX6000_24G|gpu_RTXA5000_24G"
##SBATCH --constraint="gpu_A40_48G"
#SBATCH --gpus=1
#SBATCH --array=[7-8]
#SBATCH --cpus-per-gpu=1
#SBATCH --mem-per-cpu=18G
#SBATCH --time=0-12:00

##4 -> transformer invertito
##2-3 -> tentativo con architettura piccola e immagini 256 o 512 con patch di 32
##1 -> training precedente, GPU 48G
##5 -> tentativo Noise Target
##6 -> tentativo con ssim

args=(
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=15000 --batch_size=16 --diffusion_dim=1024 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=4000 --batch_size=16 --diffusion_dim=512 --enc_embed_dim=2048 --dec_embed_dim=1024 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=32 --loss=MSE --lr=1e-3 --start_class=3 --virtual_bs=False'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=5100 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=2 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=13000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=32 --loss=MSE --lr=1e-3 --start_class=1 --virtual_bs=True --image_size=512'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=10000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=1024 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=32 --loss=MSE --lr=1e-3 --start_class=9 --virtual_bs=True --image_size=256'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=15000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=False --image_target=False --time_steps=1024 --with_chessboard=False --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3 --start_class=1 --virtual_bs=True --image_size=64'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=10000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3 --start_class=2 --virtual_bs=True --image_size=64 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3 --start_class=4 --virtual_bs=True --image_size=64 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=12000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3 --start_class=7 --virtual_bs=True --image_size=64 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=15000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=5 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=15000 --batch_size=32 --diffusion_dim=512 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=64 --loss=MSE --lr=1e-3 --start_class=7 --virtual_bs=True --image_size=256 --ssim=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=5000 --batch_size=16 --diffusion_dim=512 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=32 --loss=MSE --lr=1e-3 --start_class=10'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=5000 --batch_size=16 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3 --start_class=1'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=5000 --batch_size=16 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3 --start_class=10'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=15000 --batch_size=16 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3 --start_class=13'
'--model=transformerAE --dataset=MVTEC --save_weights=False --n_epochs=700 --diffusion_dim=1024 --enc_embed_dim=2048 --dec_embed_dim=512 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=700 --diffusion_dim=1024 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=8 --loss=MSE --lr=1e-3'
)

python -u main.py  ${args[$SLURM_ARRAY_TASK_ID]}
