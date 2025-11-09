#!/bin/bash
#SBATCH --account=tesi_mbianco
#SBATCH --job-name=train_mbianco
#SBATCH --partition=all_usr_prod
#SBATCH --output=/homes/mbianco/logs/out_%A_%a.txt
#SBATCH --exclude=aimagelab-srv-10
#SBATCH --gpus=1
#SBATCH --array=[0-1]
#SBATCH --cpus-per-gpu=1
#SBATCH --mem-per-cpu=18G
#SBATCH --time=0-4:00

#0 for visualizing qualitatives

args=(
'--model=transformerAE --dataset=MVTEC --save_weights=False --n_epochs=0 --batch_size=16 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3 --start_class=3'
'--model=transformerAE --dataset=MVTEC --save_weights=False --n_epochs=0 --batch_size=16 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3 --start_class=8'
'--model=transformerAE --dataset=MVTEC --save_weights=False --n_epochs=0 --batch_size=10 --diffusion_dim=512 --enc_embed_dim=512 --dec_embed_dim=256 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=8 --loss=MSE --lr=1e-3'
'--model=transformerAE --dataset=MVTEC --save_weights=False --n_epochs=0 --batch_size=16 --diffusion_dim=1024 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=16 --loss=MSE --lr=1e-3'
'--model=dae --start_class=9'
'--model=dae --with_chessboard=True --n_epochs=400'
'--model=transformerAE --with_chessboard=True --n_epochs=400'
'--model=transformerAE --save_weights=True --n_epochs=500 --diffusion_dim=768 --enc_embed_dim=512 --dec_embed_dim=1024 --mlp_hidden_dim=1024 --load_weights=False'
'--model=transformerAE --save_weights=True --n_epochs=200 --diffusion_dim=1024 --enc_embed_dim=768 --dec_embed_dim=1024 --mlp_hidden_dim=1024 --load_weights=True'
'--model=transformerAE --save_weights=True --n_epochs=200 --diffusion_dim=512 --enc_embed_dim=1024 --dec_embed_dim=512 --mlp_hidden_dim=1024 --load_weights=True '
'--model=dae --save_weights=True --n_epochs=400 --diffusion_dim=64 --image_target=False --time_steps=1024'
'--model=dae --save_weights=True --n_epochs=400 --diffusion_dim=64 --image_target=True --time_steps=32'
'--model=transformerAE --save_weights=True --n_epochs=200 --diffusion_dim=1024 --enc_embed_dim=768 --dec_embed_dim=1024 --mlp_hidden_dim=1024 --load_weights=True --image_target=True --time_steps=32'
'--model=transformerAE --save_weights=True --n_epochs=200 --diffusion_dim=512 --enc_embed_dim=1024 --dec_embed_dim=512 --mlp_hidden_dim=1024 --load_weights=True --image_target=True --time_steps=32'
'--model=dae --save_weights=True --n_epochs=400 --diffusion_dim=64 --load_weights=True --image_target=False --time_steps=1024 --with_chessboard=True'
'--model=transformerAE --save_weights=True --n_epochs=200 --diffusion_dim=1024 --enc_embed_dim=768 --dec_embed_dim=1024 --mlp_hidden_dim=1024 --load_weights=True --image_target=False --time_steps=32 --with_chessboard=True'
'--model=transformerAE --save_weights=True --n_epochs=200 --diffusion_dim=512 --enc_embed_dim=1024 --dec_embed_dim=512 --mlp_hidden_dim=1024 --load_weights=True --image_target=False --time_steps=1024 --with_chessboard=True'
'--model=dae --dataset=MVTEC --save_weights=True --n_epochs=300 --diffusion_dim=64 --load_weights=False --image_target=False --time_steps=1024 --with_chessboard=True --plot_results=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=200 --diffusion_dim=1024 --enc_embed_dim=768 --dec_embed_dim=1024 --mlp_hidden_dim=1024 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=200 --diffusion_dim=1024 --enc_embed_dim=768 --dec_embed_dim=1024 --mlp_hidden_dim=1024 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=False --plot_results=True'
'--model=dae --dataset=MVTEC --save_weights=True --n_epochs=300 --diffusion_dim=64 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=300 --diffusion_dim=1024 --enc_embed_dim=768 --dec_embed_dim=1024 --mlp_hidden_dim=1024 --load_weights=False --image_target=False --time_steps=1024 --with_chessboard=True --plot_results=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=300 --diffusion_dim=1024 --enc_embed_dim=768 --dec_embed_dim=1024 --mlp_hidden_dim=1024 --load_weights=False --image_target=False --time_steps=1024 --with_chessboard=False --plot_results=True'
'--model=dae --dataset=MVTEC --save_weights=True --n_epochs=200 --load_weights=False --diffusion=False --with_chessboard=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=200 --diffusion=False --enc_embed_dim=768 --dec_embed_dim=1024 --mlp_hidden_dim=1024 --load_weights=False --with_chessboard=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=200 --diffusion=False --enc_embed_dim=768 --dec_embed_dim=1024 --mlp_hidden_dim=1024 --load_weights=False --with_chessboard=False'
'--model=dae --dataset=MVTEC --save_weights=True --n_epochs=500 --diffusion_dim=128 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=400 --diffusion_dim=1024 --enc_embed_dim=1024 --dec_embed_dim=1280 --mlp_hidden_dim=1280 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=True'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=400 --diffusion_dim=1024 --enc_embed_dim=1024 --dec_embed_dim=1280 --mlp_hidden_dim=1280 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=False --plot_results=True'
'--model=dae --dataset=MVTEC --save_weights=True --n_epochs=400 --diffusion_dim=128 --load_weights=True --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=1000 --diffusion_dim=1024 --enc_embed_dim=384 --dec_embed_dim=768 --mlp_hidden_dim=1024 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False'
'--model=transformerAE --dataset=MVTEC --save_weights=True --n_epochs=1000 --diffusion_dim=1024 --enc_embed_dim=384 --dec_embed_dim=768 --mlp_hidden_dim=1024 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=False --plot_results=False'
'--model=dae --dataset=MVTEC --save_weights=True --n_epochs=600 --diffusion_dim=128 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=False --plot_results=False'
'--model=transformerAE --dataset=MVTEC --save_weights=False --n_epochs=350 --diffusion=False --enc_embed_dim=128 --dec_embed_dim=512 --mlp_hidden_dim=1024 --load_weights=False --with_chessboard=True --plot_results=False'
'--model=transformerAE --dataset=MVTEC --save_weights=False --n_epochs=350 --diffusion=False --enc_embed_dim=128 --dec_embed_dim=512 --mlp_hidden_dim=1024 --load_weights=False --with_chessboard=False --plot_results=False'
'--model=dae --dataset=MVTEC --save_weights=True --n_epochs=350 --diffusion=False --load_weights=False --with_chessboard=True --plot_results=False'
'--model=dae --dataset=MVTEC --save_weights=True --n_epochs=350 --diffusion=False --load_weights=False --with_chessboard=False --plot_results=False'
'--model=transformerAE --dataset=MVTEC --save_weights=False --n_epochs=800 --diffusion_dim=256 --enc_embed_dim=48 --dec_embed_dim=320 --mlp_hidden_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=8 --loss=Fourier --lr=1e-4'
'--model=transformerAE --dataset=MVTEC --save_weights=False --n_epochs=1000 --diffusion_dim=256 --enc_embed_dim=2048 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=8 --loss=MSE --lr=1e-3'
'--model=transformerAE --dataset=MVTEC --save_weights=False --n_epochs=1000 --diffusion_dim=256 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=8 --loss=MSE --lr=1e-3'
'--model=transformerAE --dataset=MVTEC --save_weights=False --n_epochs=1000 --diffusion_dim=256 --enc_embed_dim=1024 --dec_embed_dim=512 --load_weights=False --image_target=True --time_steps=32 --with_chessboard=True --plot_results=False --patch_dim=4 --loss=MSE --lr=1e-3'
)

python -u main.py  ${args[$SLURM_ARRAY_TASK_ID]}