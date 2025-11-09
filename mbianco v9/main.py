import argparse
import global_variables as gv
import torch
from torchvision import datasets
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.nn import MSELoss
import random
from utils import getChessboards, displayResults, displayResultsChess, calculateROC, calculateROCChess, init_weights, sinusoidal_embedding, cosine_beta_schedule, get_noised_images
from utils import displayResultsDiffusion, calculateROCDiffusion, plot_ROC, plot_loss, showImages
from models import getModel
from DATASETS.MVTEC.MVTECDATASET import MVTecDataset
import wandb
import copy
import numpy as np
import torch.nn.functional as F
import ipdb
from global_variables import FourierDistanceLoss, SSIMLoss
import os
import matplotlib.pyplot as plt
from pytorch_msssim import SSIM, MS_SSIM
import lpips
import pdb

"""
PARAMS:
--lr
--model
--n_epochs
--chessboard
--dataset
--batch_size
"""

parser = argparse.ArgumentParser()
parser.add_argument('--lr', nargs='?', default=1e-3, type=float)
parser.add_argument('--model', nargs='?', default='dae', type=str)
parser.add_argument('--n_epochs', nargs='?', default=200, type=int)
parser.add_argument('--with_chessboard', nargs='?', default='False', type=str)
parser.add_argument('--dataset', nargs='?', default='cifar10', type=str)
parser.add_argument('--batch_size', nargs='?', default=64, type=int)
parser.add_argument('--load_weights', nargs='?', default='False', type=str)
parser.add_argument('--start_epoch', nargs='?', default=0, type=int)
parser.add_argument('--enc_embed_dim', nargs='?', default=64, type=int)
parser.add_argument('--dec_embed_dim', nargs='?', default=128, type=int)
parser.add_argument('--mlp_hidden_dim', nargs='?', default=192, type=int)
parser.add_argument('--plot_results', nargs='?', default='False', type=str)
parser.add_argument('--save_weights', nargs='?', default='False', type=str)
parser.add_argument('--start_class', nargs='?', default=0, type=int)
parser.add_argument('--diffusion', nargs='?', default='True', type=str)
parser.add_argument('--time_steps', nargs='?', default=1024, type=int) #8196
parser.add_argument('--diffusion_dim', nargs='?', default=64, type=int)
parser.add_argument('--image_target', nargs='?', default='False', type=str)
parser.add_argument('--loss', nargs='?', default='MSE', type=str)
parser.add_argument('--patch_dim', nargs='?', default=16, type=int)
parser.add_argument('--virtual_bs', nargs='?', default='False', type=str)
parser.add_argument('--image_size', nargs='?', default=512, type=int)
parser.add_argument('--ssim', nargs='?', default='False', type=str)

args = parser.parse_args()

def parse_bool(param):
    if param == 'True':
        return True
    elif param == 'False':
        return False
    return None

if __name__ == '__main__':

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('DEVICE: ', device)
    print(args)
    #get parameters
    lr = args.lr
    model = args.model
    if model != 'dae' and model != 'transformerAE' and model != 'transformerAE_classic' and model != 'transformerAE_S' and model != 'mlp':
        raise Exception('--model not supported, available models: dae, transformerAE, transformerAE_classic, transformerAE_S, mlp')
    
    n_epochs = args.n_epochs
    plot_results = parse_bool(args.plot_results)
    if plot_results is None:
        raise Exception('--plot_results not supported, must be True or False')
    save_weights = parse_bool(args.save_weights)
    if save_weights is None:
        raise Exception('--save_weights not supported, must be True or False')
    diffusion = parse_bool(args.diffusion)
    if diffusion is None:
        raise Exception('--diffusion not supported, must be True or False')
    image_target = parse_bool(args.image_target)
    if image_target is None:
        raise Exception('--image_target not supported, must be True or False')
    
    loss_type = args.loss
    if loss_type != 'MSE' and loss_type != 'Fourier':
        raise Exception('--loss not supported, available losses: MSE, Fourier')
    
    batch_size = args.batch_size

    virtual_bs = parse_bool(args.virtual_bs)
    if virtual_bs is None:
        raise Exception('--virtual_bs not supported, must be True or False')
    
    ssim_choice = parse_bool(args.ssim)
    if ssim_choice is None:
        raise Exception('--ssim not supported, must be True or False')
    
    if virtual_bs:
        accumulation_steps = 2
        virtual_batch_size = batch_size
        batch_size = virtual_batch_size // accumulation_steps
    else:
        accumulation_steps = 1

    patch_dim = args.patch_dim
    image_size = args.image_size
    categories = None
    dataset = args.dataset
    if dataset == 'cifar10':
        if diffusion:
            train_dataset = datasets.CIFAR10(gv.CIFAR_PATH, train=True, download=True,
                                    transform=gv.transforms_diffusion)

            test_dataset = datasets.CIFAR10(gv.CIFAR_PATH, train=False, download=True,
                                            transform=gv.transforms_diffusion)
        else:
            train_dataset = datasets.CIFAR10(gv.CIFAR_PATH, train=True, download=True,
                                    transform=gv.transforms_train)

            test_dataset = datasets.CIFAR10(gv.CIFAR_PATH, train=False, download=True,
                                            transform=gv.transforms_test)
        
        #image_size = 32
        #patch_dim = 8
        channels = 3
        step_size = patch_dim // 2
    elif dataset == 'MNIST':
        train_dataset = datasets.MNIST(gv.MNIST_PATH, train=True, download=True,
                               transform=gv.transforms_diffusion)

        test_dataset = datasets.MNIST(gv.MNIST_PATH, train=False, download=True,
                                transform=gv.transforms_diffusion)
        #image_size = 28
        #patch_dim = 7
        channels = 1
        step_size = 4
    elif dataset == 'MVTEC':
        if diffusion:
            transf_train, transf_test = gv.getTransformsDiffusion(image_size)
            train_dataset = MVTecDataset(gv.MVTEC_PATH, transform=transf_train, mode='train')

            test_dataset = MVTecDataset(gv.MVTEC_PATH, transform=transf_test, mode='test')
        else:
            train_dataset = MVTecDataset(gv.MVTEC_PATH, transform=gv.transforms_mvtec_train, mode='train')

            test_dataset = MVTecDataset(gv.MVTEC_PATH, transform=gv.transforms_mvtec_test, mode='test')
        
        #print(train_dataset.data.mean(axis=(0,1,2)) / 255)
        #print(train_dataset.data.std(axis=(0,1,2)) / 255)
        #image_size = 256 #128
        #patch_dim = 8 #32
        channels = 3
        step_size = patch_dim // 2 #16
        categories = train_dataset.classes
    else:
        raise Exception('--dataset not supported, available datasets: cifar10, MVTEC')
    #cpu_usage = psutil.cpu_percent(interval=1)
    #print(f"Current CPU usage: {cpu_usage}%")
    original_train_targets = copy.deepcopy(train_dataset.targets)
    original_train_data = copy.deepcopy(train_dataset.data)
    original_test_targets = copy.deepcopy(test_dataset.targets)
    original_test_data = copy.deepcopy(test_dataset.data)

    with_chessboard = parse_bool(args.with_chessboard)
    if with_chessboard is None:
        raise Exception('--with_chessboard not supported, must be True or False')
    chessboards = getChessboards(step_size=step_size, effective=with_chessboard, image_size=image_size)

    load_weights = parse_bool(args.load_weights)
    if load_weights is None:
        raise Exception('--load_weights not supported, must be True or False')
    time_steps = args.time_steps
    start_epoch = args.start_epoch

    n_classes = len(train_dataset.classes)
    start_class = args.start_class
    diffusion_dim = args.diffusion_dim

    for i_class in range(start_class, n_classes):
        
        print('---------TRAINING CLASS {}---------'.format(i_class))
        model = getModel(args.model, enc_embed_dim=args.enc_embed_dim, dec_embed_dim=args.dec_embed_dim, mlp_hidden_dim=args.mlp_hidden_dim, patch_dim=patch_dim, image_size=image_size, channels=channels, diff_embed_dim=diffusion_dim).to(device)
        model.apply(init_weights)

        optimizer = optim.AdamW(model.parameters(), lr=lr)  # optimizer
        if loss_type == 'MSE':
            loss_fun = MSELoss(reduction='none')
        else:
            loss_fun = FourierDistanceLoss()
        
        loss_ssim = SSIM(data_range=2.0)
        loss_lpips = lpips.LPIPS(net='alex').to(device)
        
        title = args.dataset
        title_ROC = args.dataset

        if with_chessboard:
            title = "{}_{}_chess_class_{}".format(title, model.__class__.__name__, i_class)
            title_ROC = "{}_{}_chess_class_{}".format(title_ROC, model.__class__.__name__, i_class)
        else:
            title = "{}_{}_class_{}".format(title, model.__class__.__name__, i_class)
            title_ROC = "{}_{}_class_{}".format(title_ROC, model.__class__.__name__, i_class)
        
        if diffusion:
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)  # optimizer #wd=1e-2
            title = "{}_diffusion_{}_IT-{}".format(title, args.enc_embed_dim, image_target)
            title_ROC = "{}_diffusion_{}_IT-{}".format(title_ROC, args.enc_embed_dim, image_target)

        if ssim_choice:
            title = "{}_ssim".format(title)
            title_ROC = "{}_ssim".format(title_ROC)

        title = "{}_{}_{}_{}".format(title, loss_type, image_size, patch_dim)
        title_ROC = "{}_{}_{}_{}".format(title_ROC, loss_type, image_size, patch_dim)
        
        if plot_results:
            wandb.init(
                # set the wandb project where this run will be logged
                project="ANOMALY DETECTION",

                name=title,

                reinit=True,

                # track hyperparameters and run metadata
                config={
                "learning_rate": lr,
                "architecture": model.__class__.__name__,
                "dataset": args.dataset,
                "epochs": n_epochs,
                "diffusion": diffusion,
                "image_target": image_target,
                "with_chessboard": with_chessboard,
                "loss": loss_type,
                "patch_dim": patch_dim
                }
            )
        
        if load_weights:
            if os.path.isfile('./weights/weights_{}.pth'.format(title)):
                model.load_state_dict(torch.load('./weights/weights_{}.pth'.format(title), map_location=torch.device('cpu')))
                print('Loaded previous weights')
            else:
                print('Tried to load weights, but found no checkpoint')

        train_dataset.targets = copy.deepcopy(original_train_targets)
        train_dataset.data = copy.deepcopy(original_train_data)
        mean = train_dataset.data.mean(axis=(0,1,2)) / 255
        std = train_dataset.data.std(axis=(0,1,2)) / 255
        print(mean)
        print(std)
        test_dataset.targets = copy.deepcopy(original_test_targets)
        test_dataset.data = copy.deepcopy(original_test_data)

        train_dataset.targets = torch.Tensor(train_dataset.targets)
        test_dataset.targets = torch.Tensor(test_dataset.targets)
        
        #FILTER DATASET
        idx_train = (train_dataset.targets==i_class)
        idx_test = (test_dataset.targets==i_class)
        train_dataset.targets = train_dataset.targets[idx_train]
        train_dataset.data = train_dataset.data[idx_train]
        if dataset == 'MVTEC':
            test_dataset.targets = test_dataset.targets[idx_test]
            test_dataset.data = test_dataset.data[idx_test]
        print("Train set size:", len(train_dataset))
        print("Test set size:", len(test_dataset))
        print(train_dataset.targets)
        print(test_dataset.targets)

        train_iterator = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_iterator = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        betas = cosine_beta_schedule(time_steps)
        alphas = 1-betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod) #alpha
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod) #sigma
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

        log_snr = torch.log(alphas_cumprod / (1. - alphas_cumprod)).clamp(1).to(device)
        losses = []
        #train
        for e in range(start_epoch, start_epoch + n_epochs):
            # set the train mode
            model.train()
            epoch_loss = 0
            num_examples = 0
            mse_tot = 0
            ssim_tot = 0
            for i, (x, y) in enumerate(train_iterator):
                #showImages(x, x, '', i)
                #pdb.set_trace()
                if diffusion:
                    #time_steps_schedule = random.sample(range(0, time_steps), x.shape[0])
                    time_steps_schedule = np.random.choice(range(0, time_steps), size=x.shape[0], replace=True)
                    x_noise, noise = get_noised_images(x, time_steps_schedule, alphas_cumprod)
                    embedding = sinusoidal_embedding(torch.Tensor(time_steps_schedule), diffusion_dim, time_steps, device).to(device)
                else:
                    x_noise = torch.clip(x + torch.randn_like(x) * 0.4, 0., 1.)
                    embedding = None

                if with_chessboard:
                    chessboard_index = [random.randint(0, 1) for _ in range(x.shape[0])]
                    chessboard = torch.zeros((x.shape))
                    opposite_chessboard = torch.zeros((x.shape))
                    for c in range(chessboard.shape[0]):
                        chessboard[c] = chessboards[chessboard_index[c]]
                        opposite_chessboard[c] = chessboards[1-chessboard_index[c]]
                    
                    x_noise = x * chessboard + x_noise * opposite_chessboard

                    chessboard = chessboard.to(device)
                    opposite_chessboard = opposite_chessboard.to(device)
                else:
                    chessboard = None
                    opposite_chessboard = None
                    
                #pdb.set_trace()
                x_noise = x_noise.to(device)
                x = x.to(device)

                # update the gradients to zero
                #optimizer.zero_grad()
                #ipdb.set_trace()
                # forward pass
                if diffusion:
                    if image_target:                
                        out = model(x_noise, mask=chessboard, embedding_diffusion=embedding)
                    else:
                        out = model(x_noise, mask=chessboard, embedding_diffusion=embedding)
                else:
                    out = model(x_noise, mask=chessboard, embedding_diffusion=embedding)
                
                
                if diffusion:
                    if image_target:
                        loss_mse = loss_fun(out, x)
                    else:
                        loss_mse = loss_fun(out, noise.to(device))
                else:
                    loss_mse = loss_fun(out, x)
                
                if diffusion and image_target:
                    loss_mse *= log_snr[time_steps_schedule].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

                if with_chessboard:
                    loss_mse = loss_mse[chessboard == 0]                

                loss_mse = loss_mse.mean()
                if ssim_choice:
                    if with_chessboard:
                        loss_ssim_val = (1-loss_ssim(x*opposite_chessboard, out*opposite_chessboard))
                        loss_lpips_val = (loss_lpips(x*opposite_chessboard, out*opposite_chessboard) * log_snr[time_steps_schedule].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)).mean()
                    else:
                        loss_ssim_val = (1-loss_ssim(x, out))
                        loss_lpips_val = (loss_lpips(x, out) * log_snr[time_steps_schedule].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)).mean()
                    loss = loss_mse * 0.15 + loss_lpips_val * 0.55 + loss_ssim_val * 0.3 #0.2, 0.8 #prova 0.35, 0.35, 0.3
                    #loss = loss_mse + loss_lpips_val * 0.5
                else:
                    loss = loss_mse

                # backward pass
                loss = loss / accumulation_steps  # Normalize loss to account for accumulation
        
                loss.backward()
                
                # Gradient accumulation
                if (i + 1) % accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    epoch_loss += loss.item()
                    #mse_tot += loss_mse.item()
                    #ssim_tot += loss_ssim_val.item()
                    num_examples += len(x)
                #loss.backward()
                # update the weights
                #optimizer.step()
            final_mse = mse_tot / num_examples
            #final_ssim = ssim_tot / num_examples
            final_loss = epoch_loss/num_examples
            losses.append(final_loss)
            if plot_results:
                wandb.log({"loss_{}".format(title): final_loss})
            print(f'Epoch {e}, Train Loss: {final_loss}')
            #print("MSE: {}, SSIM: {}".format(mse_tot, ssim_tot))
            if save_weights and (e+1) % 100 == 0:
                torch.save(model.state_dict(), './weights/weights_{}.pth'.format(title))
                print("Saved checkpoint")

            if (e+1) % 500 == 0:
                plot_loss(losses, model.__class__.__name__, title)
                #fpr, tpr, roc_auc = calculateROCDiffusion(model, test_iterator, i_class, title, categories, time_steps, image_target, chessboards if with_chessboard else None, diffusion_dim)
                #plot_ROC(fpr, tpr, roc_auc, title, i_class, model.__class__.__name__, image_size)
        if losses:
            plot_loss(losses, model.__class__.__name__, title)
        if save_weights:
            torch.save(model.state_dict(), './weights/weights_{}.pth'.format(title))
            print("Saved checkpoint")
        
        if diffusion == True:
            #displayResultsDiffusion(model, test_dataset, i_class, diffusion_dim, title, image_target=image_target, time_steps=time_steps, dataset=dataset, chessboards=chessboards if with_chessboard else None)
            fpr, tpr, roc_auc = calculateROCDiffusion(model, test_iterator, i_class, title, categories, time_steps, image_target, chessboards if with_chessboard else None, diffusion_dim)
        elif with_chessboard == True:
            displayResultsChess(model, test_dataset, chessboards, i_class, title, dataset, mean, std)
            fpr, tpr, roc_auc = calculateROCChess(model, test_iterator, chessboards, i_class, title, categories)
        else:
            displayResults(model, test_dataset, i_class, title, dataset, mean, std)
            fpr, tpr, roc_auc = calculateROC(model, test_iterator, i_class, title, categories)
        plot_ROC(fpr, tpr, roc_auc, title, i_class, model.__class__.__name__, image_size)
        if plot_results:
            data = [[x, y] for (x, y) in zip(fpr, tpr)]
            table = wandb.Table(data=data, columns=["x", "y"])
            wandb.log({"roc_curve_{}".format(title_ROC): wandb.plot.line(table, "fpr", "tpr", title="ROC_CURVE")})
            wandb.finish()

            
