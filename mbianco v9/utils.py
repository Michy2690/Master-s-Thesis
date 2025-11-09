import torch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc
import copy
from torch import nn
import math
import random
import torch.nn.functional as F
import pdb
import global_variables as gv
import pickle
from pytorch_msssim import ssim
import lpips

def getChessboards(step_size=4, effective=False, image_size=32):
    step_size = step_size
    image_size = image_size
    n_step = int(image_size / step_size / 2)
    #print(n_step)
    chessboard = torch.ones(3, image_size, image_size, dtype=torch.int16) # * 255 #uncomment to visualize the chessboard

    if effective == False:
        return [chessboard, chessboard]
    
    #print(chessboard.shape)
    prec_black = False
    prec_row_black = False
    for i in range(n_step):
        for j in range(n_step):

            if not prec_black or (not prec_row_black and j == 0):
                chessboard[:, i*int(image_size / n_step): (i+1)*int(image_size / n_step), j*int(image_size / n_step): (j+1)*int(image_size / n_step)] = 0

            if j < n_step - 1:
                prec_black = not prec_black
        prec_row_black = not prec_row_black

    #print(chessboard)
    #plt.imshow(chessboard.numpy().transpose(1,2,0))
    #plt.savefig('./chess.png')
    reverse_chessboard = copy.deepcopy(chessboard)
    reverse_chessboard[reverse_chessboard == 0] = 2
    reverse_chessboard[reverse_chessboard == 1] = 0
    reverse_chessboard[reverse_chessboard == 2] = 1

    return [chessboard, reverse_chessboard]

#-------------------------------------------------------------DISPLAY IMAGES-------------------------------------------------------------#

def displayResultsChess(model, test_dataset, chessboards, i_class, title, dataset, mean, std, n_images=10):
    device = torch.device(next(model.parameters()).device)
    n = n_images
    plt.figure(figsize=(16,4.5))
    targets = np.array(test_dataset.targets)
    if dataset == 'MVTEC':
        PATH = '{}/DATA/TEST/{}_labels.pkl'.format(gv.MVTEC_PATH, test_dataset.classes[i_class])  
        with open(PATH, 'rb') as file:
            targets = np.array(pickle.load(file))
        t_idx = dict()
        for i in range(n):
            if i < n // 2:
                t_idx[i] = np.where(targets==0)[0][i]
            else:
                t_idx[i] = np.where(targets==1)[0][i]
    else:
        t_idx = {i:np.where(targets==i)[0][0] for i in range(n)}
    
    for i in range(n):

        ax = plt.subplot(3,n,i+1)
        img = test_dataset[t_idx[i]][0].unsqueeze(0)
        _, ch, h, w = img.shape
        #print(img.shape)
        #image_noisy = torch.clip(img + torch.randn_like(img) * noise_factor, 0., 1.)
        new_img = torch.zeros(img.shape).to(device)
        for c, chessboard in enumerate(chessboards):
            image_noisy = img * chessboard
            image_noisy = image_noisy.to(device)

            model.eval()

            with torch.no_grad():
                rec_img = model(image_noisy.float(), mask=chessboard.unsqueeze(0).to(device))
                rec_img = rec_img.view(rec_img.shape[0], ch, h, w)

                chess = chessboards[1-c]
                chess = chess.to(device)

                new_img += rec_img * chess
        
        img = img.cpu().squeeze(dim=0).numpy()# * std.reshape((ch, 1, 1)) + mean.reshape((ch, 1, 1))
        new_img = new_img.cpu().squeeze(dim=0).numpy()# * std.reshape((ch, 1, 1)) + mean.reshape((ch, 1, 1))
        
        plt.imshow(np.clip(img.transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n//2:
            ax.set_title('Original images')
        """
        ax = plt.subplot(3, n, i + 1 + n)
        plt.imshow(np.clip(image_noisy.cpu().squeeze(dim=0).numpy().transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n//2:
            ax.set_title('Corrupted images')
        """
        ax = plt.subplot(3, n, i + 1 + n + n)
        plt.imshow(np.clip(new_img.transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n//2:
            ax.set_title('Reconstructed images')
    plt.subplots_adjust(left=0.1,
            bottom=0.1,
            right=0.7,
            top=0.9,
            wspace=0.3,
            hspace=0.3)
    #plt.show()
    plt.savefig('./results/{}/visual_chess_{}.png'.format(model.__class__.__name__, title))
    plt.close()

def displayResults(model, test_dataset, i_class, title, dataset, mean, std, n_images=10):
    device = torch.device(next(model.parameters()).device)
    n = n_images
    plt.figure(figsize=(16,4.5))
    targets = np.array(test_dataset.targets)
    if dataset == 'MVTEC':
        PATH = '{}/DATA/TEST/{}_512_labels.pkl'.format(gv.MVTEC_PATH, test_dataset.classes[i_class])  
        with open(PATH, 'rb') as file:
            targets = np.array(pickle.load(file))
        t_idx = dict()
        for i in range(n):
            if i < n // 2:
                t_idx[i] = np.where(targets==0)[0][i]
            else:
                t_idx[i] = np.where(targets==1)[0][i]
    else:
        t_idx = {i:np.where(targets==i)[0][0] for i in range(n)}
    
    for i in range(n):

        
        img = test_dataset[t_idx[i]][0].unsqueeze(0).to(device)
        _, ch, h, w = img.shape
        #pdb.set_trace()
        #print(img.shape)
        model.eval()

        with torch.no_grad():
            rec_img = model(img.float())
            rec_img = rec_img.view(rec_img.shape[0], ch, h, w)

        showSingles(img, rec_img, i_class, i)
        ax = plt.subplot(3,n,i+1)
        img = img.cpu().squeeze(dim=0).numpy()# * std.reshape((ch, 1, 1)) + mean.reshape((ch, 1, 1))
        rec_img = rec_img.cpu().squeeze(dim=0).numpy()# * std.reshape((ch, 1, 1)) + mean.reshape((ch, 1, 1))

        plt.imshow(np.clip(img.transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n//2:
            ax.set_title('Original images')
        """
        ax = plt.subplot(3, n, i + 1 + n)
        plt.imshow(np.clip(image_noisy.cpu().squeeze(dim=0).numpy().transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n//2:
            ax.set_title('Corrupted images')
        """
        ax = plt.subplot(3, n, i + 1 + n + n)
        plt.imshow(np.clip(rec_img.transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n//2:
            ax.set_title('Reconstructed images')
    plt.subplots_adjust(left=0.1,
            bottom=0.1,
            right=0.7,
            top=0.9,
            wspace=0.3,
            hspace=0.3)
    #plt.show()
    plt.savefig('./results/{}/visual_plain_{}.png'.format(model.__class__.__name__, title))
    plt.close()

#-------------------------------------------------------------ROC-------------------------------------------------------------#
    
def calculateROCChess(model, test_iterator, chessboards, i_class, title, categories=None):
    device = torch.device(next(model.parameters()).device)
    losses_cur = []
    with torch.no_grad():
        for i, (x, y) in enumerate(test_iterator):
            x = x.to(device)
            x_new = torch.zeros(x.shape).to(device)
            for c, chessboard in enumerate(chessboards):
                chess = chessboard
                chess = chess.to(device)
                x_noise = (x * chess).to(device)
                
                # forward pass
                x_rec = model(x_noise.float(), mask=chess.unsqueeze(0).repeat(x_noise.shape[0], 1, 1, 1))

                chess = chessboards[1-c]
                chess = chess.to(device)
                x_new += x_rec * chess
            losses_cur.append(torch.pow((x_new-x), 2).mean((1,2,3)).cpu())
    losses_cur = np.concatenate(losses_cur)
    #print(losses_cur.shape)
    if categories is None:
        labels_cur = np.array([label for label in test_iterator.dataset.targets])
        labels_cur = np.where(labels_cur == i_class, 0, 1)
    else:
        PATH = '{}/DATA/TEST/{}_512_labels.pkl'.format(gv.MVTEC_PATH, categories[i_class])  
        with open(PATH, 'rb') as file:
            labels_cur = np.array(pickle.load(file))
    
    #print(labels_cur)
    fpr, tpr, thresholds = roc_curve(labels_cur, losses_cur)
    roc_auc = auc(fpr, tpr)
    #with open('./results/{}/roc_chess_{}.txt'.format(model.__class__.__name__, title), 'a') as f:
    #    f.write('Class {}: roc auc -> {}\n'.format(i_class, roc_auc))
    
    return fpr, tpr, roc_auc

def calculateROC(model, test_iterator, i_class, title, categories):
    device = torch.device(next(model.parameters()).device)
    losses_cur = []
    with torch.no_grad():
        for i, (x, y) in enumerate(test_iterator):
            x = x.to(device)
            # forward pass
            x_rec = model(x.float())
            losses_cur.append(torch.pow((x_rec-x), 2).mean((1,2,3)).cpu())
    losses_cur = np.concatenate(losses_cur)
    if categories is None:
        labels_cur = np.array([label for label in test_iterator.dataset.targets])
        labels_cur = np.where(labels_cur == i_class, 0, 1)
    else:
        PATH = '{}/DATA/TEST/{}_512_labels.pkl'.format(gv.MVTEC_PATH, categories[i_class])  
        with open(PATH, 'rb') as file:
            labels_cur = np.array(pickle.load(file))
    #print(labels_cur)
           
    fpr, tpr, thresholds = roc_curve(labels_cur, losses_cur)
    roc_auc = auc(fpr, tpr)
    #with open('./results/{}/roc_plain_{}.txt'.format(model.__class__.__name__, title), 'a') as f:
    #    f.write('Class {}: roc auc -> {}\n'.format(i_class, roc_auc))

    return fpr, tpr, roc_auc

def init_weights(module):
    if isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d) or isinstance(module, nn.ConvTranspose2d):
        # Initialize weights with values from a normal distribution
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            # Initialize biases with zeros
            nn.init.constant_(module.bias, 0)

#-------------------------------------------------------------DIFFUSION MODEL-------------------------------------------------------------#

def displayResultsDiffusion(model, test_dataset, i_class, diff_embed_dim, title, image_target, time_steps, dataset, chessboards=None, n_images=10):
    device = torch.device(next(model.parameters()).device)
    n = n_images
    plt.figure(figsize=(16,4.5))
    targets = np.array(test_dataset.targets)
    if dataset == 'MVTEC':
        PATH = '{}/DATA/TEST/{}_512_labels.pkl'.format(gv.MVTEC_PATH, test_dataset.classes[i_class])  
        with open(PATH, 'rb') as file:
            targets = np.array(pickle.load(file))
        t_idx = dict()
        for i in range(n):
            if i < n // 2:
                t_idx[i] = np.where(targets==0)[0][i]
            else:
                t_idx[i] = np.where(targets==1)[0][i]
    else:
        t_idx = {i:np.where(targets==i)[0][0] for i in range(n)}

    betas = cosine_beta_schedule(time_steps)
    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
    posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
    
    channels, h, w = test_dataset[0][0].shape
    img = torch.zeros((n, channels, h, w))
    for i in range(n):
        img[i] = test_dataset[t_idx[i]][0]

    #time_steps_schedule = [random.randint(0, time_steps-1)]
    time_steps_schedule = [time_steps-1 for _ in range(n)]
    if image_target:
        img_noise = torch.randn_like(img)
    else:
        img_noise, _ = get_noised_images(img, time_steps_schedule, alphas_cumprod)
    model.eval()
    img_noisy = copy.deepcopy(img_noise)
    img_noise = img_noise.to(device)
    img = img.to(device)
    betas = betas.to(device)
    sqrt_recip_alphas = sqrt_recip_alphas.to(device)
    sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod.to(device)
    posterior_variance = posterior_variance.to(device)
    #step = time_steps-1
    #print(step)
    time_steps_inference = 1024 if not image_target else 32
    scale_factor = 1 #time_steps // time_steps_inference
    #pdb.set_trace()
    if chessboards is not None:
        with torch.no_grad():
            img_final = torch.zeros(img_noise.shape).to(device)
            initial_img_noise = copy.deepcopy(img_noise)
            for c in range(len(chessboards)):
                chess = chessboards[c].unsqueeze(0).repeat(n, 1, 1, 1).to(device)
                opposite_chess = chessboards[1-c].unsqueeze(0).repeat(n, 1, 1, 1).to(device)
                img_curr = copy.deepcopy(img).to(device)
                img_noise = copy.deepcopy(initial_img_noise).to(device)
                
                for t in range(1, time_steps, scale_factor)[::-1]:
                    #print(t)
                    schedule = [t for _ in range(n)]
                    embedding = sinusoidal_embedding(torch.Tensor(schedule), diff_embed_dim, time_steps, device).to(device)
                    img_noise = img_curr * chess + img_noise * opposite_chess
                    if image_target:                
                        out = model(img_noise.float(), mask=chess, embedding_diffusion=embedding)
                    else:
                        out = model(img_noise.float(), mask=chess, embedding_diffusion=embedding)
                    if image_target:
                        if t > 1:
                            img_noise, _ = get_noised_images(out, [t-1 for _ in range(n)], alphas_cumprod.to(device))
                        else:
                            img_noise = out
                    else:
                        noise = torch.randn_like(img_noise)
                        img_noise = sqrt_recip_alphas[schedule][:, None, None, None] * (img_noise - betas[schedule][:, None, None, None] * out / sqrt_one_minus_alphas_cumprod[schedule][:, None, None, None])
                        if t > 1:
                            img_noise += torch.sqrt(posterior_variance[schedule])[:, None, None, None] * noise
                #pdb.set_trace()
                img_final += img_noise * opposite_chess
            img_noise = img_final  
    else:
        with torch.no_grad():
            for t in range(1, time_steps, scale_factor)[::-1]:
                #print(t)
                schedule = [t for _ in range(n)]
                embedding = sinusoidal_embedding(torch.Tensor(schedule), diff_embed_dim, time_steps, device).to(device)
                out = model(img_noise.float(), embedding_diffusion=embedding)
                if image_target:
                    if t > 1:
                        img_noise, _ = get_noised_images(out, [t-1 for _ in range(n)], alphas_cumprod.to(device))
                    else:
                        img_noise = out
                else:
                    noise = torch.randn_like(img_noise)
                    img_noise = sqrt_recip_alphas[schedule][:, None, None, None] * (img_noise - betas[schedule][:, None, None, None] * out / sqrt_one_minus_alphas_cumprod[schedule][:, None, None, None])
                    if t > 1:
                        img_noise += torch.sqrt(posterior_variance[schedule])[:, None, None, None] * noise
    #pdb.set_trace()
    img = img * 0.5 + 0.5
    img_noise = img_noise * 0.5 + 0.5
    for i in range(n):
        ax = plt.subplot(3,n,i+1)
        plt.imshow(np.clip(img[i].cpu().numpy().transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n//2:
            ax.set_title('Original images')
        
        ax = plt.subplot(3, n, i + 1 + n)
        plt.imshow(np.clip(img_noisy[i].cpu().numpy().transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n//2:
            ax.set_title('Corrupted images')
        
        ax = plt.subplot(3, n, i + 1 + n + n)
        plt.imshow(np.clip(img_noise[i].cpu().numpy().transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n//2:
            ax.set_title('Reconstructed images')
    plt.subplots_adjust(left=0.1,
            bottom=0.1,
            right=0.7,
            top=0.9,
            wspace=0.3,
            hspace=0.3)
    #plt.show()
    plt.savefig('./new_results/{}/{}/{}.png'.format(model.__class__.__name__, h, title))
    plt.close()

def calculateROCDiffusion(model, test_iterator, i_class, title, categories, time_steps, image_target, chessboards, diff_embed_dim):
    betas = cosine_beta_schedule(time_steps)
    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
    posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
    device = torch.device(next(model.parameters()).device)
    losses_cur = []
    loss_lpips = lpips.LPIPS(net='alex').to(device)
    for i, (x, y) in enumerate(test_iterator):
        n, channels, h, w = x.shape
        img = copy.deepcopy(x)

        #time_steps_schedule = [random.randint(0, time_steps-1)]
        time_steps_schedule = [time_steps-1 for _ in range(n)]
        if image_target:
            img_noise = torch.randn_like(img)
        else:
            img_noise, _ = get_noised_images(img, time_steps_schedule, alphas_cumprod)

        model.eval()
        img_noise = img_noise.to(device)
        img = img.to(device)
        betas = betas.to(device)
        sqrt_recip_alphas = sqrt_recip_alphas.to(device)
        sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod.to(device)
        posterior_variance = posterior_variance.to(device)
        #step = time_steps-1
        #print(step)
        time_steps_inference = 1024 if not image_target else 128
        scale_factor = 1 #time_steps // time_steps_inference
        #pdb.set_trace()
        if chessboards is not None:
            with torch.no_grad():
                img_final = torch.zeros(img_noise.shape).to(device)
                initial_img_noise = copy.deepcopy(img_noise)
                for c in range(len(chessboards)):
                    chess = chessboards[c].unsqueeze(0).repeat(n, 1, 1, 1).to(device)
                    opposite_chess = chessboards[1-c].unsqueeze(0).repeat(n, 1, 1, 1).to(device)
                    img_curr = copy.deepcopy(img).to(device)
                    img_noise = copy.deepcopy(initial_img_noise).to(device)
                    
                    for t in range(1, time_steps, scale_factor)[::-1]:
                        #print(t)
                        schedule = [t for _ in range(n)]
                        embedding = sinusoidal_embedding(torch.Tensor(schedule), diff_embed_dim, time_steps, device).to(device)
                        img_noise = img_curr * chess + img_noise * opposite_chess
                        if image_target:                
                            out = model(img_noise.float(), mask=chess, embedding_diffusion=embedding)
                        else:
                            out = model(img_noise.float(), mask=chess, embedding_diffusion=embedding)
                        if image_target:
                            if t > 1:
                                img_noise, _ = get_noised_images(out, [t-1 for _ in range(n)], alphas_cumprod.to(device))
                            else:
                                img_noise = out
                        else:
                            noise = torch.randn_like(img_noise)
                            img_noise = sqrt_recip_alphas[schedule][:, None, None, None] * (img_noise - betas[schedule][:, None, None, None] * out / sqrt_one_minus_alphas_cumprod[schedule][:, None, None, None])
                            #if t > 1:
                            #    img_noise += torch.sqrt(posterior_variance[schedule])[:, None, None, None] * noise
                    #pdb.set_trace()
                    img_final += img_noise * opposite_chess
                img_noise = img_final  
        else:
            with torch.no_grad():
                for t in range(1, time_steps, scale_factor)[::-1]:
                    #print(t)
                    schedule = [t for _ in range(n)]
                    embedding = sinusoidal_embedding(torch.Tensor(schedule), diff_embed_dim, time_steps, device).to(device)
                    out = model(img_noise.float(), embedding_diffusion=embedding)
                    if image_target:
                        if t > 1:
                            img_noise, _ = get_noised_images(out, [t-1 for _ in range(n)], alphas_cumprod.to(device))
                        else:
                            img_noise = out
                    else:
                        noise = torch.randn_like(img_noise)
                        img_noise = sqrt_recip_alphas[schedule][:, None, None, None] * (img_noise - betas[schedule][:, None, None, None] * out / sqrt_one_minus_alphas_cumprod[schedule][:, None, None, None])
                        #if t > 1:
                        #    img_noise += torch.sqrt(posterior_variance[schedule])[:, None, None, None] * noise
                #pdb.set_trace()
        
        #showImages(img, img_noise, title, i)
        #showSingles(img, img_noise, i_class, i)
        with torch.no_grad():
            #loss = torch.pow((img_noise-x.to(device)), 2).mean((1,2,3)) * 0.35 + (1 - ssim(x.to(device), img_noise, data_range=2.0)) * 0.65
            loss = torch.pow((img_noise-x.to(device)), 2).mean((1,2,3)) #* 0.15 + loss_lpips(x.to(device), img_noise).mean((1,2,3)) * 0.55 + (1 - ssim(x.to(device), img_noise, data_range=2.0)) * 0.3
            #loss = torch.pow((img_noise-x.to(device)), 2).mean((1,2,3)) + loss_lpips(x.to(device), img_noise).mean((1,2,3)) * 0.5
            losses_cur.append(loss.cpu())
            
    losses_cur = np.concatenate(losses_cur)
    print("Loss INFERENCE: ", losses_cur.sum() / losses_cur.shape[0])
    if categories is None:
        labels_cur = np.array([label for label in test_iterator.dataset.targets])
        labels_cur = np.where(labels_cur == i_class, 0, 1)
    else:
        PATH = '{}/DATA/TEST/{}_512_labels.pkl'.format(gv.MVTEC_PATH, categories[i_class])  
        with open(PATH, 'rb') as file:
            labels_cur = np.array(pickle.load(file))
    #print(labels_cur)
           
    fpr, tpr, thresholds = roc_curve(labels_cur, losses_cur)
    roc_auc = auc(fpr, tpr)
    #with open('./results/{}/roc_diffusion_{}.txt'.format(model.__class__.__name__, title), 'a') as f:
    #    f.write('Class {}: roc auc -> {}\n'.format(i_class, roc_auc))

    return fpr, tpr, roc_auc

def sinusoidal_embedding(
    index: torch.Tensor,
    embedding_dim: int,
    num_training_steps: int,
    device: torch.device,
) -> torch.Tensor:
    assert len(index.shape) == 1

    half_dim = embedding_dim // 2
    emb = math.log(num_training_steps) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=device) * -emb)
    emb = index.unsqueeze(1) * emb.unsqueeze(0).to(index.device)
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)

    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1))
    return emb

def cosine_beta_schedule(timesteps, s = 0.008):
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype = torch.float64) / timesteps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)

def get_noised_images(images, step, alphas_comulative_product):
    sqr_cp_alphas = torch.sqrt(alphas_comulative_product[step])
    sqr_one_minus_cp_alphas = torch.sqrt(1-alphas_comulative_product[step])
    eps  = torch.randn_like(images)
    noised_images = sqr_cp_alphas[:, None, None, None] * images + sqr_one_minus_cp_alphas[:, None, None, None] * eps
    return noised_images.float(), eps

def plot_ROC(fpr, tpr, roc_auc, title, i_class, model_name, imsize):
    plt.figure(figsize=(10, 8))

    plt.plot(fpr, tpr, label=f'Class {i_class} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random Guess')

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve for Each Class - DAE')
    plt.legend()
    plt.savefig('./new_results/{}/{}/roc_plot_{}.png'.format(model_name, imsize, title))
    plt.close()

def plot_loss(losses, model_name, title):
    plt.figure()
    plt.plot(range(len(losses)), losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss over Epochs')
    plt.legend()
    plt.savefig('./losses/{}/loss_{}.png'.format(model_name, title))
    plt.close()

def showImages(img, img_noise, title, batch_n):
    img = img * 0.5 + 0.5
    img_noise = img_noise * 0.5 + 0.5
    n = img.shape[0]
    imsize = img.shape[2]
    n_images_per_plot = 10
    n_plot = 0
    index = 0
    
    for i in range(n):
        ax = plt.subplot(2, n_images_per_plot, index + 1)
        plt.imshow(np.clip(img[i].cpu().numpy().transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n_images_per_plot // 2:
            ax.set_title('Original images')
        
        ax = plt.subplot(2, n_images_per_plot, index + 1 + n_images_per_plot)
        plt.imshow(np.clip(img_noise[i].cpu().numpy().transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n_images_per_plot // 2:
            ax.set_title('Reconstructed images')

        if (i+1) % n_images_per_plot == 0:
            #plt.show()
            plt.savefig('./new_qualitatives/{}/{}_{}_{}.png'.format(imsize, title, batch_n, n_plot))
            plt.close()
            n_plot += 1
            index = 0
        else:
            index += 1
    if (i+1) % n_images_per_plot != 0:
        plt.savefig('./new_qualitatives/{}/{}_{}_{}.png'.format(imsize, title, batch_n, n_plot))
        plt.close()

    plt.imshow(np.clip(img[0].cpu().numpy().transpose(1,2,0), a_min=0, a_max=1))
    plt.savefig('./single/{}/{}_original.png'.format(imsize, title))
    plt.close()
    plt.imshow(np.clip(img_noise[0].cpu().numpy().transpose(1,2,0), a_min=0, a_max=1))
    plt.savefig('./single/{}/{}_reconstructed.png'.format(imsize, title))
    plt.close()

def showSingles(img, img_noise, i_class, batch_n):
    #img = img * 0.5 + 0.5
    #img_noise = img_noise * 0.5 + 0.5

    n = img.shape[0]

    for i in range(n):
        ax = plt.subplot(1,1,1)
        plt.imshow(np.clip(img[i].cpu().numpy().transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        plt.savefig('./single/singles/{}_{}_{}_original.png'.format(i_class, i, batch_n))
        plt.close()
        ax = plt.subplot(1,1,1)
        plt.imshow(np.clip(img_noise[i].cpu().numpy().transpose(1,2,0), a_min=0, a_max=1))
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        plt.savefig('./single/singles/{}_{}_{}_reconstructed.png'.format(i_class, i, batch_n))
        plt.close()