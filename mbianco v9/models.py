from TRANSFORMER_CIFAR.Transformer import TransformerAE
from TRANSFORMER_CIFAR.Transformer_classic import TransformerAEClassic
from TRANSFORMER_CIFAR.Transformer_S import TransformerAES
from DAE_CIFAR.DAE_NEW import DAE
from MLP.MLP import MLP
from MLP.UNET import UNet

def getModel(model, enc_embed_dim=64, dec_embed_dim=128, mlp_hidden_dim=192, patch_dim=8, image_size=32, channels=3, diff_embed_dim=64):
    if model == 'dae':
        return DAE(channels_in=channels, channels_out=32, image_size=image_size, diff_embed_dim=diff_embed_dim)
    if model == 'transformerAE':
        return TransformerAE(enc_embed_dim=enc_embed_dim, dec_embed_dim=dec_embed_dim, mlp_hidden_dim=mlp_hidden_dim, patch_dim=patch_dim, image_size=image_size, channels=channels, diffusion_dim=diff_embed_dim)
    if model == 'transformerAE_classic':
        return TransformerAEClassic(enc_embed_dim=enc_embed_dim, dec_embed_dim=dec_embed_dim, mlp_hidden_dim=mlp_hidden_dim, patch_dim=16, image_size=image_size, channels=channels, diffusion_dim=diff_embed_dim)
    if model == 'transformerAE_S':
        return TransformerAES(enc_embed_dim=enc_embed_dim, dec_embed_dim=dec_embed_dim, mlp_hidden_dim=mlp_hidden_dim, patch_dim=16, image_size=image_size, channels=channels, diffusion_dim=diff_embed_dim)
    if model == 'mlp':
        return MLP()
