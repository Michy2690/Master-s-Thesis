import torch
import torch.nn as nn

class ConvBlock(nn.Module):
  def __init__(self, channels_in, channels_out, image_size, diff_embed_dim, kernel_size=3, stride=1, padding=1):
    super(ConvBlock, self).__init__()
    self.image_size = image_size
    self.channels_in = channels_in
    self.conv = nn.Conv2d(channels_in, channels_out, kernel_size, stride, padding)
    self.batchnorm = nn.BatchNorm2d(channels_out)
    self.embed_diffusion = nn.Sequential(
                                nn.Linear(diff_embed_dim, channels_out),
                                nn.ReLU())
    self.act = nn.GELU()

  def forward(self, x, embedding_diffusion):
    if embedding_diffusion is not None:
      N = embedding_diffusion.shape[0]
      embedding_diffusion = self.embed_diffusion(embedding_diffusion).unsqueeze(-1).unsqueeze(-1)
      return self.batchnorm(self.act(self.conv(x))) + embedding_diffusion #self.act(self.batchnorm(self.conv(x) + self.act(embedding_diffusion)))
    else:
      return self.batchnorm(self.act(self.conv(x)))

class Encoder(nn.Module):

  def __init__(self, channels_in: int, channels_out: int, image_size: int, diff_embed_dim: int):
    super(Encoder, self).__init__()
    """
    self.conv1 = ConvBlock(channels_in, channels_out, image_size, diff_embed_dim, kernel_size=3)
    self.conv2 = ConvBlock(channels_out, channels_out, image_size, diff_embed_dim, kernel_size=3, stride=2)
    self.conv3 = ConvBlock(channels_out, channels_out, image_size // 2, diff_embed_dim, kernel_size=3, stride=2)
    self.conv4 = ConvBlock(channels_out, channels_out, image_size // 4, diff_embed_dim, kernel_size=3, stride=2)
    self.conv5 = ConvBlock(channels_out, channels_out, image_size // 8, diff_embed_dim, kernel_size=3, stride=2)
    """
    self.conv1 = ConvBlock(channels_in, channels_out, image_size, diff_embed_dim, kernel_size=3)
    self.conv2 = ConvBlock(channels_out, 2*channels_out, image_size // 2, diff_embed_dim, kernel_size=3, stride=2)
    self.conv3 = ConvBlock(2*channels_out, 4*channels_out, image_size // 4, diff_embed_dim, kernel_size=3, stride=2)
    self.conv4 = ConvBlock(4*channels_out, 8*channels_out, image_size // 8, diff_embed_dim, kernel_size=3, stride=2)
    self.conv5 = ConvBlock(8*channels_out, 16*channels_out, image_size // 16, diff_embed_dim, kernel_size=3, stride=2)
    

  def forward(self, x: torch.Tensor, embedding_diffusion):
    x1 = self.conv1(x, embedding_diffusion)
    #print(x1.shape)
    x2 = self.conv2(x1, embedding_diffusion)
    #print(x2.shape)
    x3 = self.conv3(x2, embedding_diffusion)
    #print(x3.shape)
    x4 = self.conv4(x3, embedding_diffusion)
    #print(x4.shape)
    x5 = self.conv5(x4, embedding_diffusion)
    #print(x5.shape)

    return x1, x2, x3, x4, x5

class DeConvBlock(nn.Module):
  def __init__(self, channels_in, channels_out, image_size, diff_embed_dim, kernel_size=3, stride=1, padding=1, output_padding=0):
    super(DeConvBlock, self).__init__()
    self.image_size = image_size
    self.channels_in = channels_in
    self.deconv = nn.ConvTranspose2d(channels_in, channels_out, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
    self.batchnorm = nn.BatchNorm2d(channels_out)
    self.embed_diffusion = nn.Sequential(
                                nn.Linear(diff_embed_dim, channels_out),
                                nn.ReLU())
    self.act = nn.GELU()

  def forward(self, x, embedding_diffusion):
    if embedding_diffusion is not None:
      N = embedding_diffusion.shape[0]
      embedding_diffusion = self.embed_diffusion(embedding_diffusion).unsqueeze(-1).unsqueeze(-1)
      return self.batchnorm(self.act(self.deconv(x))) + embedding_diffusion
    else:
      return self.batchnorm(self.act(self.deconv(x)))

class Decoder(nn.Module):

  def __init__(self, channels_in: int, channels_out: int, image_size: int, diff_embed_dim: int):
    super(Decoder, self).__init__()
    """
    self.deconv5 = DeConvBlock(channels_out, channels_out, image_size // 16, diff_embed_dim, kernel_size=3, stride=2, output_padding=1)
    self.deconv4 = DeConvBlock(channels_out, channels_out, image_size // 8, diff_embed_dim, kernel_size=3, stride=2, output_padding=1)
    self.deconv3 = DeConvBlock(channels_out, channels_out, image_size // 4, diff_embed_dim, kernel_size=3, stride=2, output_padding=1)
    self.deconv2 = DeConvBlock(channels_out, channels_out, image_size // 2, diff_embed_dim, kernel_size=3, stride=2, output_padding=1)
    self.deconv1 = DeConvBlock(channels_out, channels_in, image_size, diff_embed_dim, kernel_size=3)
    """
    self.deconv5 = DeConvBlock(16*channels_out, 8*channels_out, image_size // 8, diff_embed_dim, kernel_size=3, stride=2, output_padding=1)
    self.deconv4 = DeConvBlock(8*channels_out, 4*channels_out, image_size // 4, diff_embed_dim, kernel_size=3, stride=2, output_padding=1)
    self.deconv3 = DeConvBlock(4*channels_out, 2*channels_out, image_size // 2, diff_embed_dim, kernel_size=3, stride=2, output_padding=1)
    self.deconv2 = DeConvBlock(2*channels_out, channels_out, image_size, diff_embed_dim, kernel_size=3, stride=2, output_padding=1)
    self.deconv1 = DeConvBlock(channels_out, channels_in, image_size, diff_embed_dim, kernel_size=3)
    
    self.act = nn.GELU()

  def forward(self, x: torch.Tensor, c1, c2, c3, c4, embedding_diffusion):
    """out5 = self.deconv5(self.act(x), embedding_diffusion)
    out4 = self.deconv4(self.act(out5+c4), embedding_diffusion)
    out3 = self.deconv3(self.act(out4+c3), embedding_diffusion)
    out2 = self.deconv2(self.act(out3+c2), embedding_diffusion)
    out1 = self.deconv1(self.act(out2+c1), embedding_diffusion)"""

    out5 = self.deconv5(x, embedding_diffusion)
    out4 = self.deconv4(out5+c4, embedding_diffusion)
    out3 = self.deconv3(out4+c3, embedding_diffusion)
    out2 = self.deconv2(out3+c2, embedding_diffusion)
    out1 = self.deconv1(out2+c1, embedding_diffusion)

    return out1

class DAE(nn.Module):

  def __init__(self, channels_in=3, channels_out=16, image_size=32, diff_embed_dim=64):
    super(DAE, self).__init__()
    self.enc = Encoder(channels_in, channels_out, image_size, diff_embed_dim)
    self.dec = Decoder(channels_in, channels_out, image_size, diff_embed_dim)
    self.mlp_emb = nn.Sequential(nn.Linear(diff_embed_dim, diff_embed_dim),
                                  nn.ReLU())

  def forward(self, x: torch.Tensor, mask=None, embedding_diffusion=None):
    if embedding_diffusion is not None:
      embedding_diffusion = self.mlp_emb(embedding_diffusion)
    # encode
    x1, x2, x3, x4, out_enc = self.enc(x, embedding_diffusion)
    # decode
    predicted = self.dec(out_enc, x1, x2, x3, x4, embedding_diffusion)  #mi riporto nello spazio originale ricostruendo l'immagine a partire dall'output dell'encoder

    return predicted