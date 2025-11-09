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

  def __init__(self, channels_in: int, channels_out: int, image_size: int, diff_embed_dim: int, layers: int):
    super(Encoder, self).__init__()

    self.layers = layers
    self.convs = nn.ModuleList([])
    exp_in = 0
    exp_out = 0
    for i in range(self.layers):
      ch_in = int(2**exp_in)
      ch_out = int(2**exp_out)
      if i == 0:
        self.convs.append(ConvBlock(channels_in, ch_out * channels_out, image_size // ch_out, diff_embed_dim, kernel_size=3))
      else:
        self.convs.append(ConvBlock(ch_in * channels_out, ch_out * channels_out, image_size // ch_out, diff_embed_dim, kernel_size=3, stride=2))
      exp_in = exp_out
      exp_out += 1
    """
    self.conv1 = ConvBlock(channels_in, channels_out, image_size, diff_embed_dim, kernel_size=3)
    self.conv2 = ConvBlock(channels_out, 2*channels_out, image_size // 2, diff_embed_dim, kernel_size=3, stride=2)
    self.conv3 = ConvBlock(2*channels_out, 4*channels_out, image_size // 4, diff_embed_dim, kernel_size=3, stride=2)
    self.conv4 = ConvBlock(4*channels_out, 8*channels_out, image_size // 8, diff_embed_dim, kernel_size=3, stride=2)
    self.conv5 = ConvBlock(8*channels_out, 16*channels_out, image_size // 16, diff_embed_dim, kernel_size=3, stride=2)
    """

  def forward(self, x: torch.Tensor, embedding_diffusion):
    outs = []

    for i in range(self.layers):
      if i == 0:
        outs.append(self.convs[i](x, embedding_diffusion))
      else:
        outs.append(self.convs[i](outs[i-1], embedding_diffusion))
    """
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
    """

    return outs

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

  def __init__(self, channels_in: int, channels_out: int, image_size: int, diff_embed_dim: int, layers: int):
    super(Decoder, self).__init__()
    
    self.layers = layers
    self.deconvs = nn.ModuleList([])
    exp_in = self.layers - 1
    exp_out = self.layers - 2
    for i in range(self.layers):
      ch_in = int(2**exp_in)
      ch_out = int(2**exp_out)
      if i == self.layers - 1:
        self.deconvs.append(DeConvBlock(channels_out, channels_in, image_size, diff_embed_dim, kernel_size=3))
      else:
        self.deconvs.append(DeConvBlock(ch_in * channels_out, ch_out * channels_out, image_size // ch_out, diff_embed_dim, kernel_size=3, stride=2, output_padding=1))
      exp_in = exp_out
      exp_out -= 1
    """
    self.deconv5 = DeConvBlock(16*channels_out, 8*channels_out, image_size // 8, diff_embed_dim, kernel_size=3, stride=2, output_padding=1)
    self.deconv4 = DeConvBlock(8*channels_out, 4*channels_out, image_size // 4, diff_embed_dim, kernel_size=3, stride=2, output_padding=1)
    self.deconv3 = DeConvBlock(4*channels_out, 2*channels_out, image_size // 2, diff_embed_dim, kernel_size=3, stride=2, output_padding=1)
    self.deconv2 = DeConvBlock(2*channels_out, channels_out, image_size, diff_embed_dim, kernel_size=3, stride=2, output_padding=1)
    self.deconv1 = DeConvBlock(channels_out, channels_in, image_size, diff_embed_dim, kernel_size=3)
    """
    self.act = nn.GELU()

  def forward(self, enc_outs, embedding_diffusion):
    
    for i in range(self.layers):
      if i == 0:
        out = self.deconvs[i](enc_outs[self.layers - 1], embedding_diffusion)
      else:
        out = self.deconvs[i](out + enc_outs[self.layers - i - 1], embedding_diffusion)

    """
    out5 = self.deconv5(x, embedding_diffusion)
    out4 = self.deconv4(out5+c4, embedding_diffusion)
    out3 = self.deconv3(out4+c3, embedding_diffusion)
    out2 = self.deconv2(out3+c2, embedding_diffusion)
    out1 = self.deconv1(out2+c1, embedding_diffusion)
    """

    return out

class DAE(nn.Module):

  def __init__(self, channels_in=3, channels_out=16, image_size=32, diff_embed_dim=64, layers=7):
    super(DAE, self).__init__()
    self.enc = Encoder(channels_in, channels_out, image_size, diff_embed_dim, layers)
    self.dec = Decoder(channels_in, channels_out, image_size, diff_embed_dim, layers)
    self.mlp_emb = nn.Sequential(nn.Linear(diff_embed_dim, diff_embed_dim),
                                  nn.ReLU())

  def forward(self, x: torch.Tensor, mask=None, embedding_diffusion=None):
    if embedding_diffusion is not None:
      embedding_diffusion = self.mlp_emb(embedding_diffusion)
    # encode
    outs_enc = self.enc(x, embedding_diffusion)
    # decode
    predicted = self.dec(outs_enc, embedding_diffusion)  #mi riporto nello spazio originale ricostruendo l'immagine a partire dall'output dell'encoder

    return predicted