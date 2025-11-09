import torch.nn.functional as F
from torch import nn
import torch
import numpy as np
import math
import pdb

def modulate(x, shift, scale):
  return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class MSA(nn.Module):
  def __init__(self, input_dim, output_dim, num_heads):
    '''
    input_dim: Dimension of input token embeddings
    embed_dim: Dimension of internal key, query, and value embeddings
    num_heads: Number of self-attention heads
    '''

    super().__init__()

    self.input_dim = input_dim
    self.embed_dim = output_dim
    self.num_heads = num_heads

    self.K_embed = nn.Linear(input_dim, output_dim, bias=False)
    self.Q_embed = nn.Linear(input_dim, output_dim, bias=False)
    self.V_embed = nn.Linear(input_dim, output_dim, bias=False)
    self.out_embed = nn.Linear(output_dim, output_dim, bias=False)

  def forward(self, x):
    '''
    x: input of shape (batch_size, max_length, input_dim)
    return: output of shape (batch_size, max_length, embed_dim)
    '''

    batch_size, max_length, given_input_dim = x.shape #64, 65, 384
    assert given_input_dim == self.input_dim
    assert self.embed_dim % self.num_heads == 0

    # You shouldn't need to initialize any new modules. Everything you need is
    # already in __init__

    # HINT: If you're stuck on how to handle multiple heads without for loops, try to
    # reshape matrix such that the batch_size is num_heads * batch_size
    # e.g. if you have two heads, you'd be doing self-attention twice per instance
    # in the batch, so you essentially have batch_size * 2

    # this implementation projects KQV before splitting into multiple heads
    # but you can also split into multiple heads first

    # compute K, Q, V
    K = self.K_embed(x) # (batch_size, max_length, embed_dim)
    # TODO: Compute Q
    Q = self.Q_embed(x)
    # TODO: Compute V
    V = self.V_embed(x)

    # TODO: split each KQV into heads, by reshaping each into (batch_size, max_length, self.num_heads, indiv_dim)
    indiv_dim = self.embed_dim // self.num_heads
    K = K.reshape((batch_size, max_length, self.num_heads, indiv_dim)) # TODO
    Q = Q.reshape((batch_size, max_length, self.num_heads, indiv_dim)) # TODO
    V = V.reshape((batch_size, max_length, self.num_heads, indiv_dim)) # TODO

    K = K.permute(0, 2, 1, 3) # (batch_size, num_heads, max_length, embed_dim / num_heads)
    Q = Q.permute(0, 2, 1, 3)
    V = V.permute(0, 2, 1, 3)

    K = K.reshape(batch_size * self.num_heads, max_length, indiv_dim)
    Q = Q.reshape(batch_size * self.num_heads, max_length, indiv_dim)
    V = V.reshape(batch_size * self.num_heads, max_length, indiv_dim)

    # transpose and batch matrix multiply
    K_T = K.permute(0, 2, 1) # This is our K transposed so we can do a simple batched matrix multiplication (see torch.bmm for more details and the quick solution)
    QK = torch.matmul(Q, K_T) # TODO: Compute the weights before dividing by square root of d (batch_size * num_heads, max_length, max_length)

    # calculate weights by dividing everything by the square root of d (self.embed_dim)
    weights = QK / math.sqrt(self.embed_dim) # TODO
    weights = F.softmax(weights, dim=2) # TODO Take the softmax over the last dimension (see torch.functional.Softmax) (batch_size * num_heads, max_length, max_length)

    w_V = torch.bmm(weights, V) # weights is (batch_size * num_heads, max_length, max_length) and V is (batch_size * self.num_heads, max_length, indiv_dim), so we want the matrix product of weights @ V

    # rejoin heads
    w_V = w_V.reshape(batch_size, self.num_heads, max_length, indiv_dim)
    w_V = w_V.permute(0, 2, 1, 3) # (batch_size, max_length, num_heads, embed_dim / num_heads)
    w_V = w_V.reshape(batch_size, max_length, self.embed_dim)

    out = self.out_embed(w_V)

    return out, weights
  
class ViTLayer(nn.Module):
    def __init__(self, num_heads, input_dim, embed_dim, mlp_hidden_dim, diff_embed_dim, dropout=0.1):
        '''
        num_heads: Number of heads for multi-head self-attention
        embed_dim: Dimension of internal key, query, and value embeddings
        mlp_hidden_dim: Hidden dimension of the linear layer
        dropout: Dropout rate
        '''

        super().__init__()

        self.input_dim = input_dim
        self.msa = MSA(input_dim, embed_dim, num_heads)

        self.layernorm1 = nn.LayerNorm(embed_dim)
        self.w_o_dropout = nn.Dropout(dropout)
        self.layernorm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(nn.Linear(embed_dim, mlp_hidden_dim),
                                nn.GELU(),
                                nn.Dropout(dropout),
                                nn.Linear(mlp_hidden_dim, embed_dim),
                                nn.Dropout(dropout))
        self.mlp_emb = nn.Sequential(nn.Linear(diff_embed_dim, 6*embed_dim),
                                     nn.ReLU())

    def forward(self, x, embedding=None):
        '''
        x: input embeddings (batch_size, max_length, input_dim)
        return: output embeddings (batch_size, max_length, embed_dim)
        '''
        if embedding is not None:
          embedding = self.mlp_emb(embedding)
          shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = embedding.chunk(6, dim=1)
          out, weights = self.msa(modulate(self.layernorm1(x), shift_msa, scale_msa))
          out = x + gate_msa.unsqueeze(1) * out
          out = out + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.layernorm2(out), shift_mlp, scale_mlp))
          return out, weights
        else:
          # TODO: Fill in the code for the forward pass below
          # You shouldn't need to initialize any more modules, everything you need is already
          # in __init__
          # A forward function consists of:
          # 1) LayerNorm of x
          out = self.layernorm1(x)
          # 2) Self-Attention on output of 1)
          out, weights = self.msa(out)
          # 3) Dropout
          out = self.w_o_dropout(out)
          # 4) Residual w/ original x
          out_residual = out + x
          # 5) LayerNorm
          out = self.layernorm2(out_residual)
          # 6) MLP
          out = self.mlp(out)
          # 7) Residual
          return out + out_residual, weights

class ViTEncoder(nn.Module):
  def __init__(self, patch_dim, image_dim, channels, num_layers, num_heads, embed_dim, mlp_hidden_dim, dropout):
    '''
    patch_dim: patch length and width to split image by
    image_dim: image length and width
    num_layers: number of layers in network
    num_heads: number of heads for multi-head attention
    embed_dim: dimension to project images patches to and dimension to use for position embeddings
    mlp_hidden_dim: hidden dimension of linear layer
    num_classes: number of classes to classify in data
    dropout: dropout rate
    '''

    super().__init__()
    self.num_layers = num_layers
    self.patch_dim = patch_dim
    self.image_dim = image_dim
    self.ch = channels
    self.input_dim = self.patch_dim * self.patch_dim * self.ch
    self.num_heads = num_heads

    self.patch_embedding = nn.Linear(self.input_dim, embed_dim)
    position_embedding_enc_mask = nn.Parameter(torch.zeros(1, (image_dim // patch_dim) ** 2 // 2, embed_dim))
    position_embedding_enc = nn.Parameter(torch.zeros(1, (image_dim // patch_dim) ** 2, embed_dim))
    self.register_parameter("position_embedding_enc_mask", position_embedding_enc_mask)
    self.register_parameter("position_embedding_enc", position_embedding_enc)
    self.embedding_dropout = nn.Dropout(dropout)

    self.encoder_layers = nn.ModuleList([])
    for i in range(num_layers):
      self.encoder_layers.append(ViTLayer(num_heads, embed_dim, embed_dim, mlp_hidden_dim, self.input_dim, dropout))

    self.layernorm = nn.LayerNorm(embed_dim)

    n_rows = self.image_dim // self.patch_dim
    n_visible_patches = self.image_dim // (self.patch_dim * 2)

    self.i_mask1 = self.i_mask2 = [i for i in range(n_rows) for _ in range(n_visible_patches)]
    odd_indexes = [i for i in range(1, n_rows, 2)]
    even_indexes = [i for i in range(0, n_rows, 2)]
    self.j_mask1 = [k for i in [odd_indexes+even_indexes for _ in range(n_rows // 2)] for k in i]
    self.j_mask2 = [k for i in [even_indexes+odd_indexes for _ in range(n_rows // 2)] for k in i]

    #print(self.i_mask1)
    #print(self.j_mask1)
    #print(self.i_mask2)
    #print(self.j_mask2)
    """
    self.i_mask1 = [0,0,1,1,2,2,3,3] #first tile is black
    self.j_mask1 = [1,3,0,2,1,3,0,2]
    self.i_mask2 = [0,0,1,1,2,2,3,3] #first tile is visible
    self.j_mask2 = [0,2,1,3,0,2,1,3]
    """

  def forward(self, images, mask=None, embedding_diffusion=None):
    
    h = w = self.image_dim // self.patch_dim
    N = images.size(0)
    #pdb.set_trace()
    images = images.reshape(N, self.ch, h, self.patch_dim, w, self.patch_dim)

    images = torch.einsum("nchpwq -> nhwpqc", images)

    if mask is not None:
      visible_patches = torch.zeros((N, h*w//2, self.patch_dim, self.patch_dim, self.ch), device=images.device)
      for i in range(N):
        if mask[i, 0, 0, 0] == 0: #mask1
          visible_patches[i] = images[i, self.i_mask1, self.j_mask1, :, :, :]
        else: #mask2
          visible_patches[i] = images[i, self.i_mask2, self.j_mask2, :, :, :]
      patches = visible_patches.reshape(N, visible_patches.shape[1], self.input_dim)
    else:
      patches = images.reshape(N, h * w, self.input_dim) # (batch, num_patches_per_image, patch_size_unrolled)

    """
    #new
    visible_patches = images[:, self.i, self.j, :, :, :] #(batch_size, npatches, patch_dim, patch_dim, channels)
    #print(visible_patches.shape)
    patches = visible_patches.reshape(N, visible_patches.shape[1], self.input_dim)
    #new
    """

    #patches = images.reshape(N, h * w, self.input_dim) # (batch, num_patches_per_image, patch_size_unrolled)
    #print(patches.shape)

    #if embedding_diffusion is not None:
      #patches += embedding_diffusion.unsqueeze(1)

    patch_embeddings = self.patch_embedding(patches) # TODO: Pass through our patch embedding layer
    #print("PATCH, ", patch_embeddings.shape)
    if mask is not None:
      out = patch_embeddings + torch.tile(self.position_embedding_enc_mask, (N, 1, 1)) # We add positional embeddings to our tokens (not concatenated)
    else:
      out = patch_embeddings + torch.tile(self.position_embedding_enc, (N, 1, 1)) # We add positional embeddings to our tokens (not concatenated)
    
    #out = self.embedding_dropout(out) # TODO: Pass through our embedding dropout layer

    # TODO: Pass through each one of our encoder layers

    #if mask is not None and embedding_diffusion is not None:
      #embedding_diffusion = None

    att_weights = []
    for i, enc in enumerate(self.encoder_layers):
      out, weights = enc(out, embedding_diffusion)
      #att_weights.append(weights)

    #print(out.shape)
    # Pop off and read our classification token we added, see what the value is
    
    return out, att_weights
  
class ViTDecoder(nn.Module):
  def __init__(self, patch_dim, image_dim, channels, num_layers, num_heads, enc_embed_dim, dec_embed_dim, mlp_hidden_dim, dropout):
    '''
    patch_dim: patch length and width to split image by
    image_dim: image length and width
    num_layers: number of layers in network
    num_heads: number of heads for multi-head attention
    embed_dim: dimension to project images patches to and dimension to use for position embeddings
    mlp_hidden_dim: hidden dimension of linear layer
    num_classes: number of classes to classify in data
    dropout: dropout rate
    '''

    super().__init__()
    self.num_layers = num_layers
    self.patch_dim = patch_dim
    self.image_dim = image_dim
    self.ch = channels
    self.input_dim = self.patch_dim * self.patch_dim * self.ch
    self.num_heads = num_heads
    self.embed_dim = dec_embed_dim

    self.patch_embedding = nn.Linear(enc_embed_dim, self.embed_dim)
    position_embedding = nn.Parameter(torch.zeros(1, (image_dim // patch_dim) ** 2, self.embed_dim))
    self.register_parameter("position_embedding", position_embedding)
    self.embedding_dropout = nn.Dropout(dropout)

    self.decoder_layers = nn.ModuleList([])
    for i in range(num_layers):
      self.decoder_layers.append(ViTLayer(num_heads, self.embed_dim, self.embed_dim, mlp_hidden_dim, self.input_dim, dropout))

    self.decoder_pred = nn.Linear(self.embed_dim, self.input_dim) #from embed dim to patch dim
    self.layernorm = nn.LayerNorm(self.embed_dim)

    n_rows = self.image_dim // self.patch_dim
    n_visible_patches = self.image_dim // (self.patch_dim * 2)

    odd_indexes = [i for i in range(1, n_rows**2, 2)]
    even_indexes = [i for i in range(0, n_rows**2, 2)]
    
    self.visible_positions_1 = []
    self.visible_positions_2 = []
    even = True
    for i in range(0, len(odd_indexes), n_visible_patches):
      if even:
        self.visible_positions_1.extend(odd_indexes[i: i+n_visible_patches])
        self.visible_positions_2.extend(even_indexes[i: i+n_visible_patches])
      else:
        self.visible_positions_1.extend(even_indexes[i: i+n_visible_patches])
        self.visible_positions_2.extend(odd_indexes[i: i+n_visible_patches])
      even = not even

    #print(self.visible_positions_1)
    #print(self.visible_positions_2)

    """
    self.visible_positions_1 = [1,3,4,6,9,11,12,14] #first tile is black
    self.visible_positions_2 = [0,2,5,7,8,10,13,15] #first tile is visible
    """
    #self.embed_diff = nn.Linear(self.input_dim, enc_embed_dim)

  def forward(self, x, mask=None, embedding_diffusion=None):
    h = w = self.image_dim // self.patch_dim
    N = x.size(0)
    #embed_dim = x.size(2)
    #(N, 16, 256)
    #pdb.set_trace()
    #if embedding_diffusion is not None:
      #x += self.embed_diff(embedding_diffusion).unsqueeze(1)

    x = self.patch_embedding(x)

    v = torch.zeros((N, h*w, self.embed_dim), device=x.device)
    if mask is not None:
      for i in range(N):
        if mask[i, 0, 0, 0] == 0: #mask1
          v[i, self.visible_positions_1, :] = x[i]
        else: #mask2
          v[i, self.visible_positions_2, :] = x[i]
    else:
      v = x

    """
    #new
    v = torch.zeros((N, h*w, embed_dim), device=x.device)
    v[:, self.visible_positions, :] = x
    #print(v.shape)
    #new
    """

    v = v + torch.tile(self.position_embedding, (N, 1, 1))
    #v = self.embedding_dropout(v)

    # TODO: Pass through each one of our encoder layers
    att_weights = []
    for i, dec in enumerate(self.decoder_layers):
      v, weights = dec(v, embedding_diffusion)
      #att_weights.append(weights)

    v = self.decoder_pred(v)
    #print("X, ",x.shape)
    v = v.reshape(N, h, w, self.patch_dim, self.patch_dim, self.ch)
    v = torch.einsum("nhwpqc -> nchpwq", v)
    v = v.reshape(N, self.ch, self.image_dim, self.image_dim)
    
    #print("FIN, ",x.shape)
    
    return v, att_weights

class TransformerAE(nn.Module):
  def __init__(self, enc_embed_dim=64, dec_embed_dim=128, mlp_hidden_dim=192, patch_dim=8, image_size=32, channels=3, diffusion_dim=64):
    '''
    patch_dim: patch length and width to split image by
    image_dim: image length and width
    num_layers: number of layers in network
    num_heads: number of heads for multi-head attention
    embed_dim: dimension to project images patches to and dimension to use for position embeddings
    mlp_hidden_dim: hidden dimension of linear layer
    num_classes: number of classes to classify in data
    dropout: dropout rate
    '''

    super().__init__()
    self.input_dim = patch_dim * patch_dim * channels
    self.mlp_embedding = nn.Sequential(
      nn.Linear(diffusion_dim, self.input_dim),
      nn.ReLU(),
      #nn.Linear(128, 128),
      #nn.ReLU(),
      nn.Linear(self.input_dim, self.input_dim)
    )
    mlp_ratio = 3
    mlp_enc_dim = enc_embed_dim * mlp_ratio
    mlp_dec_dim = dec_embed_dim * mlp_ratio
    self.enc = ViTEncoder(patch_dim=patch_dim, image_dim=image_size, channels=channels, num_layers=12, num_heads=16, 
                          embed_dim=enc_embed_dim, mlp_hidden_dim=mlp_enc_dim, dropout=0.1)
    self.dec = ViTDecoder(patch_dim=patch_dim, image_dim=image_size, channels=channels, num_layers=10, num_heads=16,
                          enc_embed_dim=enc_embed_dim, dec_embed_dim=dec_embed_dim, mlp_hidden_dim=mlp_dec_dim, dropout=0.1)
    #TRANSFORMER CON DIMENSIONI INVERTITE
    #self.enc = ViTEncoder(patch_dim=patch_dim, image_dim=image_size, channels=channels, num_layers=8, num_heads=8, 
    #                      embed_dim=enc_embed_dim, mlp_hidden_dim=mlp_enc_dim, dropout=0.1)
    #self.dec = ViTDecoder(patch_dim=patch_dim, image_dim=image_size, channels=channels, num_layers=16, num_heads=16,
    #                      enc_embed_dim=enc_embed_dim, dec_embed_dim=dec_embed_dim, mlp_hidden_dim=mlp_dec_dim, dropout=0.1)

  def forward(self, x, mask=None, embedding_diffusion=None):
    if embedding_diffusion is not None:
      embedding_diffusion = self.mlp_embedding(embedding_diffusion)
    out, _ = self.enc(x, mask, embedding_diffusion)
    out, _ = self.dec(out, mask, embedding_diffusion)
    return out