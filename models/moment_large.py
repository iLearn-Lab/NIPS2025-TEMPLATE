import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
import numpy as np
from momentfm import MOMENTPipeline

class Model(nn.Module):
    """
    Paper link: https://arxiv.org/abs/2310.06625
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.enc_in = configs.enc_in
        
        self.pred_len  = configs.pred_len
        # Embedding
        if self.task_name == 'classification':
            self.num_class = configs.num_class
            self.model = MOMENTPipeline.from_pretrained(
    "model_weight/models--AutonLab--MOMENT-1-large", 
    model_kwargs={
        'task_name': 'classification',
        'n_channels':  self.enc_in,
        'num_class': configs.num_class,
        'freeze_encoder': False, # Freeze the patch embedding layer
        'freeze_embedder': False, # Freeze the transformer encoder
        'freeze_head': False, # The linear forecasting head must be trained
    }, # We are loading the model in `classification` mode
    # local_files_only=True,  # Whether or not to only look at local files (i.e., do not try to download the model).
)
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.model = MOMENTPipeline.from_pretrained(
    "model_weight/models--AutonLab--MOMENT-1-large", 
    model_kwargs={
        'task_name': 'forecasting',
        "forecast_horizon": self.pred_len,
        'freeze_encoder': True, # Freeze the patch embedding layer
        'freeze_embedder': True, # Freeze the transformer encoder
        'freeze_head': False, # The linear forecasting head must be trained
    }, # We are loading the model in `classification` mode
    # local_files_only=True,  # Whether or not to only look at local files (i.e., do not try to download the model).
)
        if self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            self.model = MOMENTPipeline.from_pretrained(
    "model_weight/models--AutonLab--MOMENT-1-large", 
    model_kwargs={
        'task_name': 'reconstruction',
        'freeze_encoder': False, # Freeze the patch embedding layer
        'freeze_embedder': False, # Freeze the transformer encoder
        'freeze_head': False, # The linear forecasting head must be trained
    }, # We are loading the model in `classification` mode
    # local_files_only=True,  # Whether or not to only look at local files (i.e., do not try to download the model).
)
        if self.task_name == 'anomaly_detection':
            self.head = PretrainHead()
        if self.task_name == 'short_term_forecast':
            self.embedding = nn.Linear(self.seq_len,512)
        self.model.init()

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'classification':
            x_enc = x_enc.permute(0,2,1)
            output = self.model(x_enc)
            output = output.logits
        if self.task_name == 'long_term_forecast':
            x_enc = x_enc.permute(0,2,1)
            output = self.model(x_enc)
            output = output.forecast.permute(0,2,1)
        if self.task_name =='short_term_forecast':
            x_enc = x_enc.permute(0,2,1)
            x_enc = self.embedding(x_enc)
            output = self.model(x_enc)
            output = output.forecast.permute(0,2,1)     
        if self.task_name == 'imputation' :
            x_enc = x_enc.permute(0,2,1)
            output = self.model(x_enc)
            output = output.reconstruction.permute(0,2,1)   
        if self.task_name == 'anomaly_detection' :
            x_enc = x_enc.permute(0,2,1)
            output = self.model(x_enc)
            output = output.illegal_output
            output = self.head(output)[:,:,:self.seq_len].permute(0,2,1)   
            
        return output
class PretrainHead(nn.Module):
    def __init__(
        self,
        d_model: int = 1024,
        patch_len: int = 9,
        head_dropout: float = 0.1,
        orth_gain: float = 1.41,
    ):
        super().__init__()
        self.dropout = nn.Dropout(head_dropout)
        self.linear = nn.Linear(d_model, patch_len)

        if orth_gain is not None:
            torch.nn.init.orthogonal_(self.linear.weight, gain=orth_gain)
            self.linear.bias.data.zero_()

    def forward(self, x):
        x = self.linear(self.dropout(x))
        x = x.flatten(start_dim=2, end_dim=3)
        return x
    
class ForecastingHead(nn.Module):
    def __init__(
        self, head_nf: int = 4096, forecast_horizon: int = 96, head_dropout: int = 0.1
    ):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.dropout = nn.Dropout(head_dropout)
        self.linear = nn.Linear(head_nf, forecast_horizon)

    def forward(self, x, input_mask: torch.Tensor = None):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x).unsqueeze(-1)
        
        return x