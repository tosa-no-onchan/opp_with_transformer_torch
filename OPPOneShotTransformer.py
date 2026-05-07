
import torch
import torch.nn as nn
import math

class OPPOneShotTransformer(nn.Module):
    def __init__(self, num_hid=200, num_head=2, num_feed_forward=488, 
                 source_maxlen=600, target_maxlen=150, num_layers_enc=4, 
                 num_classes=50):
        super(OPPOneShotTransformer, self).__init__()

        # 1. Encoder (ここは今のモデルと全く同じ構成)
        self.enc_input_proj = nn.Linear(122, num_hid)
        self.pos_encoder = nn.Parameter(torch.zeros(1, source_maxlen, num_hid))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=num_hid, nhead=num_head, dim_feedforward=num_feed_forward,
            dropout=0.2, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers_enc)

        # 2. 一撃出力用の次元変換 (600地点の情報を150地点へ集約)
        # 600 -> 150 にぎゅっと圧縮する
        self.compress_time = nn.Linear(source_maxlen, target_maxlen)

        # 3. 各地点のクラス予測 (150地点それぞれを 53クラスへ)
        self.fc_out = nn.Linear(num_hid, num_classes)

    def forward(self, src):
        # src: (Batch, 600, 122)

        # Encoderで画像全体を理解
        x = self.enc_input_proj(src) + self.pos_encoder
        memory = self.transformer_encoder(x) # (Batch, 600, 200)

        # 時間軸を圧縮 (600 -> 150)
        # (Batch, 200, 600) に入れ替えてから圧縮し、また戻す
        memory = memory.transpose(1, 2)
        memory = self.compress_time(memory)
        memory = memory.transpose(1, 2) # (Batch, 150, 200)

        # 最後に一気に全地点をクラス判定
        output = self.fc_out(memory) # (Batch, 150, 53)
        return output
