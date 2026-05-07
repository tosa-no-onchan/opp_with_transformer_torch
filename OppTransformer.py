
import torch
import torch.nn as nn
import math

class TransformerModel(nn.Module):
    def __init__(self, num_hid=200, num_head=2, num_feed_forward=488, 
                 source_maxlen=600, target_maxlen=150, num_layers_enc=4, 
                 num_layers_dec=2, num_classes=53):
        super(TransformerModel, self).__init__()

        self.num_hid = num_hid
        # --- Dropout の値を 0.2 に設定 ---
        dropout_rate = 0.2 

        # 1. 入力層 (SpeechFeatureEmbedding / TokenEmbedding の代わり)
        # 122次(入力)から num_hid(モデル次元)へ変換
        self.enc_input_proj = nn.Linear(122, num_hid) 
        self.dec_input_emb = nn.Embedding(num_classes, num_hid)

        # 2. 位置エンコーディング (Positional Encoding)
        self.pos_encoder = nn.Parameter(torch.zeros(1, source_maxlen, num_hid))
        self.pos_decoder = nn.Parameter(torch.zeros(1, target_maxlen, num_hid))

        # 3. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=num_hid, 
            nhead=num_head, 
            dim_feedforward=num_feed_forward,
            dropout=dropout_rate,  # ← ここ！
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers_enc)

        # 4. Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=num_hid, 
            nhead=num_head, 
            dim_feedforward=num_feed_forward,
            dropout=dropout_rate,  # ← ここ！
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers_dec)

        # その他、Embedding などの Dropout があればそこも 0.2 に
        self.dropout = nn.Dropout(dropout_rate) 
        # 5. 出力層
        self.fc_out = nn.Linear(num_hid, num_classes)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        # src: (batch, seq_len, 122)
        # tgt: (batch, target_len)
        # Encoder 処理
        src = self.enc_input_proj(src) + self.pos_encoder[:, :src.size(1), :]
        memory = self.transformer_encoder(src, src_key_padding_mask=src_mask)

        # Decoder 処理
        tgt = self.dec_input_emb(tgt) + self.pos_decoder[:, :tgt.size(1), :]
        # 推論時は tgt_mask (Look-ahead mask) が必要
        output = self.transformer_decoder(tgt, memory, tgt_mask=tgt_mask)

        return self.fc_out(output)
