
import torch
import torch.nn.functional as F

class OPPInference:
    def __init__(self, model, device, max_target_len=150):
        self.model = model
        self.device = device
        self.max_target_len = max_target_len
        self.SOS_TOKEN = 50
        self.EOS_TOKEN = 51
        self.PAD_TOKEN = 0

    def predict(self, src_tensor):
        """
        src_tensor: (1, 600, 122) のテンソル
        """
        self.model.eval()
        src_tensor = src_tensor.to(self.device)

        # 1. Encoderの処理（1回だけでOK）
        # forwardを分割して呼び出すため、内部の処理を再現します
        with torch.no_grad():
            # Encoder入力の投影と位置エンコーディング
            src = self.model.enc_input_proj(src_tensor) + self.model.pos_encoder[:, :src_tensor.size(1), :]
            memory = self.model.transformer_encoder(src)

            # 2. Decoderで1点ずつ生成
            # 最初の入力は [SOS] だけ
            generated_ids = [self.SOS_TOKEN]

            for i in range(self.max_target_len - 1):
                tgt_tensor = torch.tensor([generated_ids], dtype=torch.long).to(self.device)

                # Decoder用のマスク（未来を見せない）
                tgt_mask = self.generate_square_subsequent_mask(tgt_tensor.size(1)).to(self.device)

                # Decoder処理
                # Embedding + Positional Encoding
                tgt = self.model.dec_input_emb(tgt_tensor) + self.model.pos_decoder[:, :tgt_tensor.size(1), :]
                output = self.model.transformer_decoder(tgt, memory, tgt_mask=tgt_mask)

                # 最後のタイムステップの出力を取得
                logits = self.model.fc_out(output[:, -1, :])

                # 最も確率の高いクラスIDを選択
                next_id = torch.argmax(logits, dim=-1).item()

                # リストに追加
                generated_ids.append(next_id)

                # EOS（終了トークン）が出たら終了
                if next_id == self.EOS_TOKEN:
                    break

        # SOSを除去し、座標部分のみを返す
        return generated_ids[1:]

    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask
