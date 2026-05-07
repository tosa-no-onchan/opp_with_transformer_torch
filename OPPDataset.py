
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import yaml
import numpy as np
import os

class OPPDataset(Dataset):
    def __init__(self, data_dir, max_source_len=600, max_target_len=150,use_token=True,sort=False,show_pth=False):
        self.data_dir = data_dir
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len

        self.use_token=use_token
        self.sort=sort
        self.show_pth=show_pth

        if not self.sort:
            # ファイルリストの作成 (n-l.yaml を基準にペアを探す)
            self.file_names = [f.replace('-l.yaml', '') for f in os.listdir(data_dir) if f.endswith('-l.yaml')]
        else:
            self.file_names = sorted(
                [f.replace('-l.yaml', '') for f in os.listdir(data_dir) if f.endswith('-l.yaml')],
                key=lambda x: int(x) if x.isdigit() else x
            )
        if self.use_token:
            self.NOT_ALLOW = 49
            # 特殊トークンの定義
            self.SOS_TOKEN = 50  # Start of Sentence (学習開始)
            self.EOS_TOKEN = 51  # End of Sentence (学習終了)
            self.PAD_TOKEN = 52  # Padding (長さを揃える)
        else:
            self.NOT_ALLOW = 49
            self.PAD_TOKEN = 49   # Padding (長さを揃える)

        #print('self.file_names:',self.file_names)

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        name = self.file_names[idx]

        # 1. 画像 (n-l.jpg) の読み込み
        #img_path = os.path.join(self.data_dir, f"{name}-l.jpg")
        # --- ここを修正：-l を取って生のコストマップを読む ---
        # 学習に使うのは、コースが描かれていない「生の地図」
        img_path = os.path.join(self.data_dir, f"{name}.jpg")
        if self.show_pth:
            print('img_path:',img_path)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = img.astype(np.float32) / 255.0  # 正規化

        # 画像サイズ調整 (H:122, W:可変 -> 600)
        # Keras版に合わせて (Time, Features) の形にする
        src_data = np.zeros((self.max_source_len, 122), dtype=np.float32)

        h, w = img.shape
        # コピーできる最大範囲を計算
        actual_h = min(h, 122)
        actual_w = min(w, self.max_source_len)
        #src_data[:actual_w, :] = img[:, :actual_w].T # (W, H) に転置
        #src_data[:actual_w, :actual_h] = img[:actual_h, :actual_w].T
        # Y軸は、Center 寄せ update by nishi 2026.5.4
        off_h = (122 - actual_h) // 2
        src_data[:actual_w, off_h:actual_h+off_h] = img[:actual_h, :actual_w].T

        # 2. 正解パス (n-l.yaml) の読み込み
        yaml_path = os.path.join(self.data_dir, f"{name}-l.yaml")
        with open(yaml_path, 'r') as f:
            yaml_data = yaml.safe_load(f)

        # --- 修正箇所 ---
        coords_raw = yaml_data['data'] 

        #----
        # --- 修正箇所：-1 を 52 (障害物) に置き換える ---
        if isinstance(coords_raw, str):
            coords = [int(x) for x in coords_raw.split()]
        else:
            coords = coords_raw

        # -1 を 52 に変換し、それ以外の異常値も 0〜49 に収まるようクリップする
        coords = [self.NOT_ALLOW if x == -1 else max(0, min(x, 49)) for x in coords]
        # ---------------------------------------------

        # ターゲット列の作成
        # SOS=50, EOS=51 なので、障害物は 52 を使います
        # ターゲット列の作成 [SOS, y1, y2, ..., EOS, PAD, ...]
        if self.use_token:
            tgt_data = [self.SOS_TOKEN] + coords + [self.EOS_TOKEN]
        else:
            tgt_data = coords
        #----

        if False:
            if isinstance(coords_raw, str):
                # スペースで分割して、それぞれの文字を数値(int)に変換
                coords = [int(x) for x in coords_raw.split()]
            else:
                # すでにリストの場合はそのまま
                coords = coords_raw
            # ----------------
            # ターゲット列の作成 [SOS, y1, y2, ..., EOS, PAD, ...]
            tgt_data = [self.SOS_TOKEN] + coords + [self.EOS_TOKEN]

        # 長さを max_target_len に合わせる (パディング)
        if len(tgt_data) < self.max_target_len:
            tgt_data += [self.PAD_TOKEN] * (self.max_target_len - len(tgt_data))
        else:
            tgt_data = tgt_data[:self.max_target_len]

        return torch.tensor(src_data), torch.tensor(tgt_data, dtype=torch.long)
