import torch
import torch.nn as nn

import numpy as np
import sys

from OppTransformer import TransformerModel

USE_ONE_SHOT=True

def export_onnx(model, save_path="opp_transformer.onnx"):
    model.eval()
    # ダミー入力 (Batch=1, Time=600, Feature=122)
    dummy_src = torch.randn(1, 600, 122).to(DEVICE)
    # Decoder入力 (SOSだけ。形状は推論時の最小単位 [1, 1] など)
    #dummy_tgt = torch.tensor([[50]]).to(DEVICE)
    dummy_tgt = torch.full((1, 1), 50, dtype=torch.long).to(DEVICE) # SOSトークンのみ
    
    # ONNX出力
    # ※Transformerは動的な長さを扱うため、dynamic_axesを指定するのが一般的です
    torch.onnx.export(
        model, 
        (dummy_src, dummy_tgt), 
        save_path,
        input_names=['src', 'tgt'],
        output_names=['output'],
        #dynamic_axes={
        #    'tgt': {1: 'target_len'},
        #    'output': {1: 'target_len'}
        #},
        # ここが重要：srcの長さ(600)とtgtの長さ(可変)を動的に扱う設定
        dynamic_axes={
            'src': {0: 'batch_size'},
            'tgt': {0: 'batch_size', 1: 'target_len'}, 
            'output': {0: 'batch_size', 1: 'target_len'}
        },
        opset_version=14, # Transformerをサポートするバージョン
        do_constant_folding=True

    )
    print(f"ONNXモデルを保存しました: {save_path}")

# --- 設定 ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if USE_ONE_SHOT:
    from OPPOneShotTransformer import OPPOneShotTransformer
    model = OPPOneShotTransformer()
    MODEL_PATH = "output-shot-1000/opp_transformer_best.pth"
    #MODEL_PATH = "output-shot/opp_transformer_best.pth"
    save_path = "opp_oneshot_transformer.onnx"

else:
    from OppTransformer import TransformerModel
    model = TransformerModel(num_layers_dec=4)
    MODEL_PATH = "output-769/opp_transformer_best.pth"
    save_path="opp_transformer.onnx"


model.load_state_dict(torch.load(MODEL_PATH))
model = model.to(DEVICE) # SOS, EOS, PADを含めて52クラス

model.eval()

if USE_ONE_SHOT:
    # ダミー入力の作成 (Batch=1, Time=600, Feature=122)
    # 一撃モデルは画像(src)を入れるだけで結果が出るので、tgtは不要です
    dummy_src = torch.randn(1, 600, 122).to(DEVICE)

    torch.onnx.export(
        model,
        (dummy_src,),             # 引数はsrcのみ
        save_path,
        input_names=['src'],      # 入力名もシンプル
        output_names=['output'],
        # バッチサイズだけを可変にする設定
        dynamic_axes={
            'src': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        },
        opset_version=14,         # 一撃モデルなら11以上で動きますが14を推奨
        do_constant_folding=True
    )

    print(f"一撃モデルのONNX変換が完了しました: {save_path}")

else:
    dummy_src = torch.randn(1, 600, 122).to(DEVICE)
    # ★長さを 2 にしてエクスポートする（重要！）
    dummy_tgt = torch.full((1, 2), 50, dtype=torch.long).to(DEVICE) 

    torch.onnx.export(
        model,
        (dummy_src, dummy_tgt),
        "opp_transformer.onnx",
        input_names=['src', 'tgt'],
        output_names=['output'],
        dynamic_axes={
            'src': {0: 'batch_size'},
            'tgt': {0: 'batch_size', 1: 'target_len'}, # ここで可変であることを明示
            'output': {0: 'batch_size', 1: 'target_len'}
        },
        opset_version=14, # 14以上必須
        do_constant_folding=True
    )
    print("ONNX再出力完了（dummy_tgt長=2）")

sys.exit()






