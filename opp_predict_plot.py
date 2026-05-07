# opp_predict_plot.py

import torch
import cv2
import numpy as np
import os

from OppTransformer import TransformerModel
from OPPDataset import OPPDataset
from OPPInference import OPPInference

def visualize_prediction(model, device, img_path, save_path):
    # 1. 画像の読み込みと前処理
    # コストマップをカラーで読み込む（描画用）
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print("画像が見つかりません")
        return
    
    # モデル入力用にグレースケール化 & 正規化
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = img_gray.shape
    
    # Datasetクラスと同じ前処理 (600, 122)
    src_data = np.zeros((600, 122), dtype=np.float32)
    actual_h = min(h, 122)
    actual_w = min(w, 600)

    # Y軸は、Center 寄せ update by nishi 2026.5.4
    off_h = (122 - actual_h) // 2
    src_data[:actual_w, off_h:actual_h+off_h] = img_gray[:actual_h, :actual_w].T / 255.0
    #src_data[:actual_w, :actual_h] = img_gray[:actual_h, :actual_w].T / 255.0

    print('src_data.shape:',src_data.shape)
    
    # テンソル変換 (Batch=1, Time=600, Feature=122)
    src_tensor = torch.tensor(src_data).unsqueeze(0).to(device)
    # 2. 推論 (OPPInferenceクラスのロジックを使用)
    infer = OPPInference(model, device)
    if False:
      #data_path ="/home/nishi/colcon_ws/src/turtlebot3_navi_my/ml_data/image"
      data_path ="/home/nishi/colcon_ws-jazzy/src/turtlebot3_my/turtlebot3_navi_my/ml_data/image"
      dataset = OPPDataset(data_path)
      # データセットから1件取得してテスト
      src_test, tgt_true = dataset[0]
      predicted_ids = infer.predict(src_test.unsqueeze(0))
      print("正解パス:", tgt_true.tolist())
    else:
        predicted_ids = infer.predict(src_tensor)
    print("予測パス:", predicted_ids)

    # True の時
    #img_path: /home/nishi/colcon_ws-jazzy/src/turtlebot3_my/turtlebot3_navi_my/ml_data/image/1.jpg
    #正解パス: [50, 24, 24, 24, 24, 24, 24, 24, 23, 22, 21, 21, 21, 22, 23, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 23, 22, 21, 21, 21, 22, 51, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    #予測パス:     [24, 24, 24, 24, 24, 24, 24, 23, 22, 21, 21, 21, 22, 23, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 23, 22, 21, 21, 21, 22, 51]
 
    # False の時
    #予測パス:     [24, 24, 24, 24, 24, 24, 24, 23, 22, 21, 21, 21, 22, 23, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 23, 22, 21, 21, 21, 22, 51]

    # 3. 描画
    # y座標のスケールやオフセットがある場合はここで調整してください
    # 今回は ID 0-49 がそのまま y座標(ピクセル) と仮定
    points = []
    for x, y in enumerate(predicted_ids):
        if y == 51: # EOS
            break
        if y == 52: # 障害物IDの場合は描画をスキップするか色を変える  -> -1
            break
        if y == 0: # 障害物IDの場合は描画をスキップするか色を変える
            continue

        #plot_y = int(y) + 36  # センターに合わせる魔法の数字
        #plot_y = int(y) + 35  # センターに合わせる魔法の数字
        # Y軸の 両サイド 12 は、ロボットの半径から、走行不可なので、 走行可能な Y軸の幅は、 122-24 = 98
        # 12 - 110 が、走行出来る、Y 軸の範囲、かつ 画像の height は、2倍されています。
        # 98 を、48 分割したのが、y
        plot_y=12+int(y)*2
        
        # 描画座標 (x, y)
        # 実際の間隔に合わせて x をスケーリングする必要があるかもしれません
        # 例: 600pxに対して150点なら x * 4
        #plot_x = x * (actual_w // len(predicted_ids)) 
        plot_x = (x+1) * int(600/150)
        #points.append((plot_x, int(y)))
        points.append((plot_x, int(plot_y)))

    # 線を描画
    for i in range(len(points) - 1):
        cv2.line(img_bgr, points[i], points[i+1], (0, 0, 255), 2) # 赤色で太さ2

    # 結果を保存
    #cv2.imwrite(save_path, img_bgr)
    #print(f"結果を保存しました: {save_path}")
    cv2.imshow('img_bgr',img_bgr)
    cv2.waitKey(0)

# --- 実行 ---
model = TransformerModel(num_layers_dec=4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#model.load_state_dict(torch.load("output/opp_transformer_best.pth"))
model.load_state_dict(torch.load("output-769/opp_transformer_best.pth"))
model = model.to(device) # SOS, EOS, PADを含めて52クラス

one_shot=False
#data_dir = "/home/nishi/colcon_ws/src/turtlebot3_navi_my/ml_data/image/1.jpg"
data_dir = "/home/nishi/colcon_ws-jazzy/src/turtlebot3_my/turtlebot3_navi_my/ml_data/image/"

if one_shot:
    #test_img = "/home/nishi/colcon_ws/src/turtlebot3_navi_my/ml_data/image/1.jpg"
    test_img = "/home/nishi/colcon_ws-jazzy/src/turtlebot3_my/turtlebot3_navi_my/ml_data/image/1.jpg"
    visualize_prediction(model, device, test_img, "output_result.jpg")

else:
    if True:
        file_names = sorted(
            [f.replace('-l.yaml', '') for f in os.listdir(data_dir) if f.endswith('-l.yaml')],
            key=lambda x: int(x) if x.isdigit() else x
            )
    else:
        file_names = [f for f in os.listdir(data_dir) if f.endswith('.jpg') and not f.endswith('-l.jpg')]

    for name in file_names:
        img_path = os.path.join(data_dir, f"{name}.jpg") 
        #print(img_path)
        visualize_prediction(model, device, img_path, "output_result.jpg")

