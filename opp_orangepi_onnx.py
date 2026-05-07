# opp_orangepi_onnx.py

import onnxruntime as ort
import numpy as np
import cv2
import os

USE_ONE_SHOT=True

class OPPOnnxInference:
    def __init__(self, onnx_path):
        # ONNXモデルの読み込み
        # OrangePi 5などのCPU環境なら CPUExecutionProvider を指定
        self.session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.SOS_TOKEN = 50
        self.EOS_TOKEN = 51
        self.max_target_len = 150

    def predict(self, src_data):
        """
        src_data: (600, 122) の numpy 配列
        """
        # Batch次元を追加して (1, 600, 122) にし、float32に変換
        src = src_data[np.newaxis, :].astype(np.float32)
        # 最初に SOS トークンを入れる
        generated_ids = [self.SOS_TOKEN]
        for i in range(self.max_target_len - 1):
            # 現在のパスを numpy 形式に
            tgt = np.array([generated_ids], dtype=np.int64)
            
            # 推論実行
            # input_names は export 時の名前 ('src', 'tgt')
            print('src.shape:',src.shape)
            print('tgt.shape:',tgt.shape)
            inputs = {
                'src': src,
                'tgt': tgt
            }
            outputs = self.session.run(None, inputs)
            logits = outputs[0] # 出力形状は (1, target_len, 53)
            
            # 最後のタイムステップの予測値を取得
            next_id = np.argmax(logits[0, -1, :])
            generated_ids.append(int(next_id))
            if next_id == self.EOS_TOKEN:
                break
                
        return generated_ids[1:] # SOSを除いて返す

#-------------
# for one shot
#-------------
class OPPOneShotOnnxInference:
    def __init__(self, onnx_path):
        self.session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    def predict(self, src_data):
        """
        src_data: (600, 122) の numpy 配列
        """
        # (1, 600, 122) に変換
        src = src_data[np.newaxis, :].astype(np.float32)
        
        # 推論実行（一撃！）
        inputs = {'src': src}
        outputs = self.session.run(None, inputs)
        logits = outputs[0] # 形状は (1, 150, 53)
        
        # 全地点の最大確率のIDを一気に取得
        predicted_ids = np.argmax(logits[0], axis=-1)
        
        return predicted_ids.tolist()
    

def visualize_prediction(infer:OPPOnnxInference|OPPOneShotOnnxInference, img_path):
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

    #print('src_data.shape:',src_data.shape)
    predicted_ids=infer.predict(src_data)
    print("予測:",predicted_ids)
    # 3. 描画
    # y座標のスケールやオフセットがある場合はここで調整してください
    # 今回は ID 0-49 がそのまま y座標(ピクセル) と仮定
    points = []
    for x, y in enumerate(predicted_ids):
        if y == 51: # EOS
            break
        if y == 52: # 障害物IDの場合は描画をスキップするか色を変える  -> -1
            break
        if y == 49: # 障害物IDの場合は描画をスキップするか色を変える  -> -1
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


# --- 使い方 ---

data_dir="/home/nishi/colcon_ws-jazzy/src/turtlebot3_my/turtlebot3_navi_my/ml_data/image"

one_shot=False

if USE_ONE_SHOT:
    infer = OPPOneShotOnnxInference("opp_oneshot_transformer.onnx")
    if one_shot:
        #test_img = "/home/nishi/colcon_ws/src/turtlebot3_navi_my/ml_data/image/1.jpg"
        test_img = "/home/nishi/colcon_ws-jazzy/src/turtlebot3_my/turtlebot3_navi_my/ml_data/image/1.jpg"
        visualize_prediction(infer, test_img)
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
            visualize_prediction(infer, img_path)

else:
    infer = OPPOnnxInference("opp_transformer.onnx")
    pass

# result = infer.predict(src_data) # src_data は (600, 122)
# print("ONNX予測パス:", result)