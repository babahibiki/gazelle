conda activate gazelle
python gazelle_client.py --mode image --input sample.jpeg


【使い方】
静止画像: python gazelle_client.py --mode image --input sample.jpeg
GIFアニメ: python gazelle_client.py --mode gif --input sample.gif
動画(.mp4): python gazelle_client.py --mode video --input sample.mp4
リアルタイムカメラ: python gazelle_client.py --mode camera --fps 5

【オプション】
--fps: カメラモードのFPS (デフォルト: 5、低スペックPCは3-5を推奨)
--video_stride: 動画モードで何フレームごとに推論するか (デフォルト: 1=全フレーム)
--select_bbox: バウンディングボックス選択モード

【ヒント】
- 赤いヒートマップが視線の推定位置を示しています"
- 人物が複数いる場合は、バウンディングボックスを指定してください"
- カメラモードでは 'q' キーで終了します"
- 動画/カメラモードには OpenCV が必要です（例: `pip install opencv-python`）"


# サーバー起動
python gazelle_server_general.py
# クライアント（動画 + ヒートマップ可視化）
python gazelle_client.py --mode video --input video.mp4 --select_bbox --viz
# クライアント（カメラ）
python gazelle_client.py --mode camera --select_bbox --viz
# クライアント（画像）
python gazelle_client.py --mode image --input image.jpg --viz