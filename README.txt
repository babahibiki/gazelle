# サーバー・クライアント方式
python gazelle_server_general.py
python gazelle_client.py --mode image --input sample.jpeg

# スタンドアロン実行（Local）
python gazelle_local.py --mode image --input sample.jpeg


【使い方（共通）】
静止画像: python [script.py] --mode image --input sample.jpeg
GIFアニメ: python [script.py] --mode gif --input sample.gif
動画(.mp4): python [script.py] --mode video --input sample.mp4
リアルタイムカメラ: python [script.py] --mode camera --fps 5

※ [script.py] は `gazelle_client.py` または `gazelle_local.py` に置き換えてください。

【サーバー連携（推奨）】
1. サーバー起動: `python gazelle_server_general.py`
2. クライアント実行: `python gazelle_client.py [オプション]`
   - 通信環境があれば推論処理を分散できます。

【ローカル実行】
1. スタンドアロン実行: `python gazelle_local.py [オプション]`
   - サーバーを立てずに1つのスクリプトで完結します。

【オプション】
--fps: カメラモードのFPS (デフォルト: 5、低スペックPCは3-5を推奨)
--video_stride: 動画モードで何フレームごとに推論するか (デフォルト: 1=全フレーム)
--select_bbox: バウンディングボックス選択モード（対話的に指定可能）

【ヒント】
- 赤いヒートマップが視線の推定位置を示しています
- 人物が複数いる場合は、バウンディングボックスを指定してください
- カメラモードでは 'q' キーで終了します
- 動画/カメラモードには OpenCV が必要です（例: `pip install opencv-python`）
- `gazelle_local.py` の画像/ビデオでの `bbox` 選択には `matplotlib` が必要です（例: `pip install matplotlib`）


# 実行例（Local / スタンドアロン）
# クライアント（動画 + ヒートマップ可視化）
python gazelle_local.py --mode video --input video.mp4 --select_bbox
# クライアント（カメラ）
python gazelle_local.py --mode camera --select_bbox
# クライアント（画像）
python gazelle_local.py --mode image --input image.jpg --select_bbox