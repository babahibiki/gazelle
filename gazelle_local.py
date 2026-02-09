"""
Gazelleを使った視線推定デモスクリプト
"""
import argparse

import torch
from PIL import Image
from pathlib import Path

# Gazelle本体（model/可視化）
from gazelle.model import get_gazelle_model
from gazelle.utils import visualize_heatmap


def infer_single_image(image, model, transform, device, bbox=None):
    """単一画像の推論を行い、(heatmap, inout_prob) を返す"""
    # 入力データの準備
    input_data = {
        "images": transform(image).unsqueeze(dim=0).to(device),
        "bboxes": [[bbox]]
    }

    # 推論の実行
    with torch.no_grad():
        output = model(input_data)

    # 結果の取得
    predicted_heatmap = output["heatmap"][0][0]
    predicted_inout = output["inout"][0][0]

    return predicted_heatmap, predicted_inout.item()


def heatmap_argmax_xy(heatmap):
    """
    ヒートマップ(2D)の argmax を (x_norm, y_norm) で返す。
    - x_norm, y_norm は 0〜1（ヒートマップ座標系）
    """
    if isinstance(heatmap, torch.Tensor):
        hm = heatmap.detach().float().cpu()
        flat_idx = int(hm.flatten().argmax().item())
        h, w = int(hm.shape[0]), int(hm.shape[1])
    else:
        # numpy 等も許容
        import numpy as np
        hm = np.asarray(heatmap)
        flat_idx = int(hm.reshape(-1).argmax())
        h, w = int(hm.shape[0]), int(hm.shape[1])
    y, x = divmod(flat_idx, w)
    x_norm = x / float(max(w - 1, 1))
    y_norm = y / float(max(h - 1, 1))
    return x_norm, y_norm


def process_single_image(image, model, transform, device, bbox=None):
    """単一画像を処理する関数（可視化込み）"""
    predicted_heatmap, inout_prob = infer_single_image(
        image, model, transform, device, bbox
    )
    # 結果の可視化
    viz = visualize_heatmap(
        image,
        predicted_heatmap,
        bbox=bbox,
    )

    return viz, inout_prob


def interactive_select_bbox(pil_image):
    """
    画像上で対話的に head bbox を選択して、正規化座標 (xmin,ymin,xmax,ymax) を返す。

    - 左上→右下の順で2点クリック
    - 返り値は 0〜1 の正規化座標
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
    except ImportError:
        print("エラー: bbox選択に matplotlib が必要です。")
        print("対処: `pip install matplotlib` を実行してください。")
        return None

    width, height = pil_image.size
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(pil_image)
    ax.set_title(
        "対象人物の頭(顔)を囲うbboxを選択してください\n左上→右下の順で2回クリック",
        fontsize=14,
        pad=20,
    )
    points = []
    rect = {"patch": None}

    def onclick(event):
        if event.xdata is None or event.ydata is None:
            return
        x, y = int(event.xdata), int(event.ydata)
        points.append((x, y))
        ax.plot(x, y, "ro", markersize=10)
        fig.canvas.draw()

        if len(points) == 1:
            print(f"1点目(左上)を選択: ({x}, {y}) / 次に2点目(右下)をクリックしてください")
            return

        if len(points) == 2:
            x1, y1 = points[0]
            x2, y2 = points[1]
            xmin = min(x1, x2)
            ymin = min(y1, y2)
            xmax = max(x1, x2)
            ymax = max(y1, y2)

            if rect["patch"] is not None:
                rect["patch"].remove()
            rect["patch"] = patches.Rectangle(
                (xmin, ymin),
                xmax - xmin,
                ymax - ymin,
                linewidth=3,
                edgecolor="lime",
                facecolor="none",
            )
            ax.add_patch(rect["patch"])
            ax.set_title(
                "bbox が選択されました（ウィンドウを閉じると処理を再開します）",
                fontsize=14,
                pad=20,
            )
            fig.canvas.draw()

            xmin_norm = xmin / width
            ymin_norm = ymin / height
            xmax_norm = xmax / width
            ymax_norm = ymax / height
            bbox = (xmin_norm, ymin_norm, xmax_norm, ymax_norm)
            fig.canvas.mpl_disconnect(cid)
            print("\n選択された bbox（正規化）:")
            bbox_str = ",".join(
                [
                    f"{xmin_norm:.4f}",
                    f"{ymin_norm:.4f}",
                    f"{xmax_norm:.4f}",
                    f"{ymax_norm:.4f}",
                ]
            )
            print(f'  --bbox "{bbox_str}"')
            plt.close(fig)
            rect["bbox"] = bbox

    cid = fig.canvas.mpl_connect("button_press_event", onclick)
    plt.tight_layout()
    plt.show()
    return rect.get("bbox", None)


def process_gif(gif_path, model, transform, device, bbox=None):
    """GIFファイルを処理する関数"""
    print(f"\nGIFファイルを読み込んでいます: {gif_path}")
    gif = Image.open(gif_path)

    # フレーム数を取得
    n_frames = getattr(gif, 'n_frames', 1)
    print(f"フレーム数: {n_frames}")

    # 各フレームを処理
    frames = []
    for i in range(n_frames):
        gif.seek(i)
        frame = gif.convert("RGB")

        print(f"フレーム {i+1}/{n_frames} を処理中...")
        viz, inout_prob = process_single_image(
            frame, model, transform, device, bbox
        )
        frames.append(viz)

    # 結果をGIFとして保存
    output_path = str(
        Path(gif_path).with_name(Path(gif_path).stem + "_gaze_result.gif")
    )
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=gif.info.get('duration', 100),
        loop=gif.info.get('loop', 0)
    )
    print(f"\n結果をGIFとして保存しました: {output_path}")

    return output_path


def process_video(video_path, model, transform, device, bbox=None, stride=1):
    """動画ファイル(.mp4等)を処理する関数（OpenCVが必要）"""
    # video モードでのみ必要な依存を遅延 import
    # （静止画 / GIF 利用時に OpenCV を必須にしない）
    try:
        import cv2
        import numpy as np
    except ImportError as e:
        msg = str(e)
        missing = (
            msg.split("No module named")[-1]
            .strip()
            .strip("'")
            .strip('"')
        )
        print("エラー: videoモードに必要な依存パッケージが不足しています。")
        print(f"不足している可能性: {missing}")
        print("対処: OpenCV をインストールしてから再実行してください。")
        print("例: `pip install opencv-python`")
        return None

    stride = max(1, int(stride))

    print(f"\n動画ファイルを読み込んでいます: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("エラー: 動画ファイルを開けませんでした")
        return None

    in_fps = cap.get(cv2.CAP_PROP_FPS)
    if not in_fps or in_fps <= 0:
        in_fps = 30.0
    out_fps = max(1.0, in_fps / stride)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    print(f"入力FPS: {in_fps:.2f} / 出力FPS: {out_fps:.2f} / stride: {stride}")
    print(f"解像度: {width} x {height}")
    if n_frames > 0:
        print(f"総フレーム数: {n_frames}")

    output_path = str(
        Path(video_path).with_name(Path(video_path).stem + "_gaze_result.mp4")
    )

    # mp4 書き出し（環境によっては codec が変わる場合があります）
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, out_fps, (width, height))
    if not writer.isOpened():
        print("エラー: 出力動画の書き込みを開始できませんでした")
        cap.release()
        return None

    frame_idx = 0
    written = 0
    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_idx % stride == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)

                predicted_heatmap, inout_prob = infer_single_image(
                    pil_image, model, transform, device, bbox
                )

                viz = visualize_heatmap(
                    pil_image,
                    predicted_heatmap,
                    bbox=bbox,
                )

                viz_rgb = np.array(viz.convert("RGB"))
                viz_bgr = cv2.cvtColor(viz_rgb, cv2.COLOR_RGB2BGR)
                if viz_bgr.shape[1] != width or viz_bgr.shape[0] != height:
                    viz_bgr = cv2.resize(viz_bgr, (width, height))

                writer.write(viz_bgr)
                written += 1

                if n_frames > 0 and (written % 30 == 0):
                    approx_total = (n_frames + stride - 1) // stride
                    print(f"進捗: {written}/{approx_total} フレームを書き出し中...")

            frame_idx += 1

    finally:
        cap.release()
        writer.release()

    print(f"\n結果を動画として保存しました: {output_path}")
    return output_path


def process_realtime_camera(
    model, transform, device, bbox=None
):
    """リアルタイムカメラで視線推定を行う関数"""
    # camera モードでのみ必要な依存を遅延 import
    # （静止画 / GIF 利用時に OpenCV を必須にしない）
    try:
        import time
        import cv2
        import numpy as np
    except ImportError as e:
        msg = str(e)
        missing = (
            msg.split("No module named")[-1]
            .strip()
            .strip("'")
            .strip('"')
        )
        print("エラー: cameraモードに必要な依存パッケージが不足しています。")
        print(f"不足している可能性: {missing}")
        print("対処: OpenCV をインストールしてから再実行してください。")
        print("例: `pip install opencv-python`")
        return

    print("\nリアルタイムカメラモードを開始します...")
    print("終了するには 'q' キーを押してください")

    # カメラの初期化
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("エラー: カメラを開けませんでした")
        return

    # カメラの解像度を設定（オプション）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_count = 0
    fps_display = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("フレームの取得に失敗しました")
                break

            current_time = time.time()
            # BGRからRGBに変換
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)

            # 視線推定を実行
            viz, inout_prob = process_single_image(
                pil_image,
                model,
                transform,
                device,
                bbox,
            )

            # PIL ImageをOpenCV形式に変換
            viz_np = np.array(viz)
            viz_bgr = cv2.cvtColor(viz_np, cv2.COLOR_RGB2BGR)

            # FPS表示とテキスト情報を追加
            if current_time - start_time > 1.0:
                fps_display = frame_count / (current_time - start_time)
                frame_count = 0
                start_time = current_time

            # 情報をオーバーレイ
            cv2.putText(
                viz_bgr, f'FPS: {fps_display:.1f}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
            )
            cv2.putText(
                viz_bgr, f'In-frame: {inout_prob:.2%}', (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
            )
            cv2.putText(
                viz_bgr, "Press 'q' to quit",
                (10, viz_bgr.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )

            # 結果を表示
            cv2.imshow('Gazelle Real-time Gaze Estimation', viz_bgr)

            frame_count += 1

            # 'q'キーで終了
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        # クリーンアップ
        cap.release()
        cv2.destroyAllWindows()
        print("\nカメラモードを終了しました")


def resolve_torch_device(device_arg):
    """CLI引数に応じて利用デバイスを決定する。"""
    device_arg = device_arg.lower()
    has_mps_backend = hasattr(torch.backends, "mps")
    mps_is_built = has_mps_backend and torch.backends.mps.is_built()
    mps_is_available = has_mps_backend and torch.backends.mps.is_available()
    cuda_is_available = torch.cuda.is_available()

    if device_arg == "auto":
        if cuda_is_available:
            return "cuda"
        if mps_is_available:
            return "mps"
        return "cpu"

    if device_arg == "cuda":
        if not cuda_is_available:
            raise RuntimeError("cuda を指定しましたが、この環境では利用できません。")
        return "cuda"

    if device_arg == "mps":
        if not has_mps_backend or not mps_is_built:
            raise RuntimeError(
                "mps を指定しましたが、現在の PyTorch は MPS バックエンド非対応です。"
            )
        if not mps_is_available:
            raise RuntimeError(
                "mps を指定しましたが、この環境では MPS デバイスを利用できません。"
            )
        return "mps"

    if device_arg == "cpu":
        return "cpu"

    raise RuntimeError(f"未対応のデバイス指定です: {device_arg}")


def main():
    # コマンドライン引数のパース
    parser = argparse.ArgumentParser(
        description='Gazelleを使った視線推定デモ'
    )
    parser.add_argument(
        '--mode', type=str, default='image',
        choices=['image', 'gif', 'video', 'camera'],
        help='動作モード: image (静止画), gif (GIF), video (動画), camera (カメラ)'
    )
    parser.add_argument(
        '--input', type=str, default='sample.jpeg',
        help='入力ファイルのパス (image/gif/videoモードの場合)'
    )
    parser.add_argument(
        '--video_stride', type=int, default=1,
        help='動画モードで何フレームごとに推論するか (デフォルト: 1=全フレーム)'
    )
    parser.add_argument(
        '--select_bbox', action='store_true',
        help='最初のフレーム/画像上で対話的にbboxを選択して処理する'
    )
    parser.add_argument(
        '--device', type=str, default='auto',
        choices=['auto', 'cuda', 'mps', 'cpu'],
        help='推論デバイス: auto/cuda/mps/cpu (デフォルト: auto)'
    )

    args = parser.parse_args()

    # bboxは対話選択で設定される
    bbox = None

    # デバイスの設定
    try:
        device = resolve_torch_device(args.device)
    except RuntimeError as e:
        print(f"エラー: {e}")
        return
    print(f"使用デバイス: {device} (指定: {args.device})")

    # モデルの読み込み
    print("モデルを読み込んでいます...")
    model, transform = get_gazelle_model("gazelle_dinov2_vitb14_inout")

    # PyTorch Hubから事前学習済みモデルをダウンロード
    print("事前学習済みの重みをダウンロードしています...")
    ckpt_url = (
        "https://github.com/fkryan/gazelle/releases/download/"
        "v1.0.0/gazelle_dinov2_vitb14_inout.pt"
    )
    state_dict = torch.hub.load_state_dict_from_url(ckpt_url)
    model.load_gazelle_state_dict(state_dict)
    model.to(device)
    model.eval()
    print("モデルの準備が完了しました！")

    # モードに応じて処理
    if args.mode == 'camera':
        # リアルタイムカメラモード
        process_realtime_camera(
            model,
            transform,
            device,
            bbox,
        )

    else:  # args.mode in {'image', 'gif', 'video'}
        image_path = args.input
        print("\n入力ファイル:", image_path)

        # ファイル拡張子を確認して自動判定
        file_ext = Path(image_path).suffix.lower()

        # gif / video は明示指定もできるが、image モードでも拡張子で自動判定する
        video_exts = {'.mp4', '.mov', '.avi', '.mkv'}

        if args.mode == 'gif' or file_ext == '.gif':
            if args.select_bbox:
                # GIFの先頭フレームでbboxを選択
                gif0 = Image.open(image_path)
                gif0.seek(0)
                frame0 = gif0.convert("RGB")
                print("\nGIF先頭フレーム上で bbox を選択してください...")
                bbox = interactive_select_bbox(frame0)
            output_path = process_gif(
                image_path, model, transform, device, bbox
            )
            print("\n完了しました！")
            print(f"結果のGIFファイル: {output_path}")
        elif args.mode == 'video' or file_ext in video_exts:
            if args.select_bbox:
                # 動画の先頭フレームでbboxを選択
                try:
                    import cv2
                except ImportError:
                    print("エラー: --select_bbox を動画で使うには OpenCV が必要です。")
                    print("対処: `pip install opencv-python` を実行してください。")
                    return
                cap0 = cv2.VideoCapture(image_path)
                ok, frame_bgr0 = cap0.read()
                cap0.release()
                if not ok:
                    print("エラー: 動画の先頭フレームを取得できませんでした")
                    return
                frame_rgb0 = cv2.cvtColor(frame_bgr0, cv2.COLOR_BGR2RGB)
                frame0 = Image.fromarray(frame_rgb0)
                print("\n動画の先頭フレーム上で bbox を選択してください...")
                bbox = interactive_select_bbox(frame0)
            output_path = process_video(
                image_path,
                model,
                transform,
                device,
                bbox=bbox,
                stride=args.video_stride,
            )
            if output_path is None:
                return
            print("\n完了しました！")
            print(f"結果の動画ファイル: {output_path}")
        else:
            # 静止画像の場合
            print("画像を読み込んでいます...")
            image = Image.open(image_path).convert("RGB")
            print(f"画像サイズ: {image.size[0]} x {image.size[1]} ピクセル")

            if args.select_bbox:
                print("\n画像上で bbox を選択してください...")
                bbox = interactive_select_bbox(image)

            # 推論の実行
            print("\n視線推定を実行しています...")
            viz, inout_prob = process_single_image(
                image, model, transform, device, bbox
            )

            print("推論完了！")
            print(f"視線がフレーム内にある確率: {inout_prob:.2%}")

            # 結果の保存
            output_path = Path(image_path).with_name(
                f"{Path(image_path).stem}_gaze_result.png"
            )
            viz.save(output_path)
            print(f"結果を保存しました: {output_path}")

            print("\n完了しました！")


if __name__ == "__main__":
    main()
