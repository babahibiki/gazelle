#!/usr/bin/env python
"""
GazeLLEクライアント - demo_gaze_estimation.pyのようにサーバー経由で視線推定を行う
使用方法: python gazelle_client.py --mode video --input video.mp4 --select_bbox --viz
"""
import argparse
import cv2
import socket
import struct
import pickle
import time
import numpy as np
from pathlib import Path
from PIL import Image
import torch

# ヒートマップ可視化用
from gazelle.utils import visualize_heatmap


def interactive_select_bbox(pil_image):
    """画像上で対話的に head bbox を選択"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
    except ImportError:
        print("エラー: bbox選択に matplotlib が必要です")
        return None

    width, height = pil_image.size
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(pil_image)
    ax.set_title("対象人物の頭を囲うbboxを選択\n左上→右下の順で2回クリック", fontsize=14, pad=20)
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
            print(f"1点目: ({x}, {y}) / 次に2点目をクリック")
            return

        if len(points) == 2:
            x1, y1 = points[0]
            x2, y2 = points[1]
            xmin, xmax = min(x1, x2), max(x1, x2)
            ymin, ymax = min(y1, y2), max(y1, y2)

            if rect["patch"] is not None:
                rect["patch"].remove()
            rect["patch"] = patches.Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin,
                linewidth=3, edgecolor="lime", facecolor="none"
            )
            ax.add_patch(rect["patch"])
            ax.set_title("bbox選択完了（ウィンドウを閉じて続行）", fontsize=14, pad=20)
            fig.canvas.draw()

            bbox = (xmin / width, ymin / height, xmax / width, ymax / height)
            fig.canvas.mpl_disconnect(cid)
            print(f'\n選択されたbbox: --bbox "{xmin/width:.4f},{ymin/height:.4f},{xmax/width:.4f},{ymax/height:.4f}"')
            plt.close(fig)
            rect["bbox"] = bbox

    cid = fig.canvas.mpl_connect("button_press_event", onclick)
    plt.tight_layout()
    plt.show()
    return rect.get("bbox", None)


class GazelleClient:
    """GazeLLEサーバーに接続するクライアント"""
    
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.socket = None
    
    def connect(self):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.connect((self.host, self.port))
        print(f"✓ サーバー接続: {self.host}:{self.port}")
    
    def disconnect(self):
        if self.socket:
            self.socket.close()
            self.socket = None
    
    def send_frame(self, frame, bboxes=None, return_heatmap=False):
        """フレームを送信して結果を受信"""
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        result, encoded_frame = cv2.imencode('.jpg', frame, encode_param)
        if not result:
            return None
        
        payload = {
            "frame": encoded_frame,
            "bboxes": bboxes,
            "return_heatmap": return_heatmap,
        }
        
        data = pickle.dumps(payload)
        size = struct.pack("Q", len(data))
        self.socket.sendall(size + data)
        
        payload_size = struct.calcsize("Q")
        recv_data = b""
        
        while len(recv_data) < payload_size:
            packet = self.socket.recv(65536)
            if not packet:
                return None
            recv_data += packet
        
        packed_size = recv_data[:payload_size]
        recv_data = recv_data[payload_size:]
        msg_size = struct.unpack("Q", packed_size)[0]
        
        while len(recv_data) < msg_size:
            packet = self.socket.recv(65536)
            if not packet:
                return None
            recv_data += packet
        
        return pickle.loads(recv_data[:msg_size])


def process_single_image(client, image, bbox=None, visualize=False):
    """単一画像を処理"""
    frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    bboxes = [bbox] if bbox else None
    
    result = client.send_frame(frame_bgr, bboxes=bboxes, return_heatmap=visualize)
    if not result:
        return None, 0.0
    
    gaze_x = result["gaze_x"]
    gaze_y = result["gaze_y"]
    inout_prob = result["inout_prob"]
    
    if visualize and "results" in result and len(result["results"]) > 0:
        res = result["results"][0]
        if "heatmap" in res:
            heatmap = torch.from_numpy(res["heatmap"])
            viz = visualize_heatmap(image, heatmap, bbox=res.get("bbox", bbox))
            return viz, inout_prob
    
    # シンプルな可視化（ヒートマップなし）
    viz = image.copy()
    return viz, inout_prob


def process_video(client, video_path, bbox=None, output_path=None, stride=1, visualize=False):
    """動画を処理"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"エラー: 動画を開けませんでした: {video_path}")
        return None
    
    in_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_fps = max(1.0, in_fps / stride)
    
    print(f"入力: {video_path}")
    print(f"解像度: {width}x{height}, FPS: {in_fps:.2f}→{out_fps:.2f}")
    
    if output_path is None:
        output_path = str(Path(video_path).with_name(Path(video_path).stem + "_gaze_result.mp4"))
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, out_fps, (width, height))
    if not writer.isOpened():
        print("エラー: 出力動画を作成できませんでした")
        cap.release()
        return None
    
    bboxes = [bbox] if bbox else None
    frame_idx = 0
    written = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % stride == 0:
                result = client.send_frame(frame, bboxes=bboxes, return_heatmap=visualize)
                
                if result:
                    if visualize and "results" in result and len(result["results"]) > 0:
                        res = result["results"][0]
                        if "heatmap" in res:
                            # ヒートマップ可視化
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            pil_image = Image.fromarray(frame_rgb)
                            heatmap = torch.from_numpy(res["heatmap"])
                            viz = visualize_heatmap(pil_image, heatmap, bbox=res.get("bbox", bbox))
                            viz_bgr = cv2.cvtColor(np.array(viz), cv2.COLOR_RGB2BGR)
                            if viz_bgr.shape[1] != width or viz_bgr.shape[0] != height:
                                viz_bgr = cv2.resize(viz_bgr, (width, height))
                            writer.write(viz_bgr)
                            written += 1
                        else:
                            # シンプル可視化
                            gaze_x = result["gaze_x"]
                            gaze_y = result["gaze_y"]
                            gaze_px = int(gaze_x * width)
                            gaze_py = int(gaze_y * height)
                            cv2.circle(frame, (gaze_px, gaze_py), 15, (0, 0, 255), -1)
                            cv2.circle(frame, (gaze_px, gaze_py), 20, (0, 255, 0), 3)
                            writer.write(frame)
                            written += 1
                    else:
                        # 座標のみ
                        gaze_x = result["gaze_x"]
                        gaze_y = result["gaze_y"]
                        inout_prob = result["inout_prob"]
                        gaze_px = int(gaze_x * width)
                        gaze_py = int(gaze_y * height)
                        cv2.circle(frame, (gaze_px, gaze_py), 15, (0, 0, 255), -1)
                        cv2.circle(frame, (gaze_px, gaze_py), 20, (0, 255, 0), 3)
                        cv2.putText(frame, f'Gaze: ({gaze_x:.2f}, {gaze_y:.2f})', (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(frame, f'In-frame: {inout_prob:.2%}', (10, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        writer.write(frame)
                        written += 1
                
                if written % 30 == 0:
                    elapsed = time.time() - start_time
                    fps = written / elapsed if elapsed > 0 else 0
                    if n_frames > 0:
                        approx_total = (n_frames + stride - 1) // stride
                        print(f"進捗: {written}/{approx_total} ({fps:.1f} fps)")
                    else:
                        print(f"処理済み: {written} ({fps:.1f} fps)")
            
            frame_idx += 1
    finally:
        cap.release()
        writer.release()
    
    elapsed = time.time() - start_time
    print(f"\n完了! {written}フレーム, {elapsed:.1f}秒, {written/elapsed:.2f} fps")
    print(f"出力: {output_path}")
    return output_path


def process_camera(client, bbox=None, target_fps=5, visualize=False):
    """リアルタイムカメラ処理"""
    print(f"\nカメラモード (目標FPS: {target_fps})")
    print("終了: 'q'キー")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("エラー: カメラを開けませんでした")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    bboxes = [bbox] if bbox else None
    frame_interval = 1.0 / target_fps
    last_process_time = 0
    frame_count = 0
    fps_display = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            current_time = time.time()
            
            if current_time - last_process_time >= frame_interval:
                result = client.send_frame(frame, bboxes=bboxes, return_heatmap=visualize)
                
                if result:
                    if visualize and "results" in result and len(result["results"]) > 0:
                        res = result["results"][0]
                        if "heatmap" in res:
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            pil_image = Image.fromarray(frame_rgb)
                            heatmap = torch.from_numpy(res["heatmap"])
                            viz = visualize_heatmap(pil_image, heatmap, bbox=res.get("bbox", bbox))
                            frame = cv2.cvtColor(np.array(viz), cv2.COLOR_RGB2BGR)
                    else:
                        gaze_x = result["gaze_x"]
                        gaze_y = result["gaze_y"]
                        inout_prob = result["inout_prob"]
                        h, w = frame.shape[:2]
                        gaze_px = int(gaze_x * w)
                        gaze_py = int(gaze_y * h)
                        cv2.circle(frame, (gaze_px, gaze_py), 15, (0, 0, 255), -1)
                        cv2.circle(frame, (gaze_px, gaze_py), 20, (0, 255, 0), 3)
                        cv2.putText(frame, f'In-frame: {inout_prob:.2%}', (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                if current_time - start_time > 1.0:
                    fps_display = frame_count / (current_time - start_time)
                    frame_count = 0
                    start_time = current_time
                
                cv2.putText(frame, f'FPS: {fps_display:.1f}', (10, frame.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                frame_count += 1
                last_process_time = current_time
            
            cv2.imshow('GazeLLE Client', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='GazeLLEクライアント')
    parser.add_argument('--mode', type=str, default='video',
                        choices=['image', 'video', 'camera'],
                        help='動作モード')
    parser.add_argument('--input', type=str, default=None,
                        help='入力ファイル (image/videoモード)')
    parser.add_argument('--output', type=str, default=None,
                        help='出力ファイル')
    parser.add_argument('--host', type=str, default='localhost',
                        help='サーバーホスト')
    parser.add_argument('--port', type=int, default=5000,
                        help='サーバーポート')
    parser.add_argument('--select_bbox', action='store_true',
                        help='対話的にbboxを選択')
    parser.add_argument('--stride', type=int, default=1,
                        help='動画の処理間隔')
    parser.add_argument('--fps', type=int, default=5,
                        help='カメラモードの目標FPS')
    parser.add_argument('--viz', action='store_true',
                        help='ヒートマップ可視化を有効化')
    
    args = parser.parse_args()
    
    # --select_bbox
    bbox = None
    if args.select_bbox:
        if args.mode == 'camera':
            cap = cv2.VideoCapture(0)
            ret, frame = cap.read()
            cap.release()
            if ret:
                pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                print("\nカメラ画像上でbboxを選択...")
                bbox = interactive_select_bbox(pil_image)
        elif args.input:
            if args.mode == 'video':
                cap = cv2.VideoCapture(args.input)
                ret, frame = cap.read()
                cap.release()
                if ret:
                    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    print("\n動画の先頭フレームでbboxを選択...")
                    bbox = interactive_select_bbox(pil_image)
            else:  # image
                pil_image = Image.open(args.input).convert("RGB")
                print("\n画像上でbboxを選択...")
                bbox = interactive_select_bbox(pil_image)
    
    # クライアント接続
    client = GazelleClient(args.host, args.port)
    
    try:
        client.connect()
        
        if args.mode == 'camera':
            process_camera(client, bbox=bbox, target_fps=args.fps, visualize=args.viz)
        
        elif args.mode == 'video':
            if not args.input:
                print("エラー: --input が必要です")
                return
            process_video(client, args.input, bbox=bbox, output_path=args.output,
                          stride=args.stride, visualize=args.viz)
        
        else:  # image
            if not args.input:
                print("エラー: --input が必要です")
                return
            image = Image.open(args.input).convert("RGB")
            print(f"画像: {args.input} ({image.size[0]}x{image.size[1]})")
            
            viz, inout_prob = process_single_image(client, image, bbox=bbox, visualize=args.viz)
            
            print(f"視線がフレーム内にある確率: {inout_prob:.2%}")
            
            output_path = args.output or str(Path(args.input).with_name(
                Path(args.input).stem + "_gaze_result.png"))
            if viz:
                viz.save(output_path)
                print(f"結果を保存: {output_path}")
    
    except ConnectionRefusedError:
        print(f"\nエラー: サーバーに接続できません ({args.host}:{args.port})")
    except Exception as e:
        print(f"\nエラー: {e}")
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()
