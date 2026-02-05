#!/usr/bin/env python
"""
GazeLLE推論サーバー - 視線推定を行う
使用方法: python gazelle_server_general.py
"""
import argparse
import os
import cv2
import socket
import struct
import pickle
import time
import numpy as np
from PIL import Image
import torch

from gazelle.model import get_gazelle_model


class GazelleServer:
    """視線推定を行うサーバー"""
    
    def __init__(self, port, model, transform, device, use_fp16=False):
        self.port = port
        self.model = model
        self.transform = transform
        self.device = device
        self.use_fp16 = use_fp16

    def process_frame_batch(self, frame, bboxes, return_heatmap=False):
        """フレームを処理して複数人の視線推定をバッチ処理
        
        Args:
            frame: BGRフレーム
            bboxes: List of (x1, y1, x2, y2) normalized bboxes
            return_heatmap: ヒートマップデータを返すかどうか
        
        Returns:
            List of {"gaze_x", "gaze_y", "inout_prob", "heatmap" (optional)}
        """
        if not bboxes:
            return []
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        
        input_tensor = (
            self.transform(pil_image)
            .unsqueeze(dim=0)
            .to(self.device)
        )

        if self.use_fp16 and self.device.startswith("cuda"):
            input_tensor = input_tensor.half()
        
        input_data = {
            "images": input_tensor,
            "bboxes": [bboxes]
        }
        
        with torch.no_grad():
            if self.use_fp16 and self.device.startswith("cuda"):
                with torch.amp.autocast('cuda'):
                    output = self.model(input_data)
            else:
                output = self.model(input_data)
        
        results = []
        for i in range(len(bboxes)):
            predicted_heatmap = output["heatmap"][0][i]
            predicted_inout = output["inout"][0][i]
            
            heatmap_np = predicted_heatmap.cpu().numpy()
            max_idx = np.argmax(heatmap_np)
            gaze_y, gaze_x = np.unravel_index(max_idx, heatmap_np.shape)
            
            heatmap_h, heatmap_w = heatmap_np.shape
            gaze_x_norm = float(gaze_x) / heatmap_w
            gaze_y_norm = float(gaze_y) / heatmap_h
            
            result_item = {
                "gaze_x": gaze_x_norm,
                "gaze_y": gaze_y_norm,
                "inout_prob": predicted_inout.item(),
                "bbox": bboxes[i],
            }
            
            # クライアントが可視化する場合はヒートマップデータを含める
            if return_heatmap:
                result_item["heatmap"] = heatmap_np.astype(np.float32)
            
            results.append(result_item)
        
        return results

    @staticmethod
    def _points_to_bbox(points, width, height):
        """Convert 4-point head polygon to normalized bbox."""
        if not points or width <= 0 or height <= 0:
            return None

        xs = []
        ys = []
        for pt in points:
            if pt is None or len(pt) != 2:
                continue
            xs.append(max(0, min(width - 1, int(pt[0]))))
            ys.append(max(0, min(height - 1, int(pt[1]))))

        if not xs or not ys:
            return None

        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)

        if x2 <= x1 or y2 <= y1:
            pad = max(5, int(0.02 * min(width, height)))
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(width - 1, x2 + pad)
            y2 = min(height - 1, y2 + pad)
            if x2 <= x1 or y2 <= y1:
                return None

        pad_x = int(0.08 * (x2 - x1))
        pad_y = int(0.12 * (y2 - y1))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(width - 1, x2 + pad_x)
        y2 = min(height - 1, y2 + pad_y)

        denom_x = max(1.0, float(width))
        denom_y = max(1.0, float(height))
        bbox = (
            float(x1) / denom_x,
            float(y1) / denom_y,
            float(x2) / denom_x,
            float(y2) / denom_y,
        )
        return tuple(max(0.0, min(1.0, val)) for val in bbox)
    
    def start(self):
        """サーバーを起動"""
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_socket.bind(('0.0.0.0', self.port))
        server_socket.listen(1)
        
        print(f"\n{'='*60}")
        print(f"GazeLLE推論サーバーを起動しました")
        print(f"ポート: {self.port}")
        print(f"デバイス: {self.device}")
        print(f"{'='*60}\n")
        print("クライアントからの接続を待っています...")
        print("終了するには Ctrl+C を押してください\n")
        
        try:
            while True:
                client_socket, addr = server_socket.accept()
                print(f"\n✓ クライアント接続: {addr[0]}:{addr[1]}")
                
                data = b""
                payload_size = struct.calcsize("Q")
                
                frame_count = 0
                start_time = time.time()
                total_inference_time = 0
                last_fps_time = start_time
                
                recent_fps_window = 30
                recent_frame_times = []
                recent_inference_times = []
                
                try:
                    while True:
                        while len(data) < payload_size:
                            packet = client_socket.recv(65536)
                            if not packet:
                                raise ConnectionResetError("接続が切断されました")
                            data += packet
                        
                        packed_msg_size = data[:payload_size]
                        data = data[payload_size:]
                        msg_size = struct.unpack("Q", packed_msg_size)[0]
                        
                        while len(data) < msg_size:
                            packet = client_socket.recv(65536)
                            if not packet:
                                raise ConnectionResetError("接続が切断されました")
                            data += packet
                        
                        frame_data = data[:msg_size]
                        data = data[msg_size:]
                        
                        payload = pickle.loads(frame_data)
                        speaker_points = None
                        face_points_list = None
                        bboxes_from_client = None
                        return_heatmap = False
                        
                        if isinstance(payload, dict) and "frame" in payload:
                            encoded_frame = payload.get("frame")
                            face_points_list = payload.get("face_points_list")
                            if face_points_list is None:
                                speaker_points = payload.get("speaker_points")
                            bboxes_from_client = payload.get("bboxes")
                            return_heatmap = payload.get("return_heatmap", False)
                        else:
                            encoded_frame = payload
                        
                        frame = cv2.imdecode(encoded_frame, cv2.IMREAD_COLOR)
                        if frame is None:
                            continue

                        frame_h, frame_w = frame.shape[:2]
                        
                        bboxes = []
                        if bboxes_from_client:
                            bboxes = bboxes_from_client
                        elif face_points_list:
                            for face_points in face_points_list:
                                bbox = self._points_to_bbox(face_points, frame_w, frame_h)
                                if bbox:
                                    bboxes.append(bbox)
                        elif speaker_points:
                            bbox = self._points_to_bbox(speaker_points, frame_w, frame_h)
                            if bbox:
                                bboxes.append(bbox)
                        
                        if not bboxes:
                            bboxes = [(0.0, 0.0, 1.0, 1.0)]
                        
                        inference_start = time.time()
                        gaze_results = self.process_frame_batch(frame, bboxes, return_heatmap=return_heatmap)
                        inference_time = time.time() - inference_start
                        
                        total_inference_time += inference_time
                        frame_count += 1
                        
                        recent_inference_times.append(inference_time)
                        recent_frame_times.append(time.time())
                        if len(recent_inference_times) > recent_fps_window:
                            recent_inference_times.pop(0)
                            recent_frame_times.pop(0)
                        
                        current_time = time.time()
                        recent_fps = 0
                        recent_avg_inference_ms = 0
                        if current_time - start_time > 0:
                            avg_fps = frame_count / (current_time - start_time)
                            if len(recent_inference_times) >= 2:
                                recent_avg_inference_ms = (sum(recent_inference_times) / len(recent_inference_times)) * 1000
                                recent_time_span = recent_frame_times[-1] - recent_frame_times[0]
                                recent_fps = (len(recent_frame_times) - 1) / recent_time_span if recent_time_span > 0 else avg_fps
                            else:
                                recent_fps = avg_fps
                                recent_avg_inference_ms = (total_inference_time / frame_count) * 1000
                        
                        try:
                            result_dict = {
                                "results": gaze_results,
                                "gaze_x": gaze_results[0]["gaze_x"] if gaze_results else 0.5,
                                "gaze_y": gaze_results[0]["gaze_y"] if gaze_results else 0.5,
                                "inout_prob": gaze_results[0]["inout_prob"] if gaze_results else 0.0,
                            }
                            result_data = pickle.dumps(result_dict)
                            result_size = struct.pack("Q", len(result_data))
                            client_socket.sendall(result_size + result_data)
                        except socket.error as e:
                            print(f"\n結果送信エラー: {e}")
                            break
                        
                        if current_time - last_fps_time >= 1.0:
                            print(f"処理中... フレーム: {frame_count}, "
                                  f"人数: {len(gaze_results)}, "
                                  f"FPS: {recent_fps:.1f}, "
                                  f"推論: {recent_avg_inference_ms:.1f}ms")
                            last_fps_time = current_time
                
                except (ConnectionResetError, struct.error, pickle.UnpicklingError) as e:
                    print(f"\n接続が切断されました: {e}")
                finally:
                    client_socket.close()
                    if frame_count > 0:
                        total_time = time.time() - start_time
                        print(f"\nセッション統計: {frame_count}フレーム, "
                              f"{total_time:.1f}秒, "
                              f"平均FPS: {frame_count/total_time:.2f}")
                    print("次の接続を待っています...")
        
        except KeyboardInterrupt:
            print("\n\nサーバーを停止しています...")
        finally:
            server_socket.close()
            print("サーバーを停止しました")


def main():
    parser = argparse.ArgumentParser(description='GazeLLE推論サーバー')
    parser.add_argument('--port', type=int, default=5000, help='ポート番号')
    parser.add_argument('--device-id', type=int, default=0, help='GPU番号')
    parser.add_argument('--model', type=str, default='base', choices=['base', 'large'],
                        help='モデルサイズ')

    args = parser.parse_args()
    use_fp16 = True
    
    if torch.cuda.is_available():
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        visible_list = [v.strip() for v in visible.split(",") if v.strip()]
        total = torch.cuda.device_count()

        if args.device_id < 0:
            raise SystemExit("--device-id は 0 以上を指定してください")
        if visible_list and args.device_id >= len(visible_list):
            raise SystemExit(f"無効な device-id {args.device_id}")
        elif not visible_list and args.device_id >= total:
            raise SystemExit(f"無効な device-id {args.device_id}")

        torch.cuda.set_device(args.device_id)
        device = f"cuda:{args.device_id}"
    else:
        device = "cpu"
    
    model_name = "gazelle_dinov2_vitb14_inout" if args.model == 'base' else "gazelle_dinov2_vitl14_inout"
    ckpt_filename = "gazelle_dinov2_vitb14_inout.pt" if args.model == 'base' else "gazelle_dinov2_vitl14_inout.pt"
    
    print(f"\n{'='*60}")
    print(f"デバイス: {device}")
    if device.startswith("cuda"):
        print(f"GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    print(f"モデル: {args.model}")
    print(f"{'='*60}")
    
    print("\nモデルを読み込んでいます...")
    model, transform = get_gazelle_model(model_name)
    
    ckpt_url = f"https://github.com/fkryan/gazelle/releases/download/v1.0.0/{ckpt_filename}"
    state_dict = torch.hub.load_state_dict_from_url(ckpt_url, map_location="cpu")
    model.load_gazelle_state_dict(state_dict)
    model.to(device)

    if use_fp16 and device.startswith("cuda"):
        model = model.half()
    
    model.eval()
    print("✓ モデルの準備完了")
    
    server = GazelleServer(args.port, model, transform, device, use_fp16=use_fp16)
    server.start()


if __name__ == "__main__":
    main()
