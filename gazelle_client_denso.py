#!/usr/bin/env python
"""
GazeLLE DENSO向けクライアント

機能:
- mp4動画を入力して、stride間隔で視線推定
- 先頭フレーム上で「誰の視線を推定するか」を顔bboxで選択
- 先頭フレーム上でラベル対象点(A, B, C, ...)をクリック選択
- 視線推定点が対象点に近い場合にラベリング
- inout_prob < 0.3 または対象点から遠い場合は none
- 全フレーム(処理対象フレーム)のラベル結果をリスト出力

使用例:
python gazelle_client_denso.py --input sample.mp4 --video_stride 5
"""

import argparse
import math
import pickle
import socket
import struct
from pathlib import Path

import cv2


INOUT_THRESHOLD = 0.3
LABEL_RADIUS_RATIO = 0.15
WINDOW_NAME = "GazeLLE Label Target Selection"
BBOX_WINDOW_NAME = "GazeLLE Face BBox Selection"


class GazelleClient:
    """GazeLLEサーバーに接続してフレーム推論を行うクライアント。"""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.socket = None

    def connect(self) -> None:
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.connect((self.host, self.port))
        print(f"サーバー接続: {self.host}:{self.port}")

    def disconnect(self) -> None:
        if self.socket is not None:
            self.socket.close()
            self.socket = None

    def send_frame(self, frame_bgr, bboxes=None):
        """フレームを送信し、推論結果(dict)を受信して返す。"""
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        ok, encoded_frame = cv2.imencode(".jpg", frame_bgr, encode_param)
        if not ok:
            return None

        payload = {"frame": encoded_frame, "bboxes": bboxes}
        data = pickle.dumps(payload)
        self.socket.sendall(struct.pack("Q", len(data)) + data)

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


def positive_int(value: str) -> int:
    """argparse用: 1以上の整数のみ許可する。"""
    int_value = int(value)
    if int_value < 1:
        raise argparse.ArgumentTypeError("1以上の整数を指定してください。")
    return int_value


def label_name(index: int) -> str:
    """0->A, 1->B, ... 25->Z, 26->AA のようにラベル名を返す。"""
    idx = index
    chars = []
    while True:
        idx, rem = divmod(idx, 26)
        chars.append(chr(ord("A") + rem))
        if idx == 0:
            break
        idx -= 1
    return "".join(reversed(chars))


def select_face_bbox(first_frame_bgr):
    """先頭フレームで顔bboxを選択し、正規化座標(x1,y1,x2,y2)を返す。"""
    height, width = first_frame_bgr.shape[:2]

    print("\n先頭フレームで推定対象の顔をbboxで囲ってください。")
    print("操作: ドラッグで範囲選択, Enter/Spaceで確定, cでやり直し, Escでキャンセル")
    x, y, w, h = cv2.selectROI(
        BBOX_WINDOW_NAME,
        first_frame_bgr,
        showCrosshair=True,
        fromCenter=False,
    )
    cv2.destroyWindow(BBOX_WINDOW_NAME)

    if w <= 0 or h <= 0:
        return None

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + w)
    y2 = min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return None

    bbox = (
        float(x1) / float(width),
        float(y1) / float(height),
        float(x2) / float(width),
        float(y2) / float(height),
    )
    return bbox


def overlay_face_bbox(frame_bgr, bbox):
    """表示用に顔bboxを重畳した画像を返す。"""
    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]
    x1 = max(0, min(width - 1, int(round(bbox[0] * width))))
    y1 = max(0, min(height - 1, int(round(bbox[1] * height))))
    x2 = max(0, min(width - 1, int(round(bbox[2] * width))))
    y2 = max(0, min(height - 1, int(round(bbox[3] * height))))
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), 2)
    cv2.putText(
        canvas,
        "Selected face bbox",
        (x1, max(25, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 200, 0),
        2,
        cv2.LINE_AA,
    )
    return canvas


def select_label_targets(first_frame_bgr, radius_px):
    """先頭フレーム上でラベル対象点をクリック選択する。"""
    points = []

    def redraw():
        canvas = first_frame_bgr.copy()
        instructions = [
            "Left click: add target (A, B, C, ...)",
            "u or Backspace: undo last point",
            "Enter: finish / Esc or q: cancel",
            f"Judgement radius: {radius_px}px",
        ]
        for idx, line in enumerate(instructions):
            y = 28 + idx * 26
            cv2.putText(
                canvas,
                line,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        for idx, (x, y) in enumerate(points):
            label = label_name(idx)
            # ラベル判定に使う実半径を視覚化する。
            cv2.circle(canvas, (x, y), radius_px, (0, 165, 255), 2)
            cv2.circle(canvas, (x, y), 7, (0, 255, 255), -1)
            cv2.circle(canvas, (x, y), 14, (0, 255, 255), 2)
            cv2.putText(
                canvas,
                label,
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow(WINDOW_NAME, canvas)

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            idx = len(points)
            points.append((x, y))
            print(f"追加: {label_name(idx)} -> ({x}, {y})")
            redraw()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    redraw()

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in (10, 13):
            if points:
                break
            print("少なくとも1点は選択してください。")
        elif key in (8, 127, ord("u")):
            if points:
                removed_idx = len(points) - 1
                removed_pt = points.pop()
                print(f"削除: {label_name(removed_idx)} -> {removed_pt}")
                redraw()
        elif key in (27, ord("q")):
            points = []
            break

    cv2.destroyWindow(WINDOW_NAME)

    targets = []
    for idx, (x, y) in enumerate(points):
        targets.append({"label": label_name(idx), "x": x, "y": y})
    return targets


def assign_label(gaze_x_px, gaze_y_px, inout_prob, targets, radius_px):
    """推定視線点を1つのラベルに割り当てる。"""
    if inout_prob < INOUT_THRESHOLD:
        return "none", float("inf")

    best_label = "none"
    best_distance = float("inf")
    for target in targets:
        distance = math.hypot(gaze_x_px - target["x"], gaze_y_px - target["y"])
        if distance < best_distance:
            best_distance = distance
            best_label = target["label"]

    if best_distance <= radius_px:
        return best_label, best_distance
    return "none", best_distance


def process_video(client: GazelleClient, video_path: str, stride: int):
    """動画をstride間隔で処理し、ラベル結果リストを返す。"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {video_path}")

    ok, first_frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("先頭フレームを取得できませんでした。")

    height, width = first_frame.shape[:2]
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    radius_px = max(20, int(min(width, height) * LABEL_RADIUS_RATIO))

    face_bbox = select_face_bbox(first_frame)
    if face_bbox is None:
        cap.release()
        raise RuntimeError("顔bboxが選択されませんでした。")
    print(
        "顔bbox(normalized): "
        f"({face_bbox[0]:.4f}, {face_bbox[1]:.4f}, {face_bbox[2]:.4f}, {face_bbox[3]:.4f})"
    )

    target_canvas = overlay_face_bbox(first_frame, face_bbox)
    print("\n先頭フレームでラベリング対象を選択してください。")
    print("左クリックで A -> B -> C ... の順に追加し、Enterで確定します。")
    targets = select_label_targets(target_canvas, radius_px)
    if not targets:
        cap.release()
        raise RuntimeError("ラベル対象が選択されませんでした。")

    target_text = ", ".join(f"{t['label']}({t['x']},{t['y']})" for t in targets)
    print(f"対象点: {target_text}")
    print(f"判定半径: {radius_px}px")

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    labels = []
    processed = 0
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % stride != 0:
                frame_idx += 1
                continue

            result = client.send_frame(frame, bboxes=[face_bbox])
            if not result:
                labels.append("none")
                processed += 1
                frame_idx += 1
                continue

            gaze_x = float(result.get("gaze_x", 0.5))
            gaze_y = float(result.get("gaze_y", 0.5))
            inout_prob = float(result.get("inout_prob", 0.0))

            gaze_x_px = int(round(gaze_x * (width - 1)))
            gaze_y_px = int(round(gaze_y * (height - 1)))
            label, _distance = assign_label(
                gaze_x_px, gaze_y_px, inout_prob, targets, radius_px
            )
            labels.append(label)
            processed += 1

            if processed % 30 == 0:
                if total_frames > 0:
                    expected = (total_frames + stride - 1) // stride
                    print(f"進捗: {processed}/{expected}")
                else:
                    print(f"進捗: {processed}フレーム処理")

            frame_idx += 1
    finally:
        cap.release()

    return labels


def main():
    parser = argparse.ArgumentParser(
        description="GazeLLE推定結果をラベリングしてリスト出力するクライアント"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="入力動画ファイル名(mp4)",
    )
    parser.add_argument(
        "--video_stride",
        type=positive_int,
        default=1,
        help="何フレームごとに推論・ラベリングするか (デフォルト: 1)",
    )
    parser.add_argument("--host", type=str, default="localhost", help="サーバーホスト")
    parser.add_argument("--port", type=int, default=5000, help="サーバーポート")
    args = parser.parse_args()

    video_path = Path(args.input)
    if not video_path.exists():
        raise SystemExit(f"入力ファイルが見つかりません: {video_path}")
    if video_path.suffix.lower() != ".mp4":
        print("警告: --input は mp4 を想定しています。")

    client = GazelleClient(args.host, args.port)
    try:
        client.connect()
        labels = process_video(client, str(video_path), args.video_stride)
    except ConnectionRefusedError:
        raise SystemExit(
            f"サーバーに接続できませんでした: {args.host}:{args.port}\n"
            "先に `python gazelle_server_general.py` を起動してください。"
        )
    finally:
        client.disconnect()

    print("\nラベリング結果リスト:")
    print(labels)


if __name__ == "__main__":
    main()
