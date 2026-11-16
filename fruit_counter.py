"""
Fruit counter (opens in its own window)
---------------------------------------
Runs a YOLO model (from models/) + ByteTrack on a webcam or a video file and shows the annotated
video in a separate OpenCV window.

The counter does NOT keep a count that it shows on screen. Each time a fruit
crosses the line it sends the detection to the backend, which writes it to the
database. The numbers drawn in the window are read back from the database.

Usage (the dashboard runs this for you, but you can also run it by hand):
    python fruit_counter.py --source webcam --camera 0
    python fruit_counter.py --source video --path my_video.mp4

Press Q in the window to quit.
"""

import argparse
import os
import sys
import threading
import time
import uuid

import cv2
import requests

from ml import registry

MAX_WIDTH = 960   # wider frames are downscaled so the window fits the screen


def parse_args():
    p = argparse.ArgumentParser(description="Count fruit crossing a line.")
    p.add_argument("--source", choices=["webcam", "video"], default="webcam")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--path", help="video file (when --source video)")
    p.add_argument("--line-pct", type=int, default=60,
                   help="counting line position, %% of frame height from the top")
    p.add_argument("--model", default="yolo26s-seg.pt",
                   help="a model name from models/ (e.g. mango_guava_s), a path to a .pt file, "
                        "or a pretrained file name such as yolo26s-seg.pt (default)")
    p.add_argument("--api", default="http://127.0.0.1:8000", help="backend base URL")
    p.add_argument("--session-id", default=uuid.uuid4().hex[:12])
    p.add_argument("--delete-when-done", action="store_true",
                   help="delete the video file when finished (used for uploads)")
    p.add_argument("--no-window", action="store_true",
                   default=os.environ.get("FRUIT_NO_WINDOW") == "1",
                   help="do not open a window (servers / testing)")
    return p.parse_args()


def open_capture(args):
    if args.source == "webcam":
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        return cv2.VideoCapture(args.camera, backend)
    return cv2.VideoCapture(args.path)


def pick_classes(names):
    """
    Decide which of the model's classes to count.  Returns {class_id: fruit_name}.

    * A fine-tuned model (your own classes): every class is a fruit, so count them all.
    * A COCO-pretrained model (80 classes): only apple, banana and orange are fruit.
    Class ids are read from the model itself, never assumed.
    """
    norm = {int(i): str(n).strip().lower().replace(" ", "_") for i, n in names.items()}
    if len(norm) >= 80 and set(registry.COCO_FRUITS) <= set(norm.values()):
        return {i: n for i, n in norm.items() if n in registry.COCO_FRUITS}
    return norm


def ensure_fruits_in_inventory(api, fruit_names):
    """Make sure every fruit this model can detect has a row in the inventory table."""
    for fruit in sorted(set(fruit_names)):
        try:
            r = requests.post(f"{api}/fruit", json={"fruit": fruit}, timeout=3.0)
            if r.status_code == 200 and r.json().get("created"):
                print(f"Added '{fruit}' to the inventory (count 0).")
            elif r.status_code not in (200,):
                print(f"[API Warning] could not register '{fruit}' in the inventory: {r.status_code} {r.text}")
        except requests.exceptions.RequestException as e:
            print(f"[API Warning] could not register '{fruit}' in the inventory: {e}")


def send_detection(api, session_id, fruit, track_id, source):
    """Sends one detection to the backend (which writes it to the database)."""
    for attempt in range(3):
        try:
            r = requests.post(
                f"{api}/detection",
                json={"session_id": session_id, "fruit": fruit,
                      "track_id": track_id, "source": source},
                timeout=2.0,
            )
            if r.status_code == 200:
                return
            print(f"[API Error] {fruit}: {r.text}")
            return
        except requests.exceptions.RequestException as e:
            print(f"[API Error] Backend unreachable (try {attempt + 1}/3): {e}")
            time.sleep(0.5)


class CountPoller(threading.Thread):
    """Reads this session's counts from the database (via the backend) every 0.5 s."""

    def __init__(self, api, session_id):
        super().__init__(daemon=True)
        self.api, self.session_id = api, session_id
        self.counts = {}
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            try:
                r = requests.get(f"{self.api}/session/counts",
                                 params={"session_id": self.session_id}, timeout=1.0)
                self.counts = r.json()["counts"]
            except (requests.exceptions.RequestException, ValueError, KeyError):
                pass   # keep showing the last known numbers
            self._stop_event.wait(0.5)

    def stop(self):
        self._stop_event.set()


def main():
    args = parse_args()

    if args.source == "video" and not (args.path and os.path.exists(args.path)):
        sys.exit(f"Video file not found: {args.path}")

    from ultralytics import YOLO   # imported here so --help works without it
    print(f"Loading YOLO model: {args.model}")
    weights = registry.resolve_weights(args.model)   # models/<name>.pt, a path, or a pretrained download
    model = YOLO(str(weights))
    fruit_classes = pick_classes(model.names)
    print(f"Loaded model: {weights.name}  (counting: {', '.join(sorted(set(fruit_classes.values())))})")
    ensure_fruits_in_inventory(args.api, fruit_classes.values())
    overlay_names = sorted(set(fruit_classes.values()))

    cap = open_capture(args)
    if not cap.isOpened():
        what = f"webcam {args.camera}" if args.source == "webcam" else args.path
        sys.exit(f"Could not open {what}")

    label = f"Webcam {args.camera}" if args.source == "webcam" else os.path.basename(args.path)
    poller = CountPoller(args.api, args.session_id)
    poller.start()

    counted_ids, last_cy = set(), {}
    print(f"Counting started (session {args.session_id}). Press Q in the window to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        if w > MAX_WIDTH:
            frame = cv2.resize(frame, (MAX_WIDTH, int(h * MAX_WIDTH / w)))
            h, w = frame.shape[:2]
        line_y = int(h * args.line_pct / 100)

        result = model.track(
            frame, tracker="bytetrack.yaml", persist=True, verbose=False,
            classes=list(fruit_classes),
        )[0]

        # YOLO26-seg supplies per-fruit masks; plot them to make touching
        # instances easier to inspect. Tracking/counting still uses each
        # instance box centroid so it remains compatible with ByteTrack.

        if result.boxes is not None and result.boxes.id is not None:
            if result.masks is not None:
                frame = result.plot()
            boxes = result.boxes.xyxy.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy()
            track_ids = result.boxes.id.cpu().numpy()

            for box, class_id, track_id in zip(boxes, class_ids, track_ids):
                class_id, track_id = int(class_id), int(track_id)
                if class_id not in fruit_classes:
                    continue
                fruit = fruit_classes[class_id]
                x1, y1, x2, y2 = box
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
                cv2.putText(frame, fruit.capitalize(), (int(x1), int(y1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # Counted once, when the fruit's centre passes from one side of
                # the line to the other (in either direction).
                prev = last_cy.get(track_id)
                last_cy[track_id] = cy
                crossed = prev is not None and ((prev <= line_y < cy) or (prev >= line_y > cy))
                if crossed and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    threading.Thread(
                        target=send_detection,
                        args=(args.api, args.session_id, fruit, track_id, label),
                        daemon=True,
                    ).start()

        # On-screen numbers come from the database, not from this script's memory
        cv2.line(frame, (0, line_y), (w, line_y), (255, 0, 0), 2)
        y = 30
        for name in overlay_names[:8]:   # a fine-tuned model may know many fruit; show the first 8
            label_text = name.replace("_", " ").capitalize()
            cv2.putText(frame, f"{label_text}: {poller.counts.get(name, '-')}",
                        (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            y += 30
        if len(overlay_names) > 8:
            cv2.putText(frame, f"+{len(overlay_names) - 8} more (see dashboard)",
                        (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

        if not args.no_window:
            cv2.imshow("Fruit Counter (press Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    poller.stop()
    if not args.no_window:
        cv2.destroyAllWindows()
    if args.delete_when_done and args.path and os.path.exists(args.path):
        try:
            os.remove(args.path)
        except OSError:
            pass
    time.sleep(0.5)   # let in-flight detection requests finish
    print("Session complete.")


if __name__ == "__main__":
    main()
