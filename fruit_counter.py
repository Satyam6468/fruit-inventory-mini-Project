"""
Simple Fruit Counter using YOLOv8 + ByteTrack with Backend Integration
----------------------------------------------------------------------
Counts bananas, apples, and oranges as they cross a horizontal line in a video,
and sends an /intake POST request to the FastAPI backend in real-time.
"""

import cv2
import requests
import threading
from ultralytics import YOLO

# ---------------------------------------------------------
# 1. Basic setup
# ---------------------------------------------------------

VIDEO_PATH = "video.mp4"   # change to 0 for webcam
LINE_Y = 300               # y-coordinate of the counting line
API_BASE_URL = "http://127.0.0.1:8000"

# COCO class IDs we care about (values match backend database keys)
FRUIT_CLASSES = {
    46: "banana",
    47: "apple",
    49: "orange",
}

# Load YOLOv8 nano model
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(VIDEO_PATH)

# ---------------------------------------------------------
# 2. Counters, tracking memory & API helper
# ---------------------------------------------------------

fruit_counts = {
    "banana": 0,
    "apple": 0,
    "orange": 0,
}
counted_ids = set()


def send_intake_request(fruit_name: str, quantity: int = 1):
    """Sends stock addition to the backend without blocking the video stream."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/intake",
            json={"fruit": fruit_name, "quantity": quantity},
            timeout=2.0,
        )
        if response.status_code != 200:
            print(f"[API Error] Failed to intake {fruit_name}: {response.text}")
    except requests.exceptions.RequestException as e:
        print(f"[API Error] Backend unreachable: {e}")


def dispatch_intake_async(fruit_name: str, quantity: int = 1):
    thread = threading.Thread(
        target=send_intake_request,
        args=(fruit_name, quantity),
        daemon=True,
    )
    thread.start()


# ---------------------------------------------------------
# 3. Main loop
# ---------------------------------------------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Track objects using ByteTrack
    results = model.track(frame, tracker="bytetrack.yaml", persist=True, verbose=False)
    result = results[0]

    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy()
        track_ids = result.boxes.id.cpu().numpy()

        for box, class_id, track_id in zip(boxes, class_ids, track_ids):
            class_id = int(class_id)
            track_id = int(track_id)

            if class_id in FRUIT_CLASSES:
                fruit_name = FRUIT_CLASSES[class_id]
                x1, y1, x2, y2 = box

                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                # Visual annotations
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
                cv2.putText(
                    frame,
                    fruit_name.capitalize(),
                    (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                # Line crossing trigger
                if cy > LINE_Y and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    fruit_counts[fruit_name] += 1
                    # Fire non-blocking backend update
                    dispatch_intake_async(fruit_name, quantity=1)

    # ---------------------------------------------------------
    # 4. Annotations & HUD
    # ---------------------------------------------------------
    frame_height, frame_width = frame.shape[:2]
    cv2.line(frame, (0, LINE_Y), (frame_width, LINE_Y), (255, 0, 0), 2)

    cv2.putText(frame, f"Apples: {fruit_counts['apple']}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f"Bananas: {fruit_counts['banana']}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f"Oranges: {fruit_counts['orange']}", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Fruit Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------------------------------------------------------
# 5. Cleanup
# ---------------------------------------------------------
cap.release()
cv2.destroyAllWindows()
print("Session complete. Local detection counts:", fruit_counts)