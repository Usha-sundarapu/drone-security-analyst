import cv2
import numpy as np
from pathlib import Path

output = Path("data/test_video.mp4")
output.parent.mkdir(parents=True, exist_ok=True)

width, height, fps = 640, 360, 10
writer = cv2.VideoWriter(
    str(output),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create MP4 video. VideoWriter failed.")

for frame_no in range(60):
    frame = np.full((height, width, 3), (45, 45, 45), dtype=np.uint8)

    cv2.putText(frame, "SIMULATED DRONE SECURITY FOOTAGE",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 2)

    if frame_no < 30:
        cv2.rectangle(frame, (220, 145), (420, 245), (200, 100, 30), -1)
        cv2.putText(frame, "BLUE FORD F150", (225, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        location = "GARAGE"
    else:
        cv2.circle(frame, (320, 175), 25, (180, 180, 180), -1)
        cv2.rectangle(frame, (300, 200), (340, 285), (180, 180, 180), -1)
        cv2.putText(frame, "PERSON AT MAIN GATE", (180, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        location = "MAIN GATE"

    cv2.putText(frame, location, (20, 335),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    writer.write(frame)

writer.release()
print(f"Created test video: {output}")
