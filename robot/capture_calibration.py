import cv2
import os

os.makedirs("overhead_photos", exist_ok=True)

cap = cv2.VideoCapture(300)

count = 0
while os.path.exists(f"overhead_photos/photo_{count:03d}.png"):
    count += 1

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    cv2.imshow("Calibration - SPACE: Capture, Q: Quit", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(" "):
        filename = f"overhead_photos/photo_{count:03d}.png"
        if cv2.imwrite(filename, frame):
            print(f"Saved {filename}")
            count += 1
        else:
            print("Failed to save image")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()