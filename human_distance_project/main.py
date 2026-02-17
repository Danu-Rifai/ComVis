import cv2
from ultralytics import YOLO

# 1. Load model YOLOv8 (versi nano - sangat ringan)
model = YOLO('yolov8n.pt')

# 2. Inisialisasi Kamera (0 adalah default webcam)
cap = cv2.VideoCapture(0)

# focal length kamera
focal_length = 600

histroy_jarak = []
buffer_size = 10

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 3. Jalankan deteksi
    # classes=0 artinya kita hanya ingin mendeteksi "person"
    results = model(frame, classes=0, conf=0.5)
    annotated_frame = results[0].plot()

    for box in results[0].boxes:
        getCoordinat = box.xyxy[0].tolist()
        x1, y1, x2, y2 = getCoordinat

        bahu_in_pixel = int(x2 - x1)
        jarak = 300 / bahu_in_pixel 
        cv2.putText(annotated_frame, f"jarak : {jarak:.2f   } m", (int(x1), int(y1) - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    print(f"lebar bahu di pixel {bahu_in_pixel}")
    # 4. Visualisasikan hasil di layar

    cv2.imshow("Human Detection Test", annotated_frame)

    # Tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()