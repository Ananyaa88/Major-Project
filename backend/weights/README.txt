Place your trained YOLOv8 weights here.

  - Export best.pt from model.py (run on Kaggle, download runs/.../my_model/weights/best.pt).
  - Drop it in THIS folder:  backend/weights/best.pt

When a .pt file is present and you run in inference mode
(set env var ALERT_MODE=inference), the backend will run real
detection on images in the folder pointed to by ALERT_SOURCE_DIR.

Without any weights here, the server runs in simulation mode and
generates realistic demo alerts so the dashboard still works.
