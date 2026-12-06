Place your trained model files here.

════════════════════════════════════════════════════════
 IMAGE / VIDEO DETECTION  (notebook1d5e82f094.ipynb)
════════════════════════════════════════════════════════

File:   poaching_mobilenetv2.keras      ← PRIMARY (use this)
  or:   poaching_custom_cnn.keras       ← fallback if MobileNetV2 isn't available

How to get it:
  1. Open notebook1d5e82f094.ipynb on Kaggle.
  2. Add the required datasets (see the notebook's first markdown cell).
  3. Run all cells — the last cell saves:
         /kaggle/working/export/poaching_mobilenetv2.keras
         /kaggle/working/export/poaching_custom_cnn.keras
  4. Download those files from the Kaggle output panel.
  5. Drop  poaching_mobilenetv2.keras  into THIS folder.

The model classifies frames into three classes:
  0 = wildlife   1 = human   2 = weapon
Thresholds (edit in backend/wildlife_detect.py):
  NB_HUMAN_THR   = 0.50
  NB_WEAPON_THR  = 0.40
  NB_WILDLIFE_THR = 0.60

════════════════════════════════════════════════════════
 AUDIO GUNSHOT DETECTION  (fusion_model.py / audio steps)
════════════════════════════════════════════════════════

File:   audio_cnn.keras

How to get it:
  Run the audio pipeline (run_pipeline.py --from-step 5) or the
  audio_train() function in fusion_model.py.  The file is saved to
  wg_out/audio_cnn.keras — copy it here.

Without this file the server uses a fallback crest-factor transient
detector that works on any .wav file without extra dependencies.

════════════════════════════════════════════════════════
 YOLO OBJECT DETECTION  (model.py / fusion_model.py)
════════════════════════════════════════════════════════

File:   ../backend/weights/best.pt

The YOLOv8 model is only used when the Keras notebook model is NOT
present.  Drop it in  backend/weights/best.pt.
