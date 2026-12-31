# Aerial Object Classification & Detection — Bird vs Drone

This repository contains two separate workflows:

1. **Required image classification:** Custom CNN and MobileNetV2 transfer learning, evaluated on the provided train/validation/test folders.
2. **YOLOv8 object detection extension:** trains a detector that predicts bounding boxes and classes. Use the separate YOLO notebook.

## Verified supplied data

### Classification dataset
| Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Train | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Test | 121 | 94 | 215 |
| Total | 1,752 | 1,567 | 3,319 |

### Detection dataset
| Split | Images | Label files | Empty labels | Annotated objects |
|---|---:|---:|---:|---:|
| Train | 2,728 | 2,728 | 66 | 3,923 |
| Validation | 448 | 448 | 6 | 663 |
| Test | 224 | 224 | 9 | 273 |
| Total | 3,400 | 3,400 | 81 | 4,859 |

The assignment brief's stated detection counts differ from the uploaded archive counts (brief: 2,662/442/215; uploaded detection data: 2,728/448/224). The uploaded Roboflow README says 3,400 images. The notebooks use the uploaded files as provided and report actual counts. Do not remove images merely to force the expected counts.

The supplied Roboflow `data.yaml` confirms class ID `0 = Bird` and class ID `1 = drone`. The dataset is described as YOLOv8 format, resized to 416×416, with a 50% horizontal-flip augmentation in the exported dataset. The project license stated in the README is CC BY 4.0; retain attribution and verify license terms before redistribution.

## Files
- `Aerial_Object_Classification_Detection_Complete.ipynb` — required Custom CNN + MobileNetV2 classification workflow; evaluation, model comparison, saving and Streamlit packaging.
- `YOLOv8_Bird_Drone_Object_Detection.ipynb` — separate YOLOv8 detector workflow.
- `app.py` — Streamlit image-classification application source. It requires `best_model.keras` and `class_names.json` produced by running the classification notebook.
- `requirements.txt` — Python dependencies.
- `REPORT_TEMPLATE.md` — fill in measured results after running the notebooks.

## Run in Google Colab
1. Upload the classification ZIP when prompted in the classification notebook.
2. Run every cell in order. Use a GPU runtime if available.
3. Save the generated model files, plots, comparison table and evaluation report.
4. For the optional detector, upload `train.zip`, `valid.zip`, and `test.zip` together in the YOLO notebook (or a single parent ZIP).
5. Keep the executed notebook outputs and trained artifacts for submission.

## Streamlit
After running the classification notebook, place `app.py`, `best_model.keras`, and `class_names.json` in one folder. Install dependencies and run:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Important honesty note
No model has been trained by preparing this starter repository. Accuracy, precision, recall, F1, mAP, training time, and the best-performing model must come from actual notebook execution. Do not fill in invented metrics. The notebooks generate the measurements when run in Colab.
