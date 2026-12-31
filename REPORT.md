# Aerial Object Classification: Bird vs Drone
## Final Project Report

**Project scope:** Image classification using a Custom Convolutional Neural Network (CNN) and MobileNetV2 transfer learning.  
**Deployment:** Streamlit image-upload application.  
**Optional extension:** YOLOv8 object detection was not included in this classification-only submission.

---

## 1. Abstract

This project develops an image-classification system to distinguish birds from drones in aerial images. The supplied dataset was organized into separate training, validation, and test splits. Two deep-learning approaches were implemented and compared: a custom CNN trained from scratch and a transfer-learning model based on MobileNetV2 pretrained on ImageNet. Images were resized to 224 × 224 pixels, and training-only augmentation was used to expose the models to variation in orientation, scale, position, and brightness. Both models were evaluated on the held-out test split using accuracy, macro-averaged precision, recall, and F1-score. The supplied run's evaluation files report that MobileNetV2 achieved 99.07% test accuracy and a 99.05% macro F1-score, outperforming the Custom CNN. The selected model and class mapping were packaged with a Streamlit application that accepts an uploaded image and displays the predicted class and confidence.

**Results provenance:** The numerical results in this report are transcribed from the uploaded `model_comparison.csv` and `evaluation_report.json` deployment bundle. They are reported as the outputs supplied with that bundle; they have not been independently reproduced in this document. Keep the executed Colab notebook and its output cells as the primary evidence of the run.

## 2. Problem statement and objectives

The task is to classify each input aerial image into one of two classes:
- **Bird**
- **Drone**

The project objectives were to:
1. Inspect the dataset structure, class distribution, and example images.
2. Prepare a consistent image-input pipeline.
3. Apply data augmentation to training images only.
4. Build and train a Custom CNN.
5. Build and train a MobileNetV2 transfer-learning classifier.
6. Compare both models using held-out test metrics and measured training time.
7. Save the trained models and class-name mapping.
8. provide a simple Streamlit interface for image upload and prediction.

This is an image-level classification task: the model assigns one class to an entire image. It does not return object bounding boxes.

## 3. Dataset description and verification

The classification dataset contains three predefined splits and two class folders. The split was preserved; the test images were not randomly reassigned to training.

| Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Test | 121 | 94 | 215 |
| **Total** | **1,752** | **1,567** | **3,319** |

The training set contains more bird images than drone images, so the classes are not perfectly balanced. The difference is moderate; macro-averaged precision, recall, and F1-score were therefore included alongside accuracy so performance on both classes contributes equally to the summary metrics.

The notebook reads class names from the training directory and checks that the validation and test directories use the same class order. The saved `class_names.json` supplied with the deployment bundle lists the order as `bird`, then `drone`.

The separate Roboflow detection dataset was not used to train these classification models. YOLOv8 object detection was optional and is outside the scope of this report.

## 4. Data preparation and preprocessing

The notebook uses TensorFlow's `image_dataset_from_directory` to load RGB images from the existing train, validation, and test directories. The original split boundaries are retained.

The common model input size is **224 × 224 × 3**. Images are resized to this shape and processed in batches of 32. The input pipeline prefetches batches to improve throughput.

Augmentation is applied within the model to training batches:
- Random horizontal flipping.
- Small random rotations.
- Random zoom.
- Random cropping followed by resizing back to 224 × 224.
- Random translation.
- Random brightness adjustment.

Validation and test datasets are not augmented. This keeps evaluation representative of the supplied images rather than artificially changing the evaluation data.

The Custom CNN applies rescaling by 1/255 inside its model. The MobileNetV2 branch uses the model-specific `mobilenet_v2.preprocess_input` transformation expected by its ImageNet-pretrained weights.

## 5. Model architectures

### 5.1 Custom CNN

The Custom CNN is trained from scratch. It contains four convolutional blocks with 32, 64, 128, and 256 filters. Each block uses two 3 × 3 convolution layers, batch normalization, ReLU activation, max pooling, and dropout. The feature maps are then passed through global average pooling, a 128-unit dense layer, dropout, and a two-unit softmax output layer.

The architecture uses:
- Convolution layers to learn local visual patterns.
- Batch normalization to help stabilize optimization.
- Max pooling to reduce spatial dimensions.
- Dropout to reduce overfitting.
- Global average pooling to reduce the number of parameters before classification.
- Softmax to produce probabilities for bird and drone.

### 5.2 MobileNetV2 transfer learning

MobileNetV2 uses ImageNet-pretrained convolutional features with its original classification head removed. A new classification head is added: global average pooling, dropout, a 128-unit ReLU dense layer, another dropout layer, and a two-class softmax output.

The initial training phase freezes the pretrained MobileNetV2 base and trains the new classification head. The notebook also includes an optional fine-tuning phase that unfreezes only the final portion of the base network, keeps batch-normalization layers frozen, and uses a smaller learning rate.

The saved deployment bundle identifies MobileNetV2 as the selected model. The notebook's model-selection logic selects based on validation accuracy rather than selecting a model from test accuracy.

## 6. Training procedure

Both models are compiled with the Adam optimizer and sparse categorical cross-entropy loss. The notebook defines a maximum of 25 epochs for the Custom CNN and 15 epochs for the initial MobileNetV2 phase. MobileNetV2 fine-tuning, when run, has a separate maximum of 8 epochs.

The training callbacks include:
- **EarlyStopping:** monitors validation loss, stops when it no longer improves, and restores the best weights.
- **ModelCheckpoint:** saves the model with the best validation loss.
- **ReduceLROnPlateau:** reduces the learning rate when validation loss stops improving.

Actual epoch counts depend on early stopping and the execution environment. Training time is measured during each model's training process.

## 7. Evaluation metrics

The final evaluation uses the held-out test split of 215 images. The notebook calculates:
- **Accuracy:** proportion of all test images classified correctly.
- **Macro precision:** average of the two class precision values, weighting bird and drone equally.
- **Macro recall:** average of the two class recall values, weighting both classes equally.
- **Macro F1-score:** average of the two class F1 values.

The notebook also generates a per-class classification report and confusion matrix for each model. The report below transcribes the summary metrics in the supplied evaluation file.

### 7.1 Test-set results

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Test accuracy | 73.49% | **99.07%** |
| Macro precision | 73.36% | **99.19%** |
| Macro recall | 72.29% | **98.94%** |
| Macro F1-score | 72.54% | **99.05%** |
| Training time | 3.29 min | **2.35 min** |

These values are from the supplied `model_comparison.csv` and `evaluation_report.json`. The accuracy values correspond to 158/215 correct predictions for the Custom CNN and 213/215 for MobileNetV2 when expressed as whole-image counts (subject to the displayed metric rounding).

### 7.2 Interpretation

In the supplied results, MobileNetV2 outperformed the Custom CNN on all four reported test metrics. Its macro F1-score was approximately 26.51 percentage points higher. The reported training duration was also approximately 0.94 minutes shorter.

This is consistent with the benefit transfer learning can provide on a moderately sized image dataset: pretrained visual features can provide a useful starting point compared with learning all image features from scratch. The results do not establish that MobileNetV2 will perform equally well on images from every camera, location, weather condition, or deployment environment.

**Confusion matrices and learning curves:** Insert the confusion-matrix figures and training/validation accuracy and loss plots generated by the executed Colab notebook here. These figures were not included in the supplied Streamlit ZIP, so exact cell counts and curve shapes are not asserted in this report.

## 8. Model selection

The supplied evaluation report names **MobileNetV2** as the selected deployment model. The notebook's selection code compares validation accuracy and selects the model with the higher validation accuracy, rather than using test accuracy to choose the winner. The test metrics are then reported as the final comparison.

The selection is supported by the supplied test results, where MobileNetV2 has the higher accuracy, macro precision, macro recall, and macro F1-score. The trained model is saved as `best_model.keras`, and the class order is saved as `class_names.json`.

## 9. Streamlit deployment

A Streamlit application is included in the supplied deployment bundle. It loads:
- `best_model.keras`
- `class_names.json`

The application allows a user to upload a JPG, JPEG, PNG, or WEBP image. It converts the image to RGB, resizes it to 224 × 224, runs the classifier, and displays:
- The uploaded image.
- The predicted class (BIRD or DRONE).
- The predicted class probability as a confidence percentage.
- The probabilities for both classes.

The application correctly describes this value as a model-predicted probability, not a guarantee that the prediction is correct. The app is a classifier interface and does not display bounding boxes.

The uploaded deployment archive includes `app.py`, `best_model.keras`, `class_names.json`, `requirements.txt`, `model_comparison.csv`, and `evaluation_report.json`. The supplied deployment instructions run the app with:

```bash
pip install -r requirements.txt
streamlit run app.py
```

A successful local or hosted launch should be documented with a screenshot of the running application and a sample prediction. The presence of the app files alone is not evidence that the app has been launched and tested in a live environment.

## 10. Limitations and considerations

1. **Dataset scope:** The classifier was trained on the supplied dataset. Performance may change on images from different environments, camera systems, resolutions, or lighting conditions.
2. **Class imbalance:** The training split contains 1,414 bird images and 1,248 drone images. Macro metrics were used to avoid relying on accuracy alone.
3. **Test-set size:** The test set contains 215 images. A small number of changed predictions can affect the reported percentages.
4. **Generalization:** A high score on this test split does not guarantee the same performance on an independent external dataset. External validation would provide stronger evidence of generalization.
5. **Confidence calibration:** Softmax probabilities are not necessarily calibrated probabilities of correctness.
6. **Classification versus detection:** The model predicts one label for an entire image and cannot localize multiple objects. Bounding-box detection would require a separately trained object-detection model such as YOLOv8.
7. **Reproducibility:** Training time depends on hardware, software versions, and runtime conditions. Keep the executed notebook, environment information, and saved artifacts with the submission.

## 11. Conclusion

This project implemented and compared a Custom CNN and a MobileNetV2 transfer-learning classifier for distinguishing birds from drones in aerial images. The supplied evaluation artifacts report that MobileNetV2 achieved 99.07% test accuracy and a 99.05% macro F1-score, compared with 73.49% accuracy and a 72.54% macro F1-score for the Custom CNN. MobileNetV2 was identified as the selected deployment model and packaged in a Streamlit application.

Based on the supplied evaluation outputs, MobileNetV2 is the stronger of the two evaluated classifiers for this dataset. The conclusion is limited to the provided test split; independent external testing would be needed before making broader claims about real-world performance.

## 12. Submission contents

The classification-focused submission should include:
- The executed classification Colab notebook with output cells.
- The trained Custom CNN and MobileNetV2 model files, if required by the instructor and repository limits.
- The selected `best_model.keras` and `class_names.json`.
- `model_comparison.csv` and `evaluation_report.json`.
- Confusion matrices, learning curves, and classification reports generated by the notebook.
- Streamlit `app.py` and `requirements.txt`.
- This completed report and a README with execution instructions.

YOLOv8 was an optional extension and is not claimed as completed in this report.
