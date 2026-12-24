# Accident Detection Using CNN and MobileNetV2

## Project Overview
This project uses Deep Learning and Transfer Learning to classify images into two categories:

- **Accident**
- **Non Accident**

A Streamlit web application allows users to upload an image and view the model's prediction.

## Live Demo

Try the application here: [Accident Detection System](https://accident-detection-cnn-bsdglly3ufoabqf4qp2rbw.streamlit.app/)

## Prediction Threshold

The deployed application uses an accident prediction threshold of **55%**, selected based on validation results. A higher threshold may reduce false alarms but can miss some accidents.

## Model Development
Three approaches were experimented with:

1. Custom CNN without data augmentation.
2. MobileNetV2 without data augmentation.
3. MobileNetV2 with data augmentation.

**Selected model:** MobileNetV2 without data augmentation.

### Test Results

| Metric | Result |
|---|---:|
| Test Accuracy | 76% |
| Test ROC-AUC | 0.8204 |

The selected model performed best among the three approaches in this experiment.

## Streamlit Application
The application provides:
- Image upload functionality.
- Image preview.
- Accident / Non Accident prediction.
- Prediction score display.

## Technologies Used
- Python
- TensorFlow / Keras
- CNN
- MobileNetV2
- Transfer Learning
- Streamlit
- NumPy
- Pillow

## Project Structure

```text
accident-detection-cnn/
│
├── app.py
├── requirements.txt
├── README.md
│
└── models/
    └── best_mobilenetv2_without_augmentation.keras
```

## How to Run Locally

1. Clone this repository:

```bash
git clone https://github.com/Khushboo-Soni0920/accident-detection-cnn.git
```

2. Open the project folder:

```bash
cd accident-detection-cnn
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

**Note:** The trained model file must be present inside the `models` folder at the path shown in the project structure.

## Dataset
The project uses the Accident Detection From CCTV Footage dataset obtained from Kaggle. The dataset is not included in this repository.

## Disclaimer
This project is developed for educational and demonstration purposes. The model was evaluated on a limited test dataset and should not be used as a real-world accident detection or emergency response system.
