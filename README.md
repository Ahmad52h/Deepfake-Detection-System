# Deepfake Detection System

A computer vision project with a Gradio interface for scoring videos as real or manipulated. The app samples frames, crops faces, and feeds a sequence of face crops to a trained TensorFlow/Keras model.

## How it works

1. **Sample the video.** OpenCV examines every third frame until the app collects 10 usable face crops.
2. **Find faces.** MTCNN detects faces in sampled frames. The app resizes each crop to 224 × 224 pixels.
3. **Score the sequence.** EfficientNetB0 extracts visual features from each crop, and an LSTM classifies the sequence. A model score of 0.5 or higher is labeled as manipulated.

## Run the demo

```bash
git clone https://github.com/Ahmad52h/Deepfake-Detection-System.git
cd Deepfake-Detection-System
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio and upload a short video with a clearly visible face. The demo uses the bundled `cloud_deepfake_model_autosave.h5` checkpoint. It reports when it cannot collect enough valid crops.

## Training and evaluation

The [training notebook](Deepfake_Model_Training.ipynb) shows how videos were downloaded and processed, how face sequences were assembled, and how the model was trained and checkpointed. To run the Kaggle download cell in Colab, provide `KAGGLE_API_TOKEN` through Colab Secrets and enable notebook access to that secret.

The output is a model prediction. Its score depends on the input video and the model’s training data.
