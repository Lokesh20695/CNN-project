# Simple CNN App

A simple Convolutional Neural Network (CNN) application for image classification using TensorFlow/Keras. This app demonstrates the complete workflow from model training to inference.

## Features

- **CNN Model Architecture**: 3-layer CNN with convolutional, pooling, and dense layers
- **Training Script**: Complete training pipeline with CIFAR-10 dataset
- **Inference Script**: Make predictions on custom images
- **Visualization**: Training curves and sample image display
- **Model Saving**: Trained model is saved for later use

## Project Structure

```
simple-cnn-app/
├── model.py          # CNN model architecture
├── train.py          # Training script with data loading
├── predict.py        # Inference script for predictions
├── requirements.txt  # Python dependencies
├── README.md         # This file
└── cnn_model.h5      # Trained model (created after training)
```

## Installation

1. Clone or download this project
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the Model

Run the training script to train the CNN on the CIFAR-10 dataset:

```bash
python train.py
```

This will:
- Load and preprocess the CIFAR-10 dataset
- Create and train the CNN model
- Display training progress and accuracy
- Save the trained model as `cnn_model.h5`
- Show training/validation accuracy and loss plots

### 2. Make Predictions

After training, use the prediction script to classify custom images:

```bash
python predict.py
```

Then enter the path to an image file when prompted, or modify the script to use a specific image path.

### 3. View Model Architecture

To see the CNN model architecture:

```bash
python model.py
```

## Model Details

- **Input**: 32x32 RGB images
- **Output**: 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)
- **Architecture**:
  - Conv2D(32, 3x3) + ReLU + MaxPooling2D(2x2)
  - Conv2D(64, 3x3) + ReLU + MaxPooling2D(2x2)
  - Conv2D(64, 3x3) + ReLU
  - Flatten + Dense(64) + ReLU + Dense(10) + Softmax

## Dataset

This app uses the CIFAR-10 dataset, which contains:
- 60,000 32x32 color images
- 10 different classes
- 50,000 training images
- 10,000 test images

## Performance

Expected accuracy on CIFAR-10 test set: ~70-75% (may vary with training epochs and random initialization)

## Customization

### Modify Model Architecture
Edit `model.py` to change:
- Number of convolutional layers
- Filter sizes
- Dense layer sizes
- Activation functions

### Change Dataset
Modify `train.py` to use different datasets by changing the data loading section.

### Adjust Training Parameters
In `train.py`, you can modify:
- Number of epochs
- Batch size
- Learning rate
- Optimizer

## Requirements

- Python 3.7+
- TensorFlow 2.13.0
- NumPy
- Matplotlib
- Pillow
- Scikit-learn

## Troubleshooting

1. **Model not found error**: Make sure to run `train.py` first to create the model file
2. **Memory issues**: Reduce batch size in training script
3. **Import errors**: Ensure all dependencies are installed correctly

## License

This project is for educational purposes. Feel free to modify and use it for learning CNN concepts.
