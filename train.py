import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
import numpy as np
from model import create_cnn_model

def load_and_preprocess_data():
    """
    Load and preprocess the CIFAR-10 dataset.
    
    Returns:
        Tuple of (x_train, y_train), (x_test, y_test)
    """
    # Load CIFAR-10 dataset
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    
    # Normalize pixel values to be between 0 and 1
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Convert labels to categorical (one-hot encoding)
    # y_train = to_categorical(y_train, 10)
    # y_test = to_categorical(y_test, 10)
    
    return (x_train, y_train), (x_test, y_test)

def train_model(epochs=3, batch_size=32):
    """
    Train the CNN model on CIFAR-10 dataset.
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size for training
    
    Returns:
        Trained model and training history
    """
    print("Loading and preprocessing data...")
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()
    
    print(f"Training data shape: {x_train.shape}")
    print(f"Test data shape: {x_test.shape}")
    
    # Visualize some sample images (commented out for faster training)
    # visualize_sample_images(x_train, y_train)
    
    # Create the model
    print("Creating CNN model...")
    model = create_cnn_model(input_shape=(32, 32, 3), num_classes=10)
    
    # Train the model
    print("Training the model...")
    history = model.fit(x_train, y_train,
                        batch_size=batch_size,
                        epochs=3,
                        validation_data=(x_test, y_test),
                        verbose=1)
    
    # Evaluate the model
    print("Evaluating the model...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")
    
    # Save the model
    model.save('cnn_model.h5')
    print("Model saved as 'cnn_model.h5'")
    
    return model, history

if __name__ == "__main__":
    # Train the model
    model, history = train_model(epochs=3, batch_size=32)
    print("Training completed successfully!")
    print(f"Model saved as 'cnn_model.h5'")
    print("You can now run: python predict.py")
