import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

class CNNPredictor:
    def __init__(self, model_path='cnn_model.h5'):
        """
        Initialize the CNN predictor with a trained model.
        
        Args:
            model_path: Path to the saved model file
        """
        self.model_path = model_path
        self.model = None
        self.class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                           'dog', 'frog', 'horse', 'ship', 'truck']
        
        # Load the model
        self.load_model()
    
    def load_model(self):
        """Load the trained CNN model."""
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"Model loaded successfully from {self.model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Please make sure the model file exists and train the model first.")
    
    def preprocess_image(self, image_path, target_size=(32, 32)):
        """
        Preprocess an image for prediction.
        
        Args:
            image_path: Path to the image file
            target_size: Target size for resizing (height, width)
        
        Returns:
            Preprocessed image array
        """
        try:
            # Load and resize image
            img = Image.open(image_path)
            img = img.resize(target_size)
            
            # Convert to numpy array and normalize
            img_array = np.array(img)
            img_array = img_array.astype('float32') / 255.0
            
            # Add batch dimension
            img_array = np.expand_dims(img_array, axis=0)
            
            return img_array
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None
    
    def predict_single_image(self, image_path):
        """
        Make prediction on a single image.
        
        Args:
            image_path: Path to the image file
        
        Returns:
            Tuple of (predicted_class, confidence_score)
        """
        if self.model is None:
            print("Model not loaded. Cannot make predictions.")
            return None, None
        
        # Preprocess the image
        processed_image = self.preprocess_image(image_path)
        if processed_image is None:
            return None, None
        
        # Make prediction
        predictions = self.model.predict(processed_image)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        predicted_class = self.class_names[predicted_class_idx]
        
        return predicted_class, confidence
    
    def predict_and_visualize(self, image_path):
        """
        Make prediction and visualize the result.
        
        Args:
            image_path: Path to the image file
        """
        if not os.path.exists(image_path):
            print(f"Image file not found: {image_path}")
            return
        
        # Make prediction
        predicted_class, confidence = self.predict_single_image(image_path)
        
        if predicted_class is None:
            return
        
        # Display the image with prediction
        img = Image.open(image_path)
        
        plt.figure(figsize=(8, 6))
        plt.imshow(img)
        plt.title(f'Prediction: {predicted_class}\nConfidence: {confidence:.2%}')
        plt.axis('off')
        plt.show()
        
        print(f"Predicted class: {predicted_class}")
        print(f"Confidence: {confidence:.2%}")

def main():
    """Main function to run predictions."""
    # Initialize predictor
    predictor = CNNPredictor()
    
    # Check if model is loaded
    if predictor.model is None:
        print("Cannot proceed without a trained model.")
        print("Please run train.py first to train and save the model.")
        return
    
    # Example usage with a test image
    print("CNN Image Classifier")
    print("=" * 50)
    
    # You can modify this to use your own image path
    image_path = input("Enter the path to an image file (or press Enter to use a test example): ").strip()
    
    if not image_path:
        print("No image path provided. Please provide a valid image path.")
        print("Example: python predict.py path/to/your/image.jpg")
        return
    
    # Make prediction and visualize
    predictor.predict_and_visualize(image_path)

if __name__ == "__main__":
    main()
