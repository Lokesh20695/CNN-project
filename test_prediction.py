import numpy as np
from PIL import Image
import os

def create_test_image():
    """Create a simple test image for testing the CNN."""
    # Create a 32x32 RGB image with a simple pattern
    img_array = np.zeros((32, 32, 3), dtype=np.uint8)
    
    # Create a simple pattern (red square in center)
    img_array[10:22, 10:22] = [255, 0, 0]  # Red square
    img_array[8:12, 8:12] = [0, 255, 0]    # Green corner
    img_array[20:24, 20:24] = [0, 0, 255]  # Blue corner
    
    # Save the image
    img = Image.fromarray(img_array)
    img.save('test_image.png')
    print("Test image created: test_image.png")
    
    return 'test_image.png'

if __name__ == "__main__":
    create_test_image()
