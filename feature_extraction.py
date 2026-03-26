import cv2
import numpy as np
from skimage.feature import local_binary_pattern
import os

# --- Configuration ---
# LBP Parameters (Texture)
LBP_RADIUS = 3
LBP_N_POINTS = 8 * LBP_RADIUS # 24 points
LBP_METHOD = 'uniform'

# HSV Histogram Parameters (Color)
HSV_BINS = (8, 8, 8) # Number of bins for Hue, Saturation, and Value

def extract_hsv_features(image):
    """
    Extracts color features from an image using HSV 3D histograms.
    """
    # Convert from BGR (OpenCV default) to HSV
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Calculate 3D histogram for H, S, and V channels
    # Ranges: [0, 180] for Hue, [0, 256] for Saturation and Value in OpenCV
    hist = cv2.calcHist(
        [hsv_image], 
        channels=[0, 1, 2], 
        mask=None, 
        histSize=HSV_BINS, 
        ranges=[0, 180, 0, 256, 0, 256]
    )
    
    # Normalize the histogram (crucial so different image sizes don't skew data)
    cv2.normalize(hist, hist)
    
    # Flatten the 3D array into a 1D feature vector
    return hist.flatten()

def extract_lbp_features(image):
    """
    Extracts texture features from an image using Local Binary Patterns (LBP).
    """
    # Convert image to grayscale for texture analysis
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Compute the LBP representation
    lbp = local_binary_pattern(gray_image, LBP_N_POINTS, LBP_RADIUS, LBP_METHOD)
    
    # Calculate the histogram of the LBP image
    # 'uniform' LBP yields (n_points + 2) distinct values
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    
    # Normalize the histogram
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7) # Add a tiny epsilon to prevent division by zero
    
    return hist

def extract_combined_features(image_path):
    """
    Reads an image and extracts a combined feature vector of HSV and LBP.
    
    Returns:
        numpy.ndarray: A single 1D array containing all features, 
                       or None if the image cannot be read.
    """
    # 1. Read the image
    image = cv2.imread(image_path)
    
    # 2. Safety check: Did the image load correctly?
    if image is None:
        print(f"Warning: Could not read image at {image_path}")
        return None
        
    # Optional: Resize the image to standard dimensions to speed up processing
    image = cv2.resize(image, (224, 224)) 

    # 3. Extract features
    hsv_features = extract_hsv_features(image)
    lbp_features = extract_lbp_features(image)
    
    # 4. Combine into a single 1D numpy array
    combined_features = np.hstack([hsv_features, lbp_features])
    
    return combined_features

# --- Testing the script ---
if __name__ == "__main__":
    # Create a dummy image to test if the pipeline runs without library errors
    dummy_img_path = "test_mango_dummy.jpg"
    cv2.imwrite(dummy_img_path, np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    
    print("Testing feature extraction pipeline...")
    features = extract_combined_features(dummy_img_path)
    
    if features is not None:
        print(f"Success! Extracted a feature vector of length: {len(features)}")
        # Length should be 512 (HSV 8x8x8) + 26 (LBP uniform bins) = 538
        
    # Clean up dummy image
    if os.path.exists(dummy_img_path):
        os.remove(dummy_img_path)