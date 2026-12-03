import cv2
import numpy as np


def estimate_depth(depth_image, contour):
    # Create a mask matching the depth image dimensions.
    mask = np.zeros(depth_image.shape, dtype=np.uint8)

    # Fill the detected contour.    
    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)

    # Remove contour edges to reduce background interference.
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)

    # Extract depth measurements within the contour.
    depth_values = depth_image[mask > 0]

    # Remove invalid depth measurements.
    valid_depths = depth_values[
        np.isfinite(depth_values) & (depth_values > 0)
    ]

    # Require sufficient valid depth measurements.
    if valid_depths.size < 10:
        return None

    # Return the median depth in metres.
    return float(np.median(valid_depths))



