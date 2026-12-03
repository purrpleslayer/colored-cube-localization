import cv2
import numpy as np


# HSV colour ranges for the four target cube colours.
# OpenCV represents Hue from 0-179, and Saturation/Value from 0-255.
# These thresholds are initial estimates and will need tuning with real cubes.
HSV_RANGES = {
    "red": [
        # Red appears at both ends of the hue scale, so two ranges are needed.
        ((0, 100, 40), (10, 255, 255)),
        ((170, 100, 40), (179, 255, 255))
    ],
    "white": [
        # White has low saturation and high brightness, regardless of hue.
        ((0, 0, 180), (179, 60, 255)),
    ],
    "blue": [
        ((95, 80, 30), (135, 255, 255)),
    ],
    "green": [
        ((35, 80, 60), (85, 255, 255)),
    ],
}

# Additional white range for low-light conditions.
WHITE_SHADOW_RANGE = (
    (0, 0, 65),
    (179, 65, 255)
)

# BGR colours used to draw bounding boxes around detected cubes.
# Yellow is used for white cubes so the bounding box is easier to see.
DRAW_COLORS = {
    "red": (0, 0, 255),
    "white": (0, 255, 255),
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
}

def create_color_mask(hsv_image, color):
    # Check that the requested colour is supported.
    if color not in HSV_RANGES:
        raise ValueError(f"Unsupported color: {color}")

    # Start with a black mask that matches the image dimensions.
    mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)

    # Check each HSV range for the selected colour.
    # Red has two ranges so we need to check both.
    for lower, upper in HSV_RANGES[color]:

        # Find pixels within the current HSV range.
        # Matching pixels turn white (255), while the rest stay black (0).
        range_mask = cv2.inRange(
            hsv_image,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8)
        )

        # Combine the matching pixels into a single mask.
        mask = cv2.bitwise_or(mask, range_mask)

    return mask

def clean_mask(mask):
    # Use a small kernel to avoid removing distant cubes.
    kernel = np.ones((3, 3), dtype=np.uint8)

    # Remove isolated white pixels and small noisy regions.
    cleaned_mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    # Fill small gaps in the remaining white regions.
    cleaned_mask = cv2.morphologyEx(
        cleaned_mask, cv2.MORPH_CLOSE, kernel
    )

    return cleaned_mask

def find_color_regions(mask, min_area=500):
    # Find contours in the cleaned binary mask.
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    regions = []

    max_area = mask.shape[0] * mask.shape[1] * 0.1

    for contour in contours:
        area = cv2.contourArea(contour)

        # Reject excessively small or large regions.
        if area < min_area or area > max_area:
            continue

        # Calculate the bounding box.
        x, y, w, h = cv2.boundingRect(contour)

        aspect_ratio = w / h

        if not 0.5 <= aspect_ratio <= 2.0:
            continue

        extent = area / (w * h)

        if extent < 0.5:
            continue

        # Calculate the centre of the bounding box.
        center_x = x + w // 2
        center_y = y + h // 2

        regions.append({
            "bbox": (x, y, w, h),
            "center": (center_x, center_y),
            "area": area,
            "contour": contour
        })

    return regions

def calculate_iou(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    left = max(x1, x2)
    top = max(y1, y2)
    right = min(x1 + w1, x2 + w2)
    bottom = min(y1 + h1, y2 + h2)

    intersection = (
        max(0, right - left) *
        max(0, bottom - top)
    )

    union = w1 * h1 + w2 * h2 - intersection

    return intersection / union if union > 0 else 0

def detect_colored_cubes(bgr_image, min_area=500):
    # Convert the input image from BGR to HSV.
    hsv_image = cv2.cvtColor(
        bgr_image,
        cv2.COLOR_BGR2HSV
    )

    detections = []

    # Process each target color cube.
    for color in HSV_RANGES:
        mask = create_color_mask(hsv_image, color)
        cleaned_mask = clean_mask(mask)

        regions = find_color_regions(cleaned_mask, min_area=min_area)

        # Add the detected colour to each region.
        for region in regions:
            detections.append({
                "color": color,
                **region
            })

    # Additional white detection pass for shadows.
    lower, upper = WHITE_SHADOW_RANGE

    shadow_mask = cv2.inRange(
        hsv_image,
        np.array(lower, dtype=np.uint8),
        np.array(upper, dtype=np.uint8)
    )

    shadow_mask = clean_mask(shadow_mask)

    shadow_regions = find_color_regions(
        shadow_mask,
        min_area=min_area
    )

    for region in shadow_regions:

        # Avoid duplicate white detections.
        duplicate = any(
            detection["color"] == "white"
            and calculate_iou(
                detection["bbox"],
                region["bbox"]
            ) > 0.4
            for detection in detections
        )

        if not duplicate:
            detections.append({
                "color": "white",
                **region
            })

    return detections

def draw_detections(bgr_image, detections):
    # Make a copy of the original image.
    output_image = bgr_image.copy()

    for detection in detections:
        color = detection["color"]
        x, y, w, h = detection["bbox"]
        center_x, center_y = detection["center"]

        # Get the drawing colour for this detection.
        draw_color = DRAW_COLORS[color]

        # Draw the bounding box.
        cv2.rectangle(
            output_image,
            (x,y),
            (x + w, y + h),
            draw_color,
            2
        )

        # Make the label with colour and estimated depth.
        label = color
        depth = detection.get("depth")

        if depth is not None:
            label += f" {depth * 100:.1f} cm"

        # Label the detected colour.
        cv2.putText(
            output_image,
            label,
            (x, max(y - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            draw_color,
            2
        )

        # Mark the center of the detected region.
        cv2.circle(
            output_image,
            (center_x, center_y),
            4,
            draw_color,
            -1
        )

    return output_image