import sys
import cv2

from cube_localization.hsv_detector import (
    detect_colored_cubes,
    draw_detections
)


def main():
    image = cv2.imread(sys.argv[1])

    if image is None:
        raise ValueError("Unable to load image")

    detections = detect_colored_cubes(image, min_area=2000)

    for detection in detections:
        print(
            detection["color"],
            detection["bbox"],
            detection["area"]
        )

    output = draw_detections(image, detections)

    cv2.imwrite("detected_cubes.png", output)

    cv2.imshow("Cube Detection", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()