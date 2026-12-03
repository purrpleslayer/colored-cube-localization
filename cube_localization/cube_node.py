import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CompressedImage
from cv_bridge import CvBridge

from cube_localization.hsv_detector import (
    detect_colored_cubes,
    draw_detections
)

class CubeNode(Node):

    def __init__(self):
        super().__init__("cube_node")

        self.bridge = CvBridge()

        # Configurable ROS parameters.
        self.declare_parameter(
            "rgb_topic",
            "/zed/zed_node/rgb/color/rect/image"
        )

        self.declare_parameter("min_area", 50)

        rgb_topic = self.get_parameter("rgb_topic").value

        # Subscribe to ZED RGB stream.
        self.image_sub = self.create_subscription(
            Image,
            rgb_topic,
            self.image_callback,
            qos_profile_sensor_data
        )

        # Publish annotated images for local visualisation.
        self.image_pub = self.create_publisher(
            Image,
            "cube_localization/debug_image",
            qos_profile_sensor_data
        )

        self.compressed_pub = self.create_publisher(
            CompressedImage,
            "cube_localization/debug_image/compressed",
            qos_profile_sensor_data
        )

        self.get_logger().info("Cube detection node started")
        self.get_logger().info(f"Subscribed to {rgb_topic}")

    def image_callback(self, msg):

        # Convert the ROS image to OpenCV BGR format.
        bgr_image = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding="bgr8"
        )

        min_area = self.get_parameter("min_area").value

        # Run the existing HSV detector.
        detections = detect_colored_cubes(
            bgr_image,
            min_area=min_area
        )

        # Draw bounding boxes and colour labels.
        output_image = draw_detections(
            bgr_image,
            detections
        )

        # Publish the annotated image.
        output_msg = self.bridge.cv2_to_imgmsg(
            output_image,
            encoding="bgr8"
        )

        output_msg.header = msg.header
        self.image_pub.publish(output_msg)

        # Publish a compressed JPEG for remote viewing.
        compressed_msg = self.bridge.cv2_to_compressed_imgmsg(
            output_image,
            dst_format="jpg"
        )

        compressed_msg.header = msg.header
        self.compressed_pub.publish(compressed_msg)

def main(args=None):
    rclpy.init(args=args)

    node = CubeNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()
