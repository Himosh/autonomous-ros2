import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import time

class WebcamPublisher(Node):
    def __init__(self):
        super().__init__('webcam_publisher')
        self.get_logger().info('Webcam Publisher Node has been started.')

        # Declare parameters for camera index, image width, height, and FPS
        self.declare_parameter('camera_index', 4)
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('fps', 30.0)

        # Get parameters
        self.camera_index = self.get_parameter('camera_index').get_parameter_value().integer_value
        self.image_width = self.get_parameter('image_width').get_parameter_value().integer_value
        self.image_height = self.get_parameter('image_height').get_parameter_value().integer_value
        self.fps = self.get_parameter('fps').get_parameter_value().double_value

        # Initialize CvBridge for converting between OpenCV images and ROS Image messages
        self.bridge = CvBridge()

        # Initialize OpenCV VideoCapture
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            self.get_logger().error(f'Could not open video device {self.camera_index}.')
            rclpy.shutdown()
            return

        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.image_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.image_height)
        # It's good practice to try setting FPS, but not all cameras support it precisely
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        # Create a publisher for the raw image topic
        # This topic name should match the one your YOLOv5 detector subscribes to
        self.publisher_ = self.create_publisher(
            Image,
            '/camera/image_raw', # Output topic for raw camera images
            10 # QoS history depth
        )
        self.get_logger().info(f'Publishing webcam feed from index {self.camera_index} to /camera/image_raw at {self.fps} FPS ({self.image_width}x{self.image_height}).')

        # Create a timer to publish images at the desired rate
        self.timer_period = 1.0 / self.fps # seconds
        self.timer = self.create_timer(self.timer_period, self.timer_callback)

    def timer_callback(self):
        # Read a frame from the webcam
        ret, frame = self.cap.read()

        if ret:
            # Convert OpenCV image to ROS Image message
            try:
                # Use the current time for the header timestamp
                timestamp = self.get_clock().now().to_msg()
                ros_image_msg = self.bridge.cv2_to_imgmsg(frame, "bgr8")
                ros_image_msg.header.stamp = timestamp
                ros_image_msg.header.frame_id = 'camera_frame' # Define a frame_id for the camera

                # Publish the image
                self.publisher_.publish(ros_image_msg)
                self.get_logger().debug('Published image frame.')
            except Exception as e:
                self.get_logger().error(f'CvBridge conversion or publishing error: {e}')
        else:
            self.get_logger().warn('Failed to capture image from webcam.')

    def destroy_node(self):
        # Release the camera when the node is destroyed
        if self.cap.isOpened():
            self.cap.release()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    webcam_publisher = WebcamPublisher()
    try:
        rclpy.spin(webcam_publisher)
    except KeyboardInterrupt:
        pass
    finally:
        webcam_publisher.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()