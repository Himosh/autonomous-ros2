import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os

class VideoPublisher(Node):
    def __init__(self):
        super().__init__('video_publisher')
        self.get_logger().info('Video Publisher Node has been started.')

        # Declare parameters for video path and looping
        self.declare_parameter('video_path', '/home/himosh/ros2_ws/src/video_1.mp4')
        self.declare_parameter('loop_video', True)

        # Get parameters
        self.video_path = self.get_parameter('video_path').get_parameter_value().string_value
        self.loop_video = self.get_parameter('loop_video').get_parameter_value().bool_value

        # Check if the video file exists
        if not os.path.exists(self.video_path):
            self.get_logger().error(f'Video file not found at: {self.video_path}.')
            rclpy.shutdown()
            return

        self.bridge = CvBridge()
        self.cap = cv2.VideoCapture(self.video_path)

        if not self.cap.isOpened():
            self.get_logger().error(f'Could not open video file: {self.video_path}.')
            rclpy.shutdown()
            return

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.image_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.image_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if self.fps == 0:
            self.get_logger().warn('FPS of video is 0. Defaulting to 30 FPS.')
            self.fps = 30.0

        self.publisher_ = self.create_publisher(
            Image,
            '/camera/image_raw',
            10
        )
        self.get_logger().info(f'Publishing video from {self.video_path} to /camera/image_raw at {self.fps} FPS ({self.image_width}x{self.image_height}).')

        self.timer_period = 1.0 / self.fps
        self.timer = self.create_timer(self.timer_period, self.timer_callback)

    def timer_callback(self):
        ret, frame = self.cap.read()

        if ret:
            try:
                ros_image_msg = self.bridge.cv2_to_imgmsg(frame, "bgr8")
                ros_image_msg.header.stamp = self.get_clock().now().to_msg()
                ros_image_msg.header.frame_id = 'video_frame'
                self.publisher_.publish(ros_image_msg)
            except Exception as e:
                self.get_logger().error(f'CvBridge conversion or publishing error: {e}')
        else:
            self.get_logger().info('End of video reached.')
            if self.loop_video:
                self.get_logger().info('Looping video...')
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                self.get_logger().info('Shutting down node.')
                self.timer.cancel()
                self.destroy_node()

    def destroy_node(self):
        if self.cap.isOpened():
            self.cap.release()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    video_publisher = VideoPublisher()
    try:
        rclpy.spin(video_publisher)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            video_publisher.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()