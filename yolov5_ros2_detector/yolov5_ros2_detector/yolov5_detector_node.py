import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from ultralytics import YOLO
import numpy as np
import os
from detector_msgs.msg import DetectionData


YOLOV5_PATH = os.path.expanduser('~/ros2_ws/src/yolov5')

class YOLOv5Detector(Node):
    def __init__(self):
        super().__init__('yolov5_detector')
        self.get_logger().info('YOLOv5 Detector Node has been started.')

        self.declare_parameter('model_path', 'yolov5s.pt')
        self.declare_parameter('confidence_threshold', 0.25)

        model_name = self.get_parameter('model_path').get_parameter_value().string_value
        self.conf_threshold = self.get_parameter('confidence_threshold').get_parameter_value().double_value

        try:
            model_full_path = os.path.join(YOLOV5_PATH, model_name)
            if not os.path.exists(model_full_path):
                self.get_logger().error(
                    f'YOLOv5 model file not found at: {model_full_path}. '
                    f'Please check the model_path parameter and ensure the model is downloaded.'
                )
                rclpy.shutdown()
                return
            self.model = YOLO(model_full_path)
            self.get_logger().info(f'YOLOv5 model "{model_name}" loaded successfully.')
        except Exception as e:
            self.get_logger().error(f'Failed to load YOLOv5 model: {e}')
            self.get_logger().error(f'Ensure {model_full_path} is the correct path to your model file.')
            rclpy.shutdown()
            return

        self.bridge = CvBridge()

        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )
        self.get_logger().info('Subscribing to /camera/image_raw and publishing to /yolov5/detection_image')

        self.publisher_ = self.create_publisher(
            Image,
            '/yolov5/detection_image',
            10
        )

        self.detection_publisher = self.create_publisher(
            DetectionData,
            '/yolov5/detections',
            10
        )
        self.get_logger().info('Publishing detection data to /yolov5/detections')

    def image_callback(self, msg):
        self.get_logger().debug('Received image frame.')
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f'CvBridge conversion error: {e}')
            return

        try:
            results_list = self.model(cv_image, conf=self.conf_threshold, verbose=False)
        except Exception as e:
            self.get_logger().error(f'YOLO inference error: {e}')
            return

        had_detection = False
        annotated_image = cv_image

        if results_list:
            result = results_list[0]
            try:
                annotated_image = result.plot()
            except Exception:
                annotated_image = cv_image

            boxes = getattr(result, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    try:
                        cls_id = int(box.cls)
                        conf = float(box.conf)
                        label = self.model.names.get(cls_id, str(cls_id))

                        xyxy = box.xyxy[0].tolist()  # [xmin, ymin, xmax, ymax]
                        xmin, ymin, xmax, ymax = [int(v) for v in xyxy]

                        det = DetectionData()
                        det.label = label
                        det.confidence = conf
                        det.xmin = xmin
                        det.ymin = ymin
                        det.xmax = xmax
                        det.ymax = ymax

                        self.detection_publisher.publish(det)
                        had_detection = True
                    except Exception as e:
                        self.get_logger().warn(f'Error parsing/publishing a box: {e}')
            else:
                self.get_logger().debug('No boxes in result.')
        else:
            self.get_logger().debug('Model returned empty results list.')

        # Always publish a "no detection" heartbeat if nothing matched this frame
        if not had_detection:
            det = DetectionData()
            det.label = ""
            det.confidence = 0.0
            det.xmin = det.ymin = det.xmax = det.ymax = -1
            self.detection_publisher.publish(det)

        try:
            ros_image_msg = self.bridge.cv2_to_imgmsg(annotated_image, "bgr8")
            ros_image_msg.header = msg.header
            self.publisher_.publish(ros_image_msg)
        except Exception as e:
            self.get_logger().error(f'CvBridge conversion error (to ROS msg): {e}')


def main(args=None):
    rclpy.init(args=args)
    yolov5_detector = YOLOv5Detector()
    rclpy.spin(yolov5_detector)
    yolov5_detector.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
