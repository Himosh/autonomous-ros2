import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import torch
import numpy as np
import os
import sys
import time

# ---- NEW: import your custom message ----
from detector_msgs.msg import DetectionData

YOLOV5_PATH = os.path.expanduser('~/ros2_ws/src/yolov5')
sys.path.append(YOLOV5_PATH)

try:
    from models.common import DetectMultiBackend
    from utils.general import non_max_suppression, scale_boxes
    from utils.torch_utils import select_device
except ImportError as e:
    print(f"ERROR: Failed to import YOLOv5 modules: {e}")
    print(f"Tried path {YOLOV5_PATH}. Verify your YOLOv5 clone & deps.")
    sys.exit(1)


class TrafficSignDetector(Node):
    def __init__(self):
        super().__init__('traffic_sign_detector')
        self.get_logger().info('Traffic Sign Detector Node has been started.')

        self.declare_parameter('model_path', 'best.pt')
        self.declare_parameter('confidence_threshold', 0.25)
        self.declare_parameter('iou_threshold', 0.45)

        model_name = self.get_parameter('model_path').get_parameter_value().string_value
        self.conf_threshold = self.get_parameter('confidence_threshold').get_parameter_value().double_value
        self.iou_threshold = self.get_parameter('iou_threshold').get_parameter_value().double_value

        try:
            model_full_path = os.path.join(YOLOV5_PATH, model_name)
            self.device = select_device('')
            self.model = DetectMultiBackend(model_full_path, device=self.device, dnn=False, data=None, fp16=False)
            self.stride, self.names, self.pt = self.model.stride, self.model.names, self.model.pt
            self.model.eval()
            self.get_logger().info(f'YOLOv5 custom model "{model_name}" loaded on device: {self.device}.')
        except Exception as e:
            self.get_logger().error(f'Failed to load YOLOv5 custom model: {e}')
            self.get_logger().error("Ensure PyTorch/torchvision and YOLOv5 requirements are installed.")
            self.get_logger().error(f"YOLOv5 path used: {YOLOV5_PATH}")
            rclpy.shutdown()
            return

        self.bridge = CvBridge()

        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        self.publisher_ = self.create_publisher(
            Image,
            '/traffic_signs/detection_image',
            10
        )
        self.get_logger().info('Subscribing to /camera/image_raw and publishing to /traffic_signs/detection_image')

        # ---- NEW: publisher for the detection messages ----
        self.det_publisher = self.create_publisher(
            DetectionData,
            '/traffic_signs/detections',
            10
        )
        self.get_logger().info('Publishing detection data to /traffic_signs/detections')

    def image_callback(self, msg):
        self.get_logger().debug('Received image frame for traffic sign detection.')
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f'CvBridge conversion error: {e}')
            return

        target_size = (640, 480)
        resized_image = cv2.resize(cv_image, target_size)

        img_rgb = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
        img_chw = np.transpose(img_rgb, (2, 0, 1))
        img_tensor = torch.from_numpy(img_chw).to(self.device).float() / 255.0
        if img_tensor.ndimension() == 3:
            img_tensor = img_tensor.unsqueeze(0)

        t0 = time.time()
        pred = self.model(img_tensor, augment=False, visualize=False)
        t1 = time.time()
        inference_time = (t1 - t0) * 1000.0

        pred = non_max_suppression(
            pred, self.conf_threshold, self.iou_threshold,
            classes=None, agnostic=False, max_det=1000
        )

        annotated_image = cv_image.copy()
        class_counts = {}
        had_detection = False  # ---- NEW: track if anything was published ----

        for i, det in enumerate(pred):
            if det is not None and len(det):
                det[:, :4] = scale_boxes(img_tensor.shape[2:], det[:, :4], annotated_image.shape).round()

                for *xyxy, conf, cls in reversed(det):
                    c = int(cls)
                    label = self.names[c] if self.names else f'class_{c}'
                    class_counts[label] = class_counts.get(label, 0) + 1

                    x1, y1, x2, y2 = map(int, xyxy)
                    color = (0, 255, 0)
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(annotated_image, f'{label} {float(conf):.2f}', (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    # ---- NEW: publish DetectionData for each detection ----
                    msg_out = DetectionData()
                    msg_out.label = label
                    msg_out.confidence = float(conf)
                    msg_out.xmin = int(x1)
                    msg_out.ymin = int(y1)
                    msg_out.xmax = int(x2)
                    msg_out.ymax = int(y2)
                    self.det_publisher.publish(msg_out)
                    had_detection = True

        if class_counts:
            counts_str = ", ".join([f'{count} {name}' for name, count in class_counts.items()])
            self.get_logger().info(f'0: {img_tensor.shape[2]}x{img_tensor.shape[3]} {counts_str}, {inference_time:.1f}ms')
        else:
            self.get_logger().info(f'0: {img_tensor.shape[2]}x{img_tensor.shape[3]} (No detections), {inference_time:.1f}ms')

        # ---- NEW: publish a heartbeat if no detections this frame ----
        if not had_detection:
            msg_out = DetectionData()
            msg_out.label = ""
            msg_out.confidence = 0.0
            msg_out.xmin = -1
            msg_out.ymin = -1
            msg_out.xmax = -1
            msg_out.ymax = -1
            self.det_publisher.publish(msg_out)

        try:
            ros_image_msg = self.bridge.cv2_to_imgmsg(annotated_image, "bgr8")
            ros_image_msg.header = msg.header
            self.publisher_.publish(ros_image_msg)
        except Exception as e:
            self.get_logger().error(f'CvBridge conversion error (to ROS msg): {e}')

def main(args=None):
    rclpy.init(args=args)
    traffic_sign_detector = TrafficSignDetector()
    try:
        rclpy.spin(traffic_sign_detector)
    except KeyboardInterrupt:
        pass
    finally:
        traffic_sign_detector.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
