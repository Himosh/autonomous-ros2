import json
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_msgs.msg import String
from detector_msgs.msg import DetectionData
import yaml

from ament_index_python.packages import get_package_share_directory
import os


@dataclass
class StampedDet:
    t: float            # receipt time (sec)
    label: str
    confidence: float
    xmin: int
    ymin: int
    xmax: int
    ymax: int


def now_sec():
    return time.time()


class MainAgent(Node):
    def __init__(self):
        super().__init__('main_agent')

        # Parameters
        self.declare_parameter('sync_window_ms', 300.0)     # match detections within this window
        self.declare_parameter('frame_width', 640)
        self.declare_parameter('frame_height', 480)
        self.declare_parameter('tick_hz', 20.0)
        self.declare_parameter('scenarios_yaml', '')

        self.sync_window = self.get_parameter('sync_window_ms').get_parameter_value().double_value / 1000.0
        self.FW = int(self.get_parameter('frame_width').get_parameter_value().integer_value or 640)
        self.FH = int(self.get_parameter('frame_height').get_parameter_value().integer_value or 480)
        self.tick_dt = 1.0 / float(self.get_parameter('tick_hz').get_parameter_value().double_value)
        scenarios_yaml_param = self.get_parameter('scenarios_yaml').get_parameter_value().string_value

        # Default YAML path from package share if param is empty
        if scenarios_yaml_param:
            yaml_path = scenarios_yaml_param
        else:
            share = get_package_share_directory('decision_agent')
            yaml_path = os.path.join(share, 'scenarios.yaml')

        # Load scenarios
        try:
            with open(yaml_path, 'r') as f:
                data = yaml.safe_load(f) or {}
            self.scenarios: List[dict] = data.get('scenarios', [])
            self.get_logger().info(f"Loaded {len(self.scenarios)} scenarios from {yaml_path}")
        except Exception as e:
            self.get_logger().error(f"Failed to load scenarios YAML at {yaml_path}: {e}")
            self.scenarios = []

        # Buffers for recent detections
        self.yolo_buf: deque[StampedDet] = deque(maxlen=200)
        self.sign_buf: deque[StampedDet] = deque(maxlen=200)

        qos = QoSProfile(depth=50)
        # Generic objects (person, car, truck) from your YOLOv5 detector
        self.sub_yolo = self.create_subscription(
            DetectionData, '/yolov5/detections', self.cb_yolo, qos)
        # Traffic-sign classes from your traffic sign node
        self.sub_sign = self.create_subscription(
            DetectionData, '/traffic_signs/detections', self.cb_sign, qos)

        # Action publisher (JSON in std_msgs/String for simplicity)
        self.pub_action = self.create_publisher(String, '/agent/actions', 10)

        # Evaluation timer
        self.timer = self.create_timer(self.tick_dt, self.tick)

        self.get_logger().info("MainAgent up: listening to /yolov5/detections and /traffic_signs/detections, publishing /agent/actions")

    # ---------- Subscribers ----------
    def cb_yolo(self, msg: DetectionData):
        self.yolo_buf.append(StampedDet(
            t=now_sec(), label=msg.label, confidence=getattr(msg, 'confidence', 0.0),
            xmin=msg.xmin, ymin=msg.ymin, xmax=msg.xmax, ymax=msg.ymax
        ))

    def cb_sign(self, msg: DetectionData):
        self.sign_buf.append(StampedDet(
            t=now_sec(), label=msg.label, confidence=getattr(msg, 'confidence', 0.0),
            xmin=msg.xmin, ymin=msg.ymin, xmax=msg.xmax, ymax=msg.ymax
        ))

    # ---------- Timer tick ----------
    def tick(self):
        t_now = now_sec()
        yolo_recent = [d for d in self.yolo_buf if (t_now - d.t) <= self.sync_window]
        sign_recent = [d for d in self.sign_buf if (t_now - d.t) <= self.sync_window]

        def best_by_label(dets: List[StampedDet]) -> Dict[str, StampedDet]:
            best = {}
            for d in dets:
                if d.label == "":
                    continue  # ignore heartbeat "no detection"
                if d.label not in best or d.confidence > best[d.label].confidence:
                    best[d.label] = d
            return best

        yolo_best = best_by_label(yolo_recent)
        sign_best = best_by_label(sign_recent)

        best_sc = None
        best_pr = -1
        for sc in self.scenarios:
            if self.match(sc, yolo_best, sign_best):
                pr = int(sc.get('priority', 0))
                if pr > best_pr:
                    best_pr = pr
                    best_sc = sc

        if best_sc is None:
            action = dict(steering_angle=0.0, brake=0.0, acceleration=0.3,
                          scenario="__default__", priority=0)
        else:
            act = best_sc.get('actions', {})
            action = dict(
                steering_angle=float(act.get('steering_angle', 0.0)),
                brake=float(act.get('brake', 0.0)),
                acceleration=float(act.get('acceleration', 0.0)),
                scenario=best_sc.get('name', 'unknown'),
                priority=int(best_sc.get('priority', 0))
            )

        out = String()
        out.data = json.dumps(action)
        self.pub_action.publish(out)

    # ---------- Rule engine ----------
    def match(self, sc: dict, yolo_best: Dict[str, StampedDet], sign_best: Dict[str, StampedDet]) -> bool:
        conds = sc.get('conditions', [])
        for c in conds:
            ctype = c.get('type')

            if ctype == 'traffic_sign':
                label = c.get('value', '')
                if label not in sign_best:
                    return False

            elif ctype == 'object_label':
                label = c.get('value', '')
                if label not in yolo_best:
                    return False

            elif ctype == 'detection_confidence':
                op = c.get('operator', '>')
                thr = float(c.get('value', 0.0))
                max_conf = 0.0
                if yolo_best:
                    max_conf = max(max_conf, max(d.confidence for d in yolo_best.values()))
                if sign_best:
                    max_conf = max(max_conf, max(d.confidence for d in sign_best.values()))
                if not self.cmp(max_conf, op, thr):
                    return False

            elif ctype in ('bbox_center_x', 'bbox_width', 'bbox_height'):
                # choose any available relevant det (prefer signs)
                d = next(iter(sign_best.values()), None) or next(iter(yolo_best.values()), None)
                if d is None:
                    return False

                cx = ((d.xmin + d.xmax) / 2.0) / max(1.0, float(self.FW))
                w = (d.xmax - d.xmin) / max(1.0, float(self.FW))
                h = (d.ymax - d.ymin) / max(1.0, float(self.FH))

                if ctype == 'bbox_center_x':
                    if not self.cmp_range_or_scalar(cx, c):
                        return False
                elif ctype == 'bbox_width':
                    if not self.cmp_range_or_scalar(w, c):
                        return False
                elif ctype == 'bbox_height':
                    if not self.cmp_range_or_scalar(h, c):
                        return False

            elif ctype == 'obstacle_distance':
                # Not wired yet; return False so the rule won’t match
                return False

            else:
                # Unknown condition
                return False

        return True

    def cmp(self, lhs, op, rhs):
        if op == '>':  return lhs >  rhs
        if op == '>=': return lhs >= rhs
        if op == '<':  return lhs <  rhs
        if op == '<=': return lhs <= rhs
        if op == '==': return abs(lhs - rhs) < 1e-6
        if op == '!=': return abs(lhs - rhs) >= 1e-6
        return False

    def cmp_range_or_scalar(self, val, cond):
        op = cond.get('operator', '>')
        if op == 'between':
            lo, hi = cond.get('value', [0.0, 1.0])
            return (val >= float(lo)) and (val <= float(hi))
        else:
            return self.cmp(val, op, float(cond.get('value', 0.0)))


def main(args=None):
    rclpy.init(args=args)
    node = MainAgent()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
