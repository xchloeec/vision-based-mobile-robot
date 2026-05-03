import time
import threading
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from ultralytics import YOLO


class PersonDetector(Node):
    def __init__(self):
        super().__init__("person_detector")

        self.bridge = CvBridge()
        self.model = YOLO("yolov8n.pt")

        self.color_sub = self.create_subscription(
            Image,
            "/camera/color/image_raw",
            self.color_callback,
            10,
        )
        self.depth_sub = self.create_subscription(
            Image,
            "/camera/depth/image_raw",
            self.depth_callback,
            10,
        )

        self.depth_frame = None
        self.depth_lock = threading.Lock()

        self.frame_count = 0
        self.detect_every_n_frames = 2
        self.last_boxes = []

        self.prev_time = time.time()
        self.fps = 0.0

    def depth_callback(self, msg):
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        with self.depth_lock:
            self.depth_frame = depth.copy()

    def estimate_distance_m(self, box, color_shape):
        with self.depth_lock:
            if self.depth_frame is None:
                return None
            depth = self.depth_frame.copy()

        x1, y1, x2, y2 = box
        color_h, color_w = color_shape[:2]
        depth_h, depth_w = depth.shape[:2]

        sx = depth_w / color_w
        sy = depth_h / color_h

        dx1 = int(x1 * sx)
        dx2 = int(x2 * sx)
        dy1 = int(y1 * sy)
        dy2 = int(y2 * sy)

        box_w = max(1, dx2 - dx1)
        box_h = max(1, dy2 - dy1)

        # Use center region of the person box to avoid background edges.
        cx1 = dx1 + int(box_w * 0.35)
        cx2 = dx1 + int(box_w * 0.65)
        cy1 = dy1 + int(box_h * 0.30)
        cy2 = dy1 + int(box_h * 0.70)

        cx1 = max(0, min(depth_w - 1, cx1))
        cx2 = max(0, min(depth_w, cx2))
        cy1 = max(0, min(depth_h - 1, cy1))
        cy2 = max(0, min(depth_h, cy2))

        roi = depth[cy1:cy2, cx1:cx2]
        if roi.size == 0:
            return None

        valid = roi[np.isfinite(roi)]
        valid = valid[valid > 0]

        if valid.size < 20:
            return None

        distance = float(np.median(valid))

        # Astra depth is usually uint16 in millimeters.
        if depth.dtype == np.uint16 or distance > 20:
            distance /= 1000.0

        return distance

    def color_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        self.frame_count += 1
        run_detection = self.frame_count % self.detect_every_n_frames == 0

        if run_detection:
            results = self.model(
                frame,
                imgsz=416,
                conf=0.4,
                classes=[0],
                verbose=False,
            )

            self.last_boxes = []
            for box in results[0].boxes:
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                distance_m = self.estimate_distance_m(
                    (x1, y1, x2, y2),
                    frame.shape,
                )
                self.last_boxes.append((x1, y1, x2, y2, conf, distance_m))

        for x1, y1, x2, y2, conf, distance_m in self.last_boxes:
            if distance_m is None:
                label = f"person {conf:.2f} dist: --"
            else:
                label = f"person {conf:.2f} {distance_m:.2f}m"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                label,
                (x1, max(24, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            # Mark sampled center region.
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

        now = time.time()
        dt = now - self.prev_time
        self.prev_time = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

        cv2.putText(
            frame,
            f"FPS: {self.fps:.1f}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Astra Pro Person Detection + Distance", frame)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = PersonDetector()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

