#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, math, os
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import JointState

def detect_joint_sets(fieldnames):
    yaw_cols   = sorted([c for c in fieldnames if c.startswith("joint_yaw_")],
                        key=lambda s: int(s.split("_")[-1]))
    pitch_cols = sorted([c for c in fieldnames if c.startswith("joint_pitch_")],
                        key=lambda s: int(s.split("_")[-1]))
    if not yaw_cols and not pitch_cols:
        raise RuntimeError("El CSV no contiene columnas joint_yaw_* / joint_pitch_*")
    n_links = max(len(yaw_cols), len(pitch_cols))
    return n_links, yaw_cols, pitch_cols

def build_joint_order(n_links, yaw_cols, pitch_cols, order="yaw_pitch"):
    names = []
    for i in range(n_links):
        y = f"joint_yaw_{i}"
        p = f"joint_pitch_{i}"
        if order == "yaw_pitch":
            if y in yaw_cols:   names.append(y)
            if p in pitch_cols: names.append(p)
        else:  # pitch_yaw
            if p in pitch_cols: names.append(p)
            if y in yaw_cols:   names.append(y)
    return names

class CSVAnglesPublisher(Node):
    def __init__(self, csv_path, topic, hz, hold, repeat,
                 order="yaw_pitch", only_waypoint=None):
        super().__init__('csv_angles_publisher')

        # Leemos CSV
        with open(csv_path, 'r', newline='') as f:
            reader = csv.DictReader(f)
            rows = [r for r in reader]
            fieldnames = reader.fieldnames or []

        if not rows:
            raise RuntimeError("CSV vacío.")

        n_links, yaw_cols, pitch_cols = detect_joint_sets(fieldnames)
        joint_names = build_joint_order(n_links, yaw_cols, pitch_cols, order=order)

        # Filtrado por waypoint si procede
        if "waypoint" in fieldnames and only_waypoint:
            rows = [r for r in rows if (r.get("waypoint") == only_waypoint)]
            if not rows:
                raise RuntimeError(f"No hay filas con waypoint='{only_waypoint}'.")

        # Precompila la secuencia de posiciones (una por fila del CSV)
        seq = []
        for r in rows:
            v = []
            for name in joint_names:
                try:
                    val = float(r.get(name, 0.0))
                except Exception:
                    val = 0.0
                # normaliza NaN
                if math.isnan(val):
                    val = 0.0
                v.append(val)
            seq.append(v)

        self.seq = seq
        self.joint_names = joint_names
        self.hold_ticks = max(1, int(hold * hz))
        self.repeat = repeat
        self.topic = topic
        self.use_joint_state = (topic == "/joint_states")

        if self.use_joint_state:
            self.publisher = self.create_publisher(JointState, topic, 10)
            self.get_logger().info("Publicando sensor_msgs/JointState -> %s" % topic)
        else:
            self.publisher = self.create_publisher(Float64MultiArray, topic, 10)
            self.get_logger().info("Publicando std_msgs/Float64MultiArray -> %s" % topic)

        self.get_logger().info("Orden de juntas (%d): %s" %
                               (len(self.joint_names), ", ".join(self.joint_names)))
        self.get_logger().info("Filas del CSV: %d | hold=%.2fs | hz=%.1f" % (len(self.seq), hold, hz))

        # Índices de reproducción
        self.i_row = 0
        self.i_tick = 0

        self.timer = self.create_timer(1.0/float(hz), self.on_timer)

    def on_timer(self):
        if self.i_row >= len(self.seq):
            if self.repeat:
                self.i_row = 0
                self.i_tick = 0
                self.get_logger().info("Reiniciando secuencia (repeat=True).")
            else:
                self.get_logger().info("Secuencia terminada.")
                self.timer.cancel()
                return

        positions = self.seq[self.i_row]

        if self.use_joint_state:
            msg = JointState()
            msg.name = list(self.joint_names)
            msg.position = list(positions)
            msg.header.stamp = self.get_clock().now().to_msg()
            self.publisher.publish(msg)
        else:
            msg = Float64MultiArray()
            msg.data = list(positions)
            self.publisher.publish(msg)

        self.i_tick += 1
        if self.i_tick >= self.hold_ticks:
            self.i_tick = 0
            self.i_row += 1

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="CSV con columnas waypoint, joint_yaw_i, joint_pitch_i")
    ap.add_argument("--topic", default="/joint_states",
                    help="Topic de salida. '/joint_states' publica JointState; otro topic publica Float64MultiArray.")
    ap.add_argument("--hz", type=float, default=15.0)
    ap.add_argument("--hold", type=float, default=1.0, help="Segundos que se mantiene cada fila del CSV")
    ap.add_argument("--repeat", action="store_true")
    ap.add_argument("--order", choices=["yaw_pitch","pitch_yaw"], default="yaw_pitch",
                    help="Orden de las articulaciones en el vector.")
    ap.add_argument("--only_waypoint", help="Ej: P0, P1... Si no se da, recorre todas las filas del CSV.")
    args = ap.parse_args()

    rclpy.init()
    node = None
    try:
        node = CSVAnglesPublisher(args.csv, args.topic, args.hz, args.hold,
                                  args.repeat, args.order, args.only_waypoint)
        rclpy.spin(node)
    finally:
        if node:
            node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
