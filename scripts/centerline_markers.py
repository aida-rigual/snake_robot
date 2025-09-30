#!/usr/bin/env python3
import argparse
import numpy as np
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point

def load_centerline_points(path):
    # Intenta detectar si hay cabecera con texto (x,y,z,...)
    with open(path, 'r', encoding='utf-8') as f:
        first = f.readline().strip()
    skip = 1 if (len(first) > 0 and not (first[0].isdigit() or first[0] == '-')) else 0
    arr = np.loadtxt(path, delimiter=',', skiprows=skip)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr[:, :3]  # x,y,z

def try_load_clearance_mm(path):
    # Intenta leer 'clearance_mm' o 'clearance_m' de un CSV con cabecera
    try:
        data = np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf-8')
        names = [n.strip() for n in data.dtype.names]
        if 'clearance_mm' in names:
            return np.asarray(data['clearance_mm'], dtype=float)
        if 'clearance_m' in names:
            return np.asarray(data['clearance_m'], dtype=float) * 1000.0
        # compatibilidad con posibles nombres:
        for cand in names:
            if 'clearance' in cand and cand.endswith('_mm'):
                return np.asarray(data[cand], dtype=float)
            if 'clearance' in cand and cand.endswith('_m'):
                return np.asarray(data[cand], dtype=float) * 1000.0
    except Exception:
        pass
    return None  # no hay clearances

class CenterlineMarkers(Node):
    def __init__(self, centerline_csv, analysis_csv, frame_id, thickness, th_mm, sphere_scale):
        super().__init__('centerline_markers')
        self.pub = self.create_publisher(MarkerArray, 'centerline_markers', 10)
        self.frame_id = frame_id
        self.th_mm = th_mm
        self.thickness = thickness
        self.sphere_scale = sphere_scale

        self.P = load_centerline_points(centerline_csv)
        self.clearance_mm = try_load_clearance_mm(analysis_csv) if analysis_csv else None

        self.timer = self.create_timer(0.5, self.publish_once)

    def publish_once(self):
        ma = MarkerArray()

        # LINE_STRIP de la centerline
        line = Marker()
        line.header.frame_id = self.frame_id
        line.ns = "centerline"
        line.id = 0
        line.type = Marker.LINE_STRIP
        line.action = Marker.ADD
        line.scale.x = float(self.thickness)  # grosor línea (m)
        line.color.a = 1.0
        line.color.r = 0.0
        line.color.g = 0.55
        line.color.b = 0.9
        for x, y, z in self.P:
            p = Point()
            p.x, p.y, p.z = float(x), float(y), float(z)
            line.points.append(p)
        ma.markers.append(line)

        # Esferas en puntos con holgura < th_mm (si hay datos)
        if self.clearance_mm is not None:
            idxs = np.where(self.clearance_mm < float(self.th_mm))[0]
            for k, i in enumerate(idxs, start=1):
                sph = Marker()
                sph.header.frame_id = self.frame_id
                sph.ns = "bottlenecks"
                sph.id = k
                sph.type = Marker.SPHERE
                sph.action = Marker.ADD
                sph.pose.position.x = float(self.P[i, 0])
                sph.pose.position.y = float(self.P[i, 1])
                sph.pose.position.z = float(self.P[i, 2])
                sph.scale.x = sph.scale.y = sph.scale.z = float(self.sphere_scale)  # m
                sph.color.a = 1.0
                sph.color.r = 1.0
                sph.color.g = 0.1
                sph.color.b = 0.1
                ma.markers.append(sph)

        self.pub.publish(ma)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--centerline', required=True, help='CSV con columnas x,y,z')
    ap.add_argument('--analysis', default='', help='CSV de análisis con columna clearance_mm (opcional)')
    ap.add_argument('--frame', default='world', help='Frame fijo en RViz (world/base_link/map...)')
    ap.add_argument('--thickness', type=float, default=0.01, help='Grosor línea (m)')
    ap.add_argument('--th_mm', type=float, default=2.0, help='Umbral holgura en mm')
    ap.add_argument('--sphere_scale', type=float, default=0.02, help='Diámetro de esfera (m)')
    args = ap.parse_args()

    rclpy.init()
    node = CenterlineMarkers(args.centerline, args.analysis, args.frame, args.thickness, args.th_mm, args.sphere_scale)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
