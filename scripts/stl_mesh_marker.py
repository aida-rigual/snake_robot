#!/usr/bin/env python3
import argparse
import pathlib
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker

class STLMeshMarker(Node):
    def __init__(self, stl_path, frame, topic, scale, color):
        super().__init__('stl_mesh_marker')
        self.pub = self.create_publisher(Marker, topic, 1)
        self.stl_uri = 'file://' + str(pathlib.Path(stl_path).expanduser())
        self.frame = frame
        self.scale = float(scale)
        self.color = color  # (r,g,b,a) en [0,1]
        self.timer = self.create_timer(0.5, self.publish_once)

    def publish_once(self):
        m = Marker()
        m.header.frame_id = self.frame
        m.ns = "tunnel_mesh"
        m.id = 0
        m.type = Marker.MESH_RESOURCE
        m.action = Marker.ADD
        m.mesh_resource = self.stl_uri
        m.mesh_use_embedded_materials = False  # true si tu STL tiene materiales
        m.scale.x = m.scale.y = m.scale.z = self.scale
        m.color.r, m.color.g, m.color.b, m.color.a = self.color
        self.pub.publish(m)

def main():
    ap = argparse.ArgumentParser(description="Publish an STL as a Marker (MESH_RESOURCE) for RViz.")
    ap.add_argument('--stl', required=True, help='Ruta al STL (absoluta o relativa).')
    ap.add_argument('--frame', default='world', help='Frame en RViz (Fixed Frame).')
    ap.add_argument('--topic', default='/tunnel_mesh', help='Topic del Marker.')
    ap.add_argument('--scale', type=float, default=1.0, help='Escala uniforme del STL.')
    ap.add_argument('--color', nargs=4, type=float, default=[0.85,0.85,0.9,0.8],
                    help='RGBA en [0..1], p.ej. 0.8 0.8 0.9 0.6')
    args = ap.parse_args()

    rclpy.init()
    node = STLMeshMarker(args.stl, args.frame, args.topic, args.scale, tuple(args.color))
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
