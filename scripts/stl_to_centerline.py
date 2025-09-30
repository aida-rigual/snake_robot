#!/usr/bin/env python3
import argparse, numpy as np, trimesh, networkx as nx
from skimage.morphology import skeletonize_3d

def voxelize_mesh(mesh, pitch=0.02):
    # bounding box
    minv, maxv = mesh.bounds
    dims = np.ceil((maxv - minv) / pitch).astype(int) + 3  # margen
    origin = minv - pitch
    # rasterizado: ocupamos voxels cuyos centros caen dentro del sólido
    grid = np.zeros(dims, dtype=bool)
    # muestreamos centros
    xs = np.arange(dims[0]) * pitch + origin[0]
    ys = np.arange(dims[1]) * pitch + origin[1]
    zs = np.arange(dims[2]) * pitch + origin[2]
    X,Y,Z = np.meshgrid(xs,ys,zs, indexing='ij')
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    inside = mesh.contains(pts).reshape(dims)
    return inside, origin, pitch

def skeleton_longest_path(skel):
    # construimos grafo 26-conexo
    G = nx.Graph()
    idx = np.argwhere(skel)
    index_of = {tuple(p): i for i, p in enumerate(map(tuple, idx))}
    # vecindario 26
    neigh = [(i,j,k) for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1) if not (i==j==k==0)]
    for p in idx:
        pT = tuple(p)
        u = index_of[pT]
        for di,dj,dk in neigh:
            q = (p[0]+di, p[1]+dj, p[2]+dk)
            if q in index_of:
                v = index_of[q]
                if not G.has_edge(u,v):
                    w = np.linalg.norm(np.array([di,dj,dk]))
                    G.add_edge(u,v,weight=w)
    if G.number_of_nodes() == 0:
        raise RuntimeError("Esqueleto vacío")
    # double-sweep para aproximar diámetro geodésico
    a = list(G.nodes())[0]
    dist_a = nx.single_source_dijkstra_path_length(G, a, weight='weight')
    b = max(dist_a, key=dist_a.get)
    dist_b, paths_b = nx.single_source_dijkstra(G, b, weight='weight')
    c = max(dist_b, key=dist_b.get)
    path_idx = paths_b[c]
    return idx[path_idx]  # secuencia de voxels (i,j,k)

def resample_polyline(points_xyz, step):
    # longitud acumulada y remuestreo uniforme
    P = np.asarray(points_xyz, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.insert(np.cumsum(seg), 0, 0.0)
    total = s[-1]
    if total < 1e-9:
        return P
    t = np.arange(0, total+step/2, step)
    t = np.clip(t, 0, total)
    # interp lineal por tramo
    out = []
    j = 0
    for ti in t:
        while j < len(s)-2 and s[j+1] < ti:
            j += 1
        if s[j+1] == s[j]:
            out.append(P[j].copy()); continue
        u = (ti - s[j]) / (s[j+1] - s[j])
        out.append((1-u)*P[j] + u*P[j+1])
    return np.vstack(out)

def main():
    ap = argparse.ArgumentParser(description="Centerline desde STL por skeletonization")
    ap.add_argument("stl_in")
    ap.add_argument("csv_out")
    ap.add_argument("--scale", type=float, default=1.0, help="Escala del STL (ej. 0.001 si está en mm)")
    ap.add_argument("--pitch", type=float, default=0.01, help="Vóxel (m), ej. 0.01 = 1 cm")
    ap.add_argument("--step", type=float, default=0.02, help="Paso de remuestreo (m)")
    args = ap.parse_args()

    mesh = trimesh.load(args.stl_in)
    mesh.apply_scale(args.scale)

    vol, origin, pitch = voxelize_mesh(mesh, args.pitch)
    if vol.sum() == 0:
        raise RuntimeError("El sólido voxelizado está vacío; ajusta --scale o --pitch.")

    skel = skeletonize_3d(vol)   # hueso booleano
    vox_path = skeleton_longest_path(skel)

    # de índices de voxel a coordenadas reales (centros de vóxel)
    xyz = origin + (vox_path + 0.5) * pitch

    # remuestrear a paso uniforme
    xyz_uni = resample_polyline(xyz, args.step)

    # guardar CSV
    import csv
    with open(args.csv_out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["x","y","z"])
        for p in xyz_uni:
            w.writerow([f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}"])
    print(f"OK -> {args.csv_out}  (puntos: {len(xyz_uni)})")

if __name__ == "__main__":
    main()
