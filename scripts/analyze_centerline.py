#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analiza una centerline contra una malla STL:
- Carga centerline (CSV con o sin cabecera; columnas x,y,z en metros).
- Calcula s (longitud acumulada), curvatura (1/m) y radio 1/kappa.
- Estima radio local del túnel como distancia euclídea a la superficie de la malla (trimesh).
- Calcula holgura para un diámetro de robot dado.
- Exporta CSV detallado + TXT resumen.

Uso de ejemplo:
  python analyze_centerline.py \
    /ruta/a/madriguera.stl \
    $HOME/centerline_F2.csv \
    --robot_diam 30 \
    --th_mm 2 \
    --out_csv $HOME/centerline_F2_analysis.csv \
    --summary_txt $HOME/centerline_F2_summary.txt
"""

import os
import math
import argparse
import numpy as np
import trimesh

# ---- intenta usar SciPy para suavizar curvatura (opcional) ----
try:
    from scipy.signal import savgol_filter
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def load_centerline(path):
    """
    Carga CSV de centerline.
    Acepta:
      - Con cabecera: x,y,z  (o X,Y,Z)
      - Sin cabecera: 3 columnas
    Unidades esperadas: metros.
    """
    try:
        data = np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding=None)
        names = [n.lower() for n in data.dtype.names]
        # Detecta columnas x,y,z
        def pick(name):
            if name in names:
                return data[name]
            # permite variantes por si el CSV tiene otros nombres
            for cand in ['x', 'x_m', 'px', 'cx']:
                if cand in names:
                    return data[cand]
            raise KeyError
        x = pick('x'); y = pick('y'); z = pick('z')
        P = np.column_stack([x, y, z]).astype(float)
    except Exception:
        # Sin cabecera
        P = np.loadtxt(path, delimiter=',', dtype=float)
        if P.ndim == 1 or P.shape[1] < 3:
            raise ValueError(f"CSV {path} debe tener al menos 3 columnas (x,y,z).")
        P = P[:, :3]
    return P


def arclength(P):
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    return s


def curvature_from_centerline(P, s, smooth=False, win=11, poly=2):
    """
    Curvatura geométrica: kappa = |dT/ds|, con T = dP/ds / |dP/ds|.
    Usa gradiente numérico respecto a s.
    """
    # dP/ds
    dPds = np.column_stack([np.gradient(P[:, i], s) for i in range(3)])
    # T
    nrm = np.linalg.norm(dPds, axis=1, keepdims=True) + 1e-12
    T = dPds / nrm
    # dT/ds
    dTds = np.column_stack([np.gradient(T[:, i], s) for i in range(3)])
    kappa = np.linalg.norm(dTds, axis=1)

    if smooth and _HAS_SCIPY and len(kappa) >= win and win % 2 == 1:
        try:
            kappa = savgol_filter(kappa, window_length=win, polyorder=poly, mode='interp')
        except Exception:
            pass

    radius = np.where(kappa > 1e-9, 1.0 / kappa, np.inf)
    return kappa, radius


def local_radius_to_mesh(mesh, P):
    """
    Devuelve el radio local del túnel en cada punto de la centerline.
    Es la distancia mínima a la superficie del STL (en metros).
    """
    import numpy as np
    import trimesh

    # 1) Intento: función de módulo (presente en muchas versiones)
    try:
        from trimesh.proximity import closest_point  # devuelve (points, distances, tri_id)
        _, dist, _ = closest_point(mesh, P)
        return np.asarray(dist).astype(float)

    except Exception:
        # 2) Intento: API alternativa en el objeto ProximityQuery
        try:
            pq = trimesh.proximity.ProximityQuery(mesh)
            # Algunas versiones tienen .nearest(points) -> (points, distances, tri_id)
            if hasattr(pq, 'nearest'):
                _, dist, _ = pq.nearest(P)
                return np.asarray(dist).astype(float)
            # Otras tienen .on_surface(points) -> (points, distances)
            if hasattr(pq, 'on_surface'):
                _, dist = pq.on_surface(P)
                return np.asarray(dist).astype(float)
        except Exception:
            pass

        # 3) Último recurso: distancia con signo y tomamos el valor absoluto.
        #    Si el centroide está dentro de un túnel watertight, signed_distance es negativo.
        try:
            from trimesh.proximity import signed_distance
            dist = np.abs(signed_distance(mesh, P))
            return np.asarray(dist).astype(float)
        except Exception as e:
            raise RuntimeError(
                "No se pudo calcular la distancia centrolinea-superficie con la "
                "API de trimesh disponible. Actualiza trimesh o instala rtree."
            ) from e



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stl_path', help='Malla STL de la madriguera (watertight, unidades en m)')
    ap.add_argument('centerline_csv', help='CSV con x,y,z (m); con o sin cabecera')
    ap.add_argument('--robot_diam', type=float, default=30.0,
                    help='Diámetro del robot en mm (default 30)')
    ap.add_argument('--th_mm', type=float, default=2.0,
                    help='Umbral de holgura deseada en mm (default 2)')
    ap.add_argument('--smooth_curv', action='store_true',
                    help='Suavizar curvatura (requiere SciPy)')
    ap.add_argument('--out_csv', default=None, help='CSV de salida detallado')
    ap.add_argument('--summary_txt', default=None, help='Resumen TXT de salida')
    args = ap.parse_args()

    # Carga datos
    P = load_centerline(args.centerline_csv)
    mesh = trimesh.load(args.stl_path, force='mesh')
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(g for g in mesh.dump().geometry.values()))
    if not mesh.is_watertight:
        print("[ADVERTENCIA] La malla NO es watertight. Los radios locales pueden ser poco fiables.")

    # Geometría de la curva
    s = arclength(P)
    kappa, R_curve = curvature_from_centerline(P, s, smooth=args.smooth_curv)

    # Radio local de túnel (distancia a superficie)
    R_tunnel = local_radius_to_mesh(mesh, P)  # metros

    # Holgura con diámetro de robot
    robot_diam_mm = float(args.robot_diam)
    clearance_mm = 2.0 * R_tunnel * 1000.0 - robot_diam_mm

    # Métricas globales
    L = float(s[-1])
    min_clear = float(np.min(clearance_mm))
    pct_ok = float(np.mean(clearance_mm >= args.th_mm) * 100.0)
    kappa_max = float(np.max(kappa))
    R_min = float(np.min(np.where(np.isfinite(R_curve), R_curve, np.inf)))

    # Guarda CSV detallado
    if args.out_csv:
        arr = np.column_stack([
            s, P[:, 0], P[:, 1], P[:, 2],
            R_tunnel,             # radius_m (del túnel)
            clearance_mm,
            kappa                 # curvature_1pm
        ])
        header = 's_m,x_m,y_m,z_m,radius_m,clearance_mm,curvature_1pm'
        np.savetxt(args.out_csv, arr, delimiter=',', header=header, comments='')
        print(f"[OK] Guardado CSV: {args.out_csv}")

    # Escribe resumen
    summary = (
        f"Longitud centerline: {L:.3f} m\n"
        f"Robot Ø = {robot_diam_mm:.1f} mm  (r = {robot_diam_mm/2.0:.1f} mm)\n"
        f"Holgura mínima: {min_clear:.1f} mm  (umbral {args.th_mm:.1f} mm)\n"
        f"Porcentaje puntos con holgura >= {args.th_mm:.1f} mm: {pct_ok:.1f}%\n"
        f"Curvatura máxima: {kappa_max:.3f} 1/m  → radio mínimo ≈ {1.0/kappa_max:.3f} m\n"
    )
    print("\n" + summary)
    if args.summary_txt:
        with open(args.summary_txt, 'w', encoding='utf-8') as f:
            f.write(summary)
        print(f"[OK] Guardado resumen: {args.summary_txt}")


if __name__ == '__main__':
    main()
