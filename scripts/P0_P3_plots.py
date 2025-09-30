#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patches

# -------------------- IO --------------------
def load_angles(csv_path):
    df = pd.read_csv(csv_path)
    if "waypoint" not in df.columns:
        raise ValueError("El CSV debe tener columna 'waypoint'")
    yaw_cols   = [c for c in df.columns if c.startswith("joint_yaw_")]
    pitch_cols = [c for c in df.columns if c.startswith("joint_pitch_")]
    yaw   = df[yaw_cols].to_numpy(float)   if yaw_cols   else None
    pitch = df[pitch_cols].to_numpy(float) if pitch_cols else None
    waypoints = df["waypoint"].astype(str).tolist()
    return waypoints, yaw, pitch

# -------------------- dibujo --------------------
def draw_arc(ax, center, theta_start, dtheta, r, color, lw=1.4):
    t1 = np.degrees(theta_start)
    t2 = np.degrees(theta_start + dtheta)
    # Arc necesita el orden creciente de ángulos
    arc = patches.Arc(center, width=2*r, height=2*r,
                      angle=0.0, theta1=min(t1, t2), theta2=max(t1, t2),
                      lw=lw, color=color, alpha=0.9)
    ax.add_patch(arc)

def plot_planar(waypoint, ang_row, L, phi_deg, outpng, *,
                title_mode="YAW", base_dir="x",
                scale=1.0, arc_radius=None, fontsize=9, zero_eps=0.01,
                cmap_name="turbo", rotate_deg=0.0):
    """
    title_mode: "YAW" o "PITCH" (solo afecta al título)
    base_dir  : "x" (cadena arranca hacia +X) o "y" (hacia +Y)
    rotate_deg: giro global del esquema (opcional)
    """
    n = len(ang_row)
    if arc_radius is None:
        arc_radius = 0.25 * L

    # dirección inicial
    theta = (0.0 if base_dir == "x" else np.pi/2) + np.deg2rad(rotate_deg)

    # FK plana acumulando ángulos
    P = np.zeros((n+1, 2), float)
    thetas = [theta]
    for i in range(n):
        theta += ang_row[i]
        thetas.append(theta)
        P[i+1] = P[i] + L * np.array([np.cos(theta), np.sin(theta)])

    # colores (degradado continuo)
    cmap = plt.get_cmap(cmap_name)
    C = [cmap(i / max(n-1, 1)) for i in range(n)]

    fig, ax = plt.subplots(figsize=(7,7))
    # segmentos + nodos
    for i in range(n):
        p0, p1 = P[i], P[i+1]
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], "-", lw=5, color=C[i], solid_capstyle="round")
        ax.plot(p0[0], p0[1], "o", ms=4, color=C[i], alpha=0.9)

        # arcos + etiquetas (si |ángulo| suficientemente grande)
        if abs(ang_row[i]) >= zero_eps:
            mid = 0.5 * (p0 + p1)
            tmid = 0.5 * (thetas[i] + thetas[i+1])
            nvec = np.array([-np.sin(tmid), np.cos(tmid)])
            ax.text(mid[0] + 0.03*L*nvec[0],
                    mid[1] + 0.03*L*nvec[1],
                    f"{ang_row[i]:+.2f} rad",
                    ha="center", va="center", fontsize=fontsize, color="k")
            draw_arc(ax, p0, thetas[i], scale*ang_row[i], arc_radius, C[i], lw=1.6)

    ax.plot(P[-1,0], P[-1,1], "o", ms=4, color=C[-1], alpha=0.9)

    # estética
    ax.set_aspect("equal", adjustable="box")
    allx, ally = P[:,0], P[:,1]
    rx = (allx.max()-allx.min()) or L
    ry = (ally.max()-ally.min()) or L
    pad = 0.3*max(rx, ry) + 0.6*(arc_radius)
    ax.set_xlim(allx.min()-pad, allx.max()+pad)
    ax.set_ylim(ally.min()-pad, ally.max()+pad)
    ax.grid(True, alpha=0.25)
    ax.set_xlabel("X (m) — esquema 2D")
    ax.set_ylabel("Y (m)")
    phi_rad = np.deg2rad(phi_deg)
    ax.set_title(f"Cadena plana con {title_mode} (rad) — {waypoint}")
    ax.text(0.02, 0.98, f"límite ±φ = ±{phi_rad:.2f} rad",
            transform=ax.transAxes, ha="left", va="top", fontsize=10, alpha=0.75)

    fig.tight_layout()
    fig.savefig(outpng, dpi=220)
    plt.close(fig)

# -------------------- main --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--L", type=float, required=True)
    ap.add_argument("--phi_deg", type=float, required=True)
    ap.add_argument("--only_waypoint", default="ALL")
    ap.add_argument("--mode", choices=["yaw","pitch"], default="yaw",
                    help="Qué columnas usar del CSV.")
    ap.add_argument("--base_dir", choices=["x","y"], default="x",
                    help="Orientación inicial del esquema (x: +X, y: +Y).")
    ap.add_argument("--rotate_deg", type=float, default=0.0,
                    help="Giro global del esquema en grados.")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--arc_radius", type=float, default=None)
    ap.add_argument("--fontsize", type=int, default=9)
    ap.add_argument("--zero_eps", type=float, default=0.01,
                    help="Umbral |ángulo|<eps para ocultar texto/arco (rad)")
    ap.add_argument("--cmap", default="turbo")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    waypoints, Y_yaw, Y_pitch = load_angles(args.csv)

    # elige serie de ángulos
    if args.mode == "yaw":
        if Y_yaw is None:
            raise RuntimeError("Tu CSV no tiene columnas 'joint_yaw_i'.")
        rows = Y_yaw; label = "YAW"
    else:
        if Y_pitch is None:
            raise RuntimeError("Tu CSV no tiene columnas 'joint_pitch_i'.")
        rows = Y_pitch; label = "PITCH"

    for w, ang_row in zip(waypoints, rows):
        if args.only_waypoint != "ALL" and w != args.only_waypoint:
            continue
        outpng = os.path.join(args.outdir, f"geogebra_{args.mode}_{w}.png")
        plot_planar(w, np.array(ang_row, float),
                    L=args.L, phi_deg=args.phi_deg, outpng=outpng,
                    title_mode=label, base_dir=args.base_dir,
                    scale=args.scale, arc_radius=args.arc_radius,
                    fontsize=args.fontsize, zero_eps=args.zero_eps,
                    cmap_name=args.cmap, rotate_deg=args.rotate_deg)
        print(f"[OK] {w}: {outpng}")

if __name__ == "__main__":
    main()
