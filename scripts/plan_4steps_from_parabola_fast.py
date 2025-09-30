#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, numpy as np, pandas as pd, math
from ikpy.chain import Chain
from ikpy.link import URDFLink, OriginLink

# ---------- utilidades geom ----------
def read_centerline(path):
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    P = df[[cols["x"], cols["y"], cols["z"]]].to_numpy(float)
    P = P[~np.isnan(P).any(axis=1)]
    # quitar duplicates
    keep = np.ones(len(P), bool)
    keep[1:] = np.linalg.norm(P[1:]-P[:-1], axis=1) > 1e-9
    return P[keep]

def arclength(P):
    d = np.r_[0.0, np.linalg.norm(P[1:]-P[:-1], axis=1)]
    return np.cumsum(d)

def nearest_s_to_point(P, p):
    # proyección por segmentos + distancia
    best = (1e9, 0.0)
    s = arclength(P)
    for i in range(len(P)-1):
        a, b = P[i], P[i+1]
        ab = b - a
        t = np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-12)
        t = np.clip(t, 0.0, 1.0)
        q = a + t*ab
        d = np.linalg.norm(p - q)
        s_here = s[i] + t*np.linalg.norm(ab)
        if d < best[0]:
            best = (d, s_here)
    return best[1]

def point_at_s(P, s_target):
    s = arclength(P); L = s[-1]
    s_target = float(np.clip(s_target, 0.0, L))
    out = np.zeros(3)
    for k in range(3):
        out[k] = np.interp(s_target, s, P[:,k])
    return out

def tangent_at_s(P, s_target):
    s = arclength(P); L = s[-1]
    s_target = float(np.clip(s_target, 0.0, L))
    # encuentra índice de segmento
    j = np.searchsorted(s, s_target, side="right") - 1
    j = int(np.clip(j, 0, len(P)-2))
    t = P[j+1] - P[j]
    n = np.linalg.norm(t) + 1e-12
    return t / n

def rpy_to_R(roll, pitch, yaw):
    cr, sr = math.cos(roll),  math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw),   math.sin(yaw)
    Rz = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    Ry = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    Rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    return Rz @ Ry @ Rx

def frame_from_forward(fwd, up_hint=np.array([0,0,1.0])):
    f = fwd/np.linalg.norm(fwd)
    u = up_hint/np.linalg.norm(up_hint)
    if abs(np.dot(f,u)) > 0.98:
        u = np.array([0,1,0.0])
    r = np.cross(u, f); r /= max(np.linalg.norm(r),1e-12)
    u2 = np.cross(f, r)
    return np.column_stack([f, r, u2])

# ---------- cadena snake 24-DOF ----------
def make_chain_24dof(n_links, L, phi_deg):
    phi = math.radians(phi_deg)
    def Lk(name, axis, t):
        rot = [0,0,1] if axis=='Z' else [0,1,0]
        try:
            return URDFLink(name=name, origin_translation=list(t),
                            origin_orientation=[0,0,0], rotation=rot, bounds=(-phi,+phi))
        except TypeError:
            try:
                return URDFLink(name=name, translation_vector=list(t),
                                orientation=[0,0,0], rotation=rot)
            except TypeError:
                return URDFLink(name=name, translation=list(t),
                                orientation=[0,0,0], rotation=rot)
    links = [OriginLink()]
    for i in range(n_links):
        links.append(Lk(f"joint_yaw_{i}",   'Z', [0,0,0]))
        links.append(Lk(f"joint_pitch_{i}", 'Y', [L,0,0]))
    chain = Chain(name="snake3d", links=links)
    try:
        chain.active_links_mask = [False] + [True]*(2*n_links)
    except Exception:
        pass
    return chain

def fk_cam_world(chain, q_full, R_wb, t_wb, ee_offset):
    T = chain.forward_kinematics(q_full)
    R_be, p_be = T[:3,:3], T[:3,3]
    p_cam_w = t_wb + R_wb @ (p_be + R_be @ np.array([ee_offset,0,0]))
    return p_cam_w

def ik_to_target(chain, target_w, R_wb, t_wb, R_target_world, q_seed, phi_rad, use_orient=True, max_iter=800):
    p_goal_b = R_wb.T @ (target_w - t_wb)
    R_goal_b = R_wb.T @ R_target_world
    if use_orient:
        try:
            T_goal = np.eye(4); T_goal[:3,:3] = R_goal_b; T_goal[:3,3] = p_goal_b
            q = chain.inverse_kinematics_frame(target=T_goal, initial_position=q_seed, max_iter=max_iter)
        except Exception:
            q = chain.inverse_kinematics(target_position=p_goal_b, initial_position=q_seed, max_iter=max_iter)
    else:
        q = chain.inverse_kinematics(target_position=p_goal_b, initial_position=q_seed, max_iter=max_iter)
    q = q.copy()
    q[1:] = np.clip(q[1:], -phi_rad, +phi_rad)
    return q

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--centerline_csv", required=True)
    ap.add_argument("--n_links", type=int, required=True)
    ap.add_argument("--L", type=float, required=True)
    ap.add_argument("--phi_deg", type=float, required=True)
    ap.add_argument("--ee_offset", type=float, default=0.0)
    ap.add_argument("--base_xyz", type=float, nargs=3, required=True)
    ap.add_argument("--base_rpy", type=float, nargs=3, required=True)
    ap.add_argument("--pitches_rad", required=True,
                    help="12 valores separados por coma (parábola), yaws=0")
    ap.add_argument("--ds", type=float, default=0.08, help="salto de arco para P1,P2,P3 (m)")
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--no_orient", action="store_true", help="no forzar orientación del EE")
    args = ap.parse_args()

    nL, L, phi_deg = args.n_links, args.L, args.phi_deg
    phi_rad = math.radians(phi_deg)

    P = read_centerline(args.centerline_csv)

    # Pose base en mundo
    t_wb = np.array(args.base_xyz, float)
    R_wb = rpy_to_R(*args.base_rpy)

    # ----- P0 desde parábola -----
    pitches = np.array([float(x) for x in args.pitches_rad.split(",")], float)
    assert len(pitches)==nL, "pitches_rad debe tener n_links valores"
    q0 = np.zeros(1+2*nL)
    # yaws 0, pitches según parábola:
    for i in range(nL):
        q0[1+2*i+0] = 0.0
        q0[1+2*i+1] = np.clip(pitches[i], -phi_rad, +phi_rad)

    chain = make_chain_24dof(nL, L, phi_deg)
    p_cam0 = fk_cam_world(chain, q0, R_wb, t_wb, args.ee_offset)

    # localizar s0 y targets s1..s3
    s0 = nearest_s_to_point(P, p_cam0)
    s_targets = [s0 + k*args.ds for k in range(4)]
    targets_w = [point_at_s(P, s) for s in s_targets]
    tangents  = [tangent_at_s(P, s) for s in s_targets]

    # resolver IK para P1..P3 con semilla encadenada
    use_or = not args.no_orient
    q_seed = q0.copy()
    Q = [q0[1:]]  # guardamos sin la "base"
    errs = []
    for k in range(1,4):
        R_tgt_w = frame_from_forward(tangents[k])
        q = ik_to_target(chain, targets_w[k], R_wb, t_wb, R_tgt_w, q_seed, phi_rad, use_orient=use_or)
        p_cam = fk_cam_world(chain, q, R_wb, t_wb, args.ee_offset)
        err = np.linalg.norm(p_cam - targets_w[k])
        errs.append(float(err))
        Q.append(q[1:])
        q_seed = q

    # CSV
    cols = []
    for i in range(nL):
        cols += [f"joint_yaw_{i}", f"joint_pitch_{i}"]
    df = pd.DataFrame(np.vstack(Q), columns=cols)
    df.insert(0, "waypoint", ["P0","P1","P2","P3"])
    df["s_cam_m"] = s_targets
    df.to_csv(args.out_csv, index=False)

    print(f"[OK] Guardado {args.out_csv}")
    for k,e in enumerate([0.0]+errs):
        print(f"  P{k}: error pos cam = {e:.4e} m, s = {s_targets[k]:.3f}")

if __name__ == "__main__":
    main()
