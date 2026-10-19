"""Yaw definition shared by all datasets.

Local frame per image: a = axial axis (depth, compression axis), l = lateral axis, n = a x l (plane normal).
The yaw is the signed angle between the plane normal n and the anatomical axis f (sweep axis of the subject's
straight sweep), both projected onto the plane perpendicular to a, folded to [-90, 90). The sign follows a rotation
Rx(theta) in the local frame (a, l, n); a simulated rotation by +theta increases the yaw by +theta (see selftest).
"""
import numpy as np


def fold90(deg):
    return (deg + 90.0) % 180.0 - 90.0


def pca_axis(points):
    """First principal axis of a point set and its explained variance ratio."""
    c = points - points.mean(0)
    _, s, vt = np.linalg.svd(c, full_matrices=False)
    ev = s ** 2
    return vt[0], ev[0] / ev.sum()


def yaw_deg(a, n, f):
    """Signed yaw [N] (degrees) of normals n [N, 3] w.r.t. axis f [3], measured about axial axes a [N, 3]."""
    fp = f[None, :] - np.einsum('ij,j->i', a, f)[:, None] * a
    fp /= np.linalg.norm(fp, axis=1, keepdims=True)
    s = np.einsum('ij,ij->i', a, np.cross(fp, n))
    c = np.einsum('ij,ij->i', n, fp)
    return fold90(np.degrees(np.arctan2(s, c)))


def rot_about_local_axial(theta_deg):
    t = np.radians(theta_deg)
    return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])


def selftest(a, l, n, f, theta=30.0):
    """Mean and SD of the yaw change caused by a rotation of +theta about the axial axis (expected: theta, 0)."""
    E = np.stack([a, l, n], axis=2)
    E2 = E @ rot_about_local_axial(theta)
    d = fold90(yaw_deg(E2[:, :, 0], E2[:, :, 2], f) - yaw_deg(a, n, f))
    return d.mean(), d.std()
