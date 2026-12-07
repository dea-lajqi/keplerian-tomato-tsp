#!/usr/bin/env python3
"""Independent Medium deadline-search prototype.

Requires NumPy and Numba. Uses the existing project's float64 Lambert kernel
(ported from its CUDA device code to CPU). Candidate generation is NOT official
ESA/PyKEP validation. Run the project's main.py with --require-strict separately.

Modes:
  corridor: all geometrically admissible orders within a fixed all-normal block,
      exact only relative to the sampled, successfully evaluated event set,
      fixed boundary targets, finite maximum flight duration and seed anchors.
  suffix: backward beam reconstruction of terminal high and low bands at a
      fixed deadline. Beam pruning and bounded event windows are heuristic.
  join: reconstruct suffix, then exact sampled backward corridor; report prefix gap
      or join the two to the unchanged prefix if their clocks are compatible. Assumes current route has
      the 20/50/20/71/20 shell pattern and boundary target at path position 138.

No changes to the repository or existing solution records. Output must be new.
"""
import argparse, time, sys
from decimal import Decimal
import numpy as np, json, math
from numba import njit
from pathlib import Path
MU=4.9048695e12
DAY=86400.0
@njit(cache=True)
def _time_of_flight(x, lam, rev):
    # Izzo's Lancaster, Lagrange and near-parabolic Battin expressions.
    # Reference: github.com/esa/pykep/blob/v2.6.4/src/lambert_problem.cpp
    e = x * x - 1.0
    y = math.sqrt(1.0 + lam * lam * e)
    eta = y - lam * x
    if abs(x - 1.0) < .01:
        z = (1.0 - lam - x * eta) * .5
        term, series = 1.0, 1.0
        for k in range(64):
            term *= (3.0 + k) * z / (2.5 + k)
            series += term
            if abs(term) <= 1.e-13:
                break
        extra = rev * math.pi / abs(e)**1.5 if rev else 0.0
        return (eta * eta * eta * (4.0 / 3.0) * series + 4.0 * lam * eta) * .5 + extra
    if abs(x - 1.0) < .20:
        f = math.sqrt(abs(e))
        a = 1.0 / (2.0 * f * f * f)
        if e < 0.0:
            alpha, beta = 2.0 * math.acos(x), 2.0 * math.asin(lam * f)
            return a * (alpha - math.sin(alpha) - beta + math.sin(beta) + 2.0 * rev * math.pi)
        alpha, beta = 2.0 * math.acosh(x), 2.0 * math.asinh(lam * f)
        return a * (math.sinh(alpha) - alpha - math.sinh(beta) + beta)
    f = math.sqrt(abs(e))
    g = x * y - lam * e
    if e < 0.0:
        angle = rev * math.pi + math.acos(min(1.0, max(-1.0, g)))
    else:
        angle = math.log(f * eta + g)
    return (x - lam * y - angle / f) / e


@njit(cache=True)
def _derivatives(x, lam, t):
    den = 1.0 - x * x
    l2 = lam * lam
    l3 = l2 * lam
    y = math.sqrt(1.0 - l2 * den)
    y3 = y * y * y
    dt = (3.0 * t * x - 2.0 + 2.0 * l3 * x / y) / den
    ddt = (3.0 * t + 5.0 * x * dt + 2.0 * (1.0 - l2) * l3 / y3) / den
    dddt = (7.0 * x * ddt + 8.0 * dt - 6.0 * (1.0 - l2) * l2 * l3 * x / (y3 * y * y)) / den
    return dt, ddt, dddt


@njit(cache=True)
def _root(target, lam, rev, x):
    for _ in range(20):
        if not math.isfinite(x) or x <= -1.0 or (rev and x >= 1.0):
            return math.nan
        t = _time_of_flight(x, lam, rev)
        err = t - target
        if abs(err) < 5.e-13 * max(1.0, target):
            return x
        if x == 1.0:
            x += 1.e-8
            continue
        dt, ddt, dddt = _derivatives(x, lam, t)
        den = dt * (dt * dt - err * ddt) + dddt * err * err / 6.0
        if den == 0.0:
            return math.nan
        step = err * (dt * dt - err * ddt * .5) / den
        x -= step
    if x > -1.0 and (rev == 0 or x < 1.0):
        if abs(_time_of_flight(x, lam, rev) - target) < 2.e-10 * max(1.0, target):
            return x
    return math.nan


@njit(cache=True)
def _impulses(x, lam, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2):
    y = math.sqrt(1.0 - lam * lam * (1.0 - x * x))
    radial = lam * y - x
    correction = rho * (lam * y + x)
    transverse = gamma * sigma * (y + lam * x)
    a = gamma * (radial - correction) / r1 - u1
    b = transverse / r1 - v1
    c = -gamma * (radial + correction) / r2 - u2
    d = transverse / r2 - v2
    return math.sqrt(a*a + b*b + w1*w1) + math.sqrt(c*c + d*d + w2*w2)


@njit(cache=True)
def _sense(target, lam, limit, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2):
    t0 = math.acos(lam) + lam * math.sqrt(1.0 - lam * lam)
    t1 = (2.0 / 3.0) * (1.0 - lam**3)
    revs = int(target / math.pi)
    if 0 < revs <= limit and target < t0 + revs * math.pi:
        # Only the highest candidate count needs a minimum-time test.
        x = 0.0
        converged = False
        for _ in range(16):
            dt, ddt, dddt = _derivatives(x, lam, _time_of_flight(x, lam, revs))
            den = ddt * ddt - .5 * dt * dddt
            if den == 0.0:
                break
            step = dt * ddt / den
            x -= step
            if x <= -1.0 or x >= 1.0 or not math.isfinite(x):
                break
            if abs(step) < 1.e-13:
                converged = True
                break
        if not converged:
            return math.nan, -1
        gap = target - _time_of_flight(x, lam, revs)
        if abs(gap) < 1.e-10:
            return math.nan, -1  # Coalescing roots are ambiguous at this precision.
        if gap < 0.0:
            revs -= 1
    revs = min(revs, limit)
    if target >= t0:
        x = -(target - t0) / (target - t0 + 4.0)
    elif target <= t1:
        x = 1.0 + t1 * (t1 - target) / (.4 * (1.0 - lam**5) * target)
    else:
        x = (target / t0)**(math.log(2.0) / math.log(t1 / t0)) - 1.0
    x = _root(target, lam, 0, x)
    if not math.isfinite(x):
        return math.nan, -1
    best = _impulses(x, lam, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2)
    for rev in range(1, revs + 1):
        for branch in range(2):
            ratio = ((rev + 1) * math.pi / (8.0 * target) if branch == 0 else
                     8.0 * target / (rev * math.pi))
            guess = ratio**(2.0 / 3.0)
            x = _root(target, lam, rev, (guess - 1.0) / (guess + 1.0))
            if not math.isfinite(x):
                return math.nan, -1
            best = min(best, _impulses(x, lam, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2))
    return best, 2 * revs + 1


@njit(cache=True)
def _transfer(a, b, seconds, limit, screening_cap):
    x, y, z = a[0], a[1], a[2]
    u, v, w = b[0], b[1], b[2]
    r1, r2 = math.sqrt(x*x+y*y+z*z), math.sqrt(u*u+v*v+w*w)
    dx, dy, dz = x-u, y-v, z-w
    chord = math.sqrt(dx*dx + dy*dy + dz*dz)
    x, y, z = x/r1, y/r1, z/r1
    u, v, w = u/r2, v/r2, w/r2
    hx, hy, hz = y*w-z*v, z*u-x*w, x*v-y*u
    h = math.sqrt(hx*hx + hy*hy + hz*hz)
    if h < 1.e-10 or hz == 0.0 or chord == 0.0:
        return math.nan, -1, -1, math.nan
    orientation = 1.0 if hz > 0.0 else -1.0
    hx, hy, hz = orientation*hx/h, orientation*hy/h, orientation*hz/h
    w1 = a[3]*hx + a[4]*hy + a[5]*hz
    w2 = b[3]*hx + b[4]*hy + b[5]*hz
    floor = abs(w1) + abs(w2)
    if floor > screening_cap:
        return math.inf, 0, 0, floor
    u1 = a[3]*x + a[4]*y + a[5]*z
    u2 = b[3]*u + b[4]*v + b[5]*w
    v1 = a[3]*(hy*z-hz*y) + a[4]*(hz*x-hx*z) + a[5]*(hx*y-hy*x)
    v2 = b[3]*(hy*w-hz*v) + b[4]*(hz*u-hx*w) + b[5]*(hx*v-hy*u)
    s = .5 * (r1 + r2 + chord)
    lam = orientation * math.sqrt(max(0.0, 1.0 - chord / s))
    rho = (r1 - r2) / chord
    sigma = math.sqrt(max(0.0, 1.0 - rho * rho))
    gamma = math.sqrt(.5 * MU * s)
    target = seconds * math.sqrt(2.0 * MU / (s*s*s))
    pro, np_ = _sense(target, lam, limit, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2)
    retro, nr = _sense(target, -lam, limit, gamma, rho, sigma, r1, r2, u1, -v1, w1, u2, -v2, w2)
    return (min(pro, retro) if np_ > 0 and nr > 0 else math.nan), np_, nr, floor


def _orbital_states(cp, elements, times):
    a, e, inc, node, peri, m0 = (elements[..., i] for i in range(6))
    mean = (m0 + cp.sqrt(MU / a**3) * times * DAY) % (2*cp.pi)
    ecc = mean.copy()
    for _ in range(12):
        ecc -= (ecc - e*cp.sin(ecc) - mean) / (1-e*cp.cos(ecc))
    p = cp.stack((cp.cos(node)*cp.cos(peri)-cp.sin(node)*cp.sin(peri)*cp.cos(inc),
                  cp.sin(node)*cp.cos(peri)+cp.cos(node)*cp.sin(peri)*cp.cos(inc),
                  cp.sin(peri)*cp.sin(inc)), axis=-1)
    q = cp.stack((-cp.cos(node)*cp.sin(peri)-cp.sin(node)*cp.cos(peri)*cp.cos(inc),
                  -cp.sin(node)*cp.sin(peri)+cp.cos(node)*cp.cos(peri)*cp.cos(inc),
                  cp.cos(peri)*cp.sin(inc)), axis=-1)
    beta = cp.sqrt(1-e*e)
    cos, sin = cp.cos(ecc), cp.sin(ecc)
    speed = cp.sqrt(MU/a) / (1-e*cos)
    pos = (a*(cos-e))[..., None]*p + (a*beta*sin)[..., None]*q
    vel = (-speed*sin)[..., None]*p + (speed*beta*cos)[..., None]*q
    return cp.ascontiguousarray(cp.concatenate((pos, vel), axis=-1))



