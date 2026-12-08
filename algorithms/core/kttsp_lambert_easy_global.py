# KTTSP float64 Lambert. Run this cell after uploading the WSL reference NPZ.
# Change INPUT if your Kaggle dataset uses a different directory name.
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

INPUT = Path('/kaggle/input/datasets/dealajqi/kttsp-lambert-input/kttsp-lambert-input.npz')
OUTPUT = Path('/kaggle/working')
INSTANCES = ('easy',)
MAX_DEVICES = 2  # Set to 1 only if threaded GPU execution still stalls.
VERIFY_ONLY = False  # Set True for a CUDA numerical check without generating a bank.
WINDOW_DAYS = 200.0  # Covers the entire Easy horizon, independent of seed epochs.
MAX_FLIGHT_DAYS = 12.0
TARGET_DAYS = 111.75
GUARD = 0.02  # m/s. This is a nomination margin. Local ESA replay uses exact caps.
TICKS = 64
BLOCK_DEPS = 16
MU = 4.9048695e12
DAY = 86400.0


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


def _report(name, reference, actual, branches, floors, screening):
    expected = reference['ref_dv']
    correct_branches = reference['ref_branches']
    rows = reference['ref_events']
    axes = reference['elements'][:, 0]
    crossing = (axes[rows[:, 0].astype(int)] > 8.e6) != (axes[rows[:, 1].astype(int)] > 8.e6)
    finite = np.isfinite(expected) & np.isfinite(actual)
    error = np.abs(actual[finite] - expected[finite])
    groups = {'all': np.ones(len(rows), dtype=bool), 'shell_crossing': crossing,
              'short_le_half_day': rows[:, 3] <= .5, 'long_ge_three_days': rows[:, 3] >= 3.,
              'up_to_20_revs': (correct_branches == 41).any(axis=1),
              'near_100': abs(expected - 100.) < .05, 'near_600': abs(expected - 600.) < .05}
    for label, mask in groups.items():
        e = np.abs(actual[mask & finite] - expected[mask & finite])
        changes = [int(np.count_nonzero(mask & finite & ((actual <= cap) != (expected <= cap))))
                   for cap in (100., 600.)]
        print(f'{name} {label}: n={mask.sum()} finite={len(e)} max_abs_m_s={max(e, default=float("nan")):.8g} '
              f'classification_mismatches_100_600={changes}')
    outside = sum(np.count_nonzero(finite & (abs(expected-cap) > GUARD) &
                                  ((actual <= cap) != (expected <= cap))) for cap in (100., 600.))
    unresolved = int(np.count_nonzero(np.isfinite(expected) & ~np.isfinite(actual)))
    changed_branches = int(np.count_nonzero(finite & np.any(branches != correct_branches, axis=1)))
    lost_by_floor = int(np.count_nonzero((expected <= 600.) & (floors > screening)))
    maximum = float(max(error, default=math.inf))
    passed = (len(error) == len(rows) and maximum <= GUARD/2 and outside == 0
              and changed_branches == 0 and lost_by_floor == 0)
    print(f'{name}: max={maximum:.8g} p99={np.quantile(error,.99) if len(error) else math.nan:.8g} m/s '
          f'outside_guard={outside} branch_count_mismatches={changed_branches} '
          f'unresolved={unresolved} floor_false_rejects={lost_by_floor} gate={passed}')
    return passed


def _prepare_cuda():
    for name in ('_time_of_flight', '_derivatives', '_root', '_impulses', '_sense', '_transfer'):
        globals()[name] = cuda.jit(device=True, fastmath=False)(globals()[name])

    @cuda.jit(fastmath=False)
    def reference_kernel(states, times, max_revs, dv, counts, floor):
        i = cuda.grid(1)
        if i < len(times):
            result = _transfer(states[i, 0], states[i, 1], times[i], max_revs, math.inf)
            dv[i], counts[i, 0], counts[i, 1], floor[i] = result

    @cuda.jit(fastmath=False)
    def coarse_kernel(states, jobs, max_revs, min_lag, dv, counts):
        i = cuda.grid(1)
        if i < dv.size:
            job_index = i // (dv.shape[1] * dv.shape[2])
            departure_index = (i // dv.shape[2]) % dv.shape[1]
            lag_index = i % dv.shape[2]
            a, b = jobs[job_index, 0], jobs[job_index, 1]
            d = jobs[job_index, 2] + 2 * departure_index
            lag = min_lag + 2 * lag_index
            r = d + lag
            counts[job_index, departure_index, lag_index] = 0
            result = math.inf
            if d <= jobs[job_index, 3] and jobs[job_index, 4] <= r <= jobs[job_index, 5]:
                result, pro, retro, _ = _transfer(states[a, d], states[b, r],
                                                  lag * (DAY/TICKS), max_revs, 630.0)
                counts[job_index, departure_index, lag_index] = 1 if pro else 2
            dv[job_index, departure_index, lag_index] = result

    @cuda.jit(fastmath=False)
    def fine_kernel(states, events, max_revs, min_tof, dv):
        i = cuda.grid(1)
        if i < len(events):
            a, b, d, r = events[i, 0], events[i, 1], events[i, 2], events[i, 3]
            lag = r-d
            result = math.inf
            if d >= 0 and r < states.shape[1] and lag / TICKS >= min_tof:
                result, _, _, _ = _transfer(states[a, d], states[b, r], lag * (DAY/TICKS), max_revs, 600.+GUARD)
            dv[i] = result

    return reference_kernel, coarse_kernel, fine_kernel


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


def _jobs(reference, end_tick):
    windows = reference['windows']
    lower = np.maximum(0, np.floor((windows[:, 0] - WINDOW_DAYS)*TICKS)).astype(int)
    upper = np.minimum(end_tick, np.ceil((windows[:, 1] + WINDOW_DAYS)*TICKS)).astype(int)
    table = []
    for a, b in reference['allowed']:
        earliest = max(lower[a], lower[b] - round(MAX_FLIGHT_DAYS*TICKS))
        latest = min(upper[a], upper[b] - math.ceil(float(reference['min_tof'])*TICKS))
        for d in range(earliest + earliest % 2, latest + 1, 2*BLOCK_DEPS):
            table.append((a, b, d, latest, lower[b], upper[b]))
    return np.asarray(table, dtype=np.int32).reshape(-1, 6)


def _coarse_nominees(cp, dv, jobs, min_lag):
    dep = jobs[:, 2, None, None] + cp.arange(dv.shape[1])[None, :, None]*2
    lag = cp.arange(dv.shape[2])[None, None, :]*2 + min_lag
    arr = dep + lag
    out = []
    for cap in (100., 600.):
        for allowed, score in ((dv <= cap+GUARD, arr-dep*1.e-6),
                               (dv <= cap+GUARD, -dep+arr*1.e-6),
                               (dv <= cap+GUARD, lag+arr*1.e-6),
                               (dv <= cap+30., dv)):
            masked = cp.where(allowed, score, cp.inf).reshape(len(jobs), -1)
            k = cp.argmin(masked, axis=1)
            j = cp.arange(len(jobs))
            keep = cp.isfinite(masked[j, k])
            d = jobs[:, 2] + (k//dv.shape[2])*2
            r = d + (k%dv.shape[2])*2 + min_lag
            out.append(cp.stack((jobs[:, 0], jobs[:, 1], d, r), axis=1)[keep])
    # Preserve more than the original eight heuristic picks per departure block.
    # At each cap retain the earliest coarse arrival for every departure whose
    # arrival is strictly earlier than all later departures in this block.
    # Also retain the lowest-DV near-cap pick per block via the original
    # block-level heuristic above. All candidates are replayed in PyKEP later.
    for cap in (100., 600.):
        feasible = dv <= cap + GUARD
        first = cp.argmax(feasible, axis=2)
        valid = cp.any(feasible, axis=2)
        ds = jobs[:, 2, None] + 2*cp.arange(dv.shape[1])[None, :]
        rs = ds + 2*first + min_lag
        ends = cp.where(valid, rs, np.iinfo(np.int32).max)
        # Called on NumPy host arrays; avoid CuPy sorting in worker threads.
        later = np.minimum.accumulate(ends[:, ::-1], axis=1)[:, ::-1]
        keep = valid.copy()
        keep[:, :-1] &= ends[:, :-1] < later[:, 1:]
        j, dindex = cp.nonzero(keep)
        out.append(cp.stack((jobs[j, 0], jobs[j, 1], ds[j, dindex], rs[j, dindex]), axis=1))
    return cp.unique(cp.concatenate(out), axis=0)


def _run_device(cp, kernels, device, name, reference, jobs, end_tick):
    ref_kernel, coarse, fine = kernels
    with cp.cuda.Device(device):
        cuda.select_device(device)
        p = cp.asarray(reference['ref_events'])
        el = cp.asarray(reference['elements'])
        count = len(p)
        tof = p[:, 3].copy() * DAY
        max_revs = int(reference['max_revs'])
        min_tof = float(reference['min_tof'])
        dv, floor = cp.empty(count, dtype=cp.float64), cp.empty(count, dtype=cp.float64)
        counts = cp.empty((count, 2), dtype=cp.int32)
        epochs = cp.stack((p[:, 2], p[:, 2]+p[:, 3]), axis=1)
        propagated = _orbital_states(cp, el[p[:, :2].astype(cp.int32)], epochs)
        exact = cp.asarray(reference['ref_states'])
        position_error = float(cp.max(cp.linalg.norm(propagated[..., :3]-exact[..., :3], axis=-1)).get())
        print(f'{name} GPU {device}: maximum ephemeris position error {position_error:.8g} m')
        passed = True
        for label, states in (('PyKEP endpoints', exact), ('GPU endpoints', propagated)):
            cp.cuda.runtime.deviceSynchronize()
            ref_kernel[(count+127)//128, 128](states, tof, max_revs, dv, counts, floor)
            cuda.synchronize()
            passed &= _report(f'{name} GPU {device} {label}', reference, dv.get(), counts.get(), floor.get(), 600.+GUARD)
        if not passed or VERIFY_ONLY:
            return passed, np.empty((0, 5)), {}

        states = _orbital_states(cp, el[:, None, :], cp.arange(end_tick+1, dtype=cp.float64)/TICKS)
        min_lag = math.ceil(min_tof*TICKS)
        lags = (round(MAX_FLIGHT_DAYS*TICKS)-min_lag)//2 + 1
        data, tested, evaluated, screened, unresolved, fine_evals = [], 0, 0, 0, 0, 0
        started = perf_counter()
        total_batches = (len(jobs) + 255) // 256
        print(f'{name} GPU {device}: {len(jobs):,} blocks, {total_batches:,} batches, up to {len(jobs)*BLOCK_DEPS*lags:,} coarse slots', flush=True)
        for j in range(0, len(jobs), 256):
            batch = j // 256 + 1
            print(f'{name} GPU {device}: starting batch {batch}/{total_batches}', flush=True)
            work = cp.asarray(jobs[j:j+256])
            dims = len(work), BLOCK_DEPS, lags
            values = cp.empty(dims, dtype=cp.float64)
            counts = cp.empty(dims, dtype=cp.int8)
            cp.cuda.runtime.deviceSynchronize()
            coarse[(values.size+127)//128, 128](states, work, max_revs, min_lag, values, counts)
            cuda.synchronize()
            print(f'{name} GPU {device}: coarse batch {batch}/{total_batches} done; elapsed={perf_counter()-started:.1f}s', flush=True)
            # Keep CUDA Lambert evaluation; avoid CuPy reductions/sorts in worker threads.
            print(f'{name} GPU {device}: copying coarse results to host', flush=True)
            host_values = values.get()
            host_counts = counts.get()
            tested += int(np.count_nonzero(host_counts))
            screened += int(np.count_nonzero(host_counts == 2))
            evaluated += int(np.count_nonzero(host_counts == 1))
            unresolved += int(np.count_nonzero(np.isnan(host_values)))
            print(f'{name} GPU {device}: selecting batch {batch}/{total_batches} on CPU', flush=True)
            centers = _coarse_nominees(np, host_values, jobs[j:j+256], min_lag)
            if not len(centers):
                print(f'{name} GPU {device}: completed {batch}/{total_batches}; no nominees', flush=True)
                continue
            offsets = np.asarray([(0, 0, d, r) for d in (-1, 0, 1) for r in (-1, 0, 1)], dtype=np.int32)
            host_events = np.unique((centers[:, None, :] + offsets[None, :, :]).reshape(-1, 4), axis=0)
            events = cp.asarray(host_events)
            dv = cp.empty(len(events), dtype=cp.float64)
            cp.cuda.runtime.deviceSynchronize()
            print(f'{name} GPU {device}: fine batch {batch}, {len(events):,} trials', flush=True)
            fine[(len(events)+127)//128, 128](states, events, max_revs, min_tof, dv)
            cuda.synchronize()
            fine_evals += len(events)
            host_dv = dv.get()
            keep = host_dv <= 600. + GUARD
            nominated = np.column_stack((host_events[keep], host_dv[keep]))
            nominated[:, 3] = (nominated[:, 3] - nominated[:, 2])/TICKS
            nominated[:, 2] /= TICKS
            data.append(nominated)
            print(f'{name} GPU {device}: completed {batch}/{total_batches}; tested={tested:,}; fine={fine_evals:,}; elapsed={perf_counter()-started:.1f}s', flush=True)
        wall = perf_counter() - started
        report = dict(device=device, wall_seconds=wall, coarse_events=tested, coarse_lambert=evaluated,
                      plane_screened=screened, unresolved=unresolved, fine_trials=fine_evals,
                      coarse_lambert_per_s=evaluated/max(wall, .001))
        print(name, json.dumps(report))
        return True, np.concatenate(data) if data else np.empty((0, 5)), report


def run_kaggle():
    import cupy as cp
    global cuda
    from numba import cuda
    from IPython.display import FileLink, display

    if not INPUT.is_file():
        raise FileNotFoundError(f'Upload the WSL reference bundle and update INPUT. Expected {INPUT}')
    devices = min(MAX_DEVICES, cp.cuda.runtime.getDeviceCount())
    if devices == 0:
        raise RuntimeError('Select a Kaggle GPU accelerator before running this cell')
    kernels = _prepare_cuda()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='kttsp-lambert-', dir=OUTPUT))
    with np.load(INPUT, allow_pickle=False) as data, ExitStack() as stack:
        pools = [stack.enter_context(ThreadPoolExecutor(1)) for _ in range(devices)]
        for name in INSTANCES:
            reference = {key.removeprefix(name+'_'): data[key] for key in data.files if key.startswith(name+'_')}
            end_tick = math.floor(min(float(reference['score']), TARGET_DAYS) * TICKS)
            jobs = _jobs(reference, end_tick)
            print(f'{name}: {len(reference["allowed"])} directed pairs before time screening, '
                  f'{len(jobs):,} departure blocks, {devices} GPU(s)')
            futures = [pool.submit(_run_device, cp, kernels, dev, name, reference, jobs[dev::devices], end_tick)
                       for dev, pool in enumerate(pools)]
            results = [f.result() for f in futures]
            if not all(passed for passed, _, _ in results):
                print(f'{name}: verification failed. There is no trusted GPU event export for this run.')
                continue
            if VERIFY_ONLY:
                continue
            events = np.concatenate([rows for _, rows, _ in results])
            # Deduplicate across adjacent departure blocks and the two devices.
            _, indices = np.unique(events[:, :4], axis=0, return_index=True)
            events = events[indices]
            target = output / f'kttsp-lambert-{name}-global.npz'
            np.savez_compressed(target, schema=np.asarray('kttsp-lambert-1'), instance=np.asarray(name),
                                seed_sha256=reference['seed_sha256'], events=events,
                                verification=np.asarray('passed'))
            incumbent = set(map(tuple, reference['seed_edges']))
            pairs = {tuple(map(int, row)) for row in events[:, :2]}
            print(f'{name}: {len(events):,} nominations on {len(pairs):,} directed pairs, '
                  f'{len(pairs-incumbent):,} off the incumbent order')
            display(FileLink(str(target.relative_to(Path.cwd())) if target.is_relative_to(Path.cwd()) else str(target)))


if __name__ == '__main__':
    run_kaggle()
