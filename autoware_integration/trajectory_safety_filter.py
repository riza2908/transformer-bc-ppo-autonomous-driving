import bisect
import copy
import math
import time
from collections import deque

import numpy as np
STOP_GUARD_M = 25.0
DT = 0.4
MAX_SPEED = 5.0
MAX_CURVATURE = 0.16
MAX_LAT_ACCEL = 2.0
RAW_CORRIDOR = 0.3
MAX_HEADING = math.radians(12)
HISTORY_SEC = 2.0
MAX_ODOM_GAP = 0.1
MAX_PPO_AGE = 0.3
MAX_PREVIOUS_AGE = 0.4
MAX_REUSE_AGE = 0.3
MAX_CURRENT_ERROR = 0.45
MAX_CURRENT_SPEED_ERROR = 0.8
REF_LOOKAHEAD = 0.2
MAX_REF_LEAD = 0.3
MIN_SEGMENT = 0.01
CONTEXT_CLEAR_DWELL = 2.0

def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-09

def xy(points):
    return np.array([[p.pose.position.x, p.pose.position.y] for p in points], dtype=float)

def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

def angle_diff(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))

def project(point, line, arc, heading=None):
    delta = np.diff(line, axis=0)
    lens = np.linalg.norm(delta, axis=1)
    valid = lens > 1e-05
    if heading is not None:
        headings = np.arctan2(delta[:, 1], delta[:, 0])
        valid &= np.abs(np.arctan2(np.sin(headings - heading), np.cos(headings - heading))) < math.radians(45)
    if not valid.any():
        raise ValueError('no forward baseline segment')
    u = np.clip(np.sum((point - line[:-1]) * delta, axis=1) / np.maximum(lens * lens, 1e-10), 0, 1)
    projected = line[:-1] + u[:, None] * delta
    dist = np.linalg.norm(projected - point, axis=1)
    dist[~valid] = np.inf
    i = int(np.argmin(dist))
    return float(arc[i] + u[i] * lens[i]), float(dist[i]), math.atan2(delta[i, 1], delta[i, 0])

def traffic_light_block_reason(factors):
    #Keep the Autoware baseline near traffic light stops.
    for factor in factors:
        if factor.behavior not in (2, 3):
            continue
        distances = [float(cp.distance) for cp in factor.control_points]
        if not distances or not all((math.isfinite(d) for d in distances)):
            return 'traffic light STOP/SLOW_DOWN: distance unknown'
        nearest = min(distances)
        if nearest <= STOP_GUARD_M:
            return f'traffic light STOP/SLOW_DOWN at {nearest:.1f}m'
    return None

def arc_lengths(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]

def geometry(p, h, b, arc, s0, ego_yaw, corridor):
    worst = 0.0
    previous_s = s0
    for i in range(1, len(p)):
        si, d, tangent = project(p[i], b, arc, ego_yaw)
        worst = max(worst, d)
        if d > corridor or si < previous_s - 0.03 or abs(angle_diff(h[i], tangent)) > MAX_HEADING:
            return False, worst
        previous_s = si
    return True, worst

def integrate(p0, h0, v, k):
    p = [np.array(p0, dtype=float)]
    h = [float(h0)]
    ds = (v[:-1] + v[1:]) * 0.5 * DT
    for length, curvature in zip(ds, k):
        change = float(length * curvature)
        chord = float(length * np.sinc(change / (2 * np.pi)))
        mid = h[-1] + 0.5 * change
        p.append(p[-1] + chord * np.array([math.cos(mid), math.sin(mid)]))
        h.append(h[-1] + change)
    return np.array(p), np.array(h)

def state(msg):
    p = msg.pose.pose.position
    v = msg.twist.twist.linear
    result = np.array([p.x, p.y, yaw(msg.pose.pose.orientation), math.hypot(v.x, v.y)])
    if not np.isfinite(result).all():
        raise ValueError('nonfinite ego')
    return result

def interpolate_state(history, t):
    times = [q[0] for q in history]
    i = bisect.bisect_left(times, t)
    if i < len(times) and abs(times[i] - t) < 1e-06:
        return history[i][1].copy()
    if i == 0 or i == len(times):
        raise ValueError('origin odometry not bracketed')
    t0, x0 = history[i - 1]
    t1, x1 = history[i]
    if t1 - t0 > MAX_ODOM_GAP:
        raise ValueError('origin odometry gap')
    u = (t - t0) / (t1 - t0)
    x = x0 + (x1 - x0) * u
    x[2] = x0[2] + u * angle_diff(x1[2], x0[2])
    return x

def arrays(msg):
    p = xy(msg.points)
    h = np.array([yaw(q.pose.orientation) for q in msg.points])
    v = np.array([q.longitudinal_velocity_mps for q in msg.points])
    ts = np.array([stamp_seconds(q.time_from_start) for q in msg.points])
    z = np.array([q.pose.position.z for q in msg.points])
    if not all((np.isfinite(a).all() for a in (p, h, v, ts, z))):
        raise ValueError('nonfinite trajectory')
    if len(ts) < 2 or abs(ts[0]) > 0.001 or np.any(np.diff(ts) <= 0):
        raise ValueError('invalid time grid')
    return (p, h, v, ts)

def sample_arc(p, h, v, ts, t):
    if t < -1e-06 or t > ts[-1] + 1e-06:
        raise ValueError('trajectory exhausted or future-dated')
    t = float(np.clip(t, 0, ts[-1]))
    i = min(int(np.searchsorted(ts, t, side='right') - 1), len(ts) - 2)
    step = ts[i + 1] - ts[i]
    dt = t - ts[i]
    a = (v[i + 1] - v[i]) / step
    full = 0.5 * (v[i] + v[i + 1]) * step
    s = v[i] * dt + 0.5 * a * dt * dt
    dh = angle_diff(h[i + 1], h[i])
    k = dh / full if full > 1e-06 else 0.0
    change = k * s
    chord = s * np.sinc(change / (2 * np.pi))
    pos = p[i] + chord * np.array([math.cos(h[i] + change / 2), math.sin(h[i] + change / 2)])
    return (pos, h[i] + change, v[i] + a * dt)

def current_check(msg, current, t, b, arc, s0):
    p, h, v, ts = arrays(msg)
    age = t - stamp_seconds(msg.header.stamp)
    if age < -1e-06 or age > MAX_PREVIOUS_AGE or ts[-1] - age < 0.8:
        raise ValueError('remaining PPO horizon/age')
    pos, heading, speed = sample_arc(p, h, v, ts, age)
    error = float(np.linalg.norm(pos - current[:2]))
    if error > MAX_CURRENT_ERROR or abs(angle_diff(heading, current[2])) > math.radians(10) or abs(speed - current[3]) > MAX_CURRENT_SPEED_ERROR:
        raise ValueError(f'current tracking mismatch age={age:.3f}s pos={error:.3f}m dv={abs(speed - current[3]):.3f}')
    future = np.unique(np.r_[age, np.arange(age, ts[-1], 0.1), ts[ts > age], ts[-1]])
    samples = [sample_arc(p, h, v, ts, x) for x in future]
    pp = np.array([x[0] for x in samples])
    hh = np.array([x[1] for x in samples])
    start, offset, _ = project(pp[0], b, arc, current[2])
    if offset > RAW_CORRIDOR or start < s0 - MAX_CURRENT_ERROR:
        raise ValueError('current path outside corridor')
    ok, dev = geometry(pp, hh, b, arc, start, current[2], RAW_CORRIDOR)
    if not ok:
        raise ValueError(f'remaining path outside corridor dev={dev:.3f}m')
    return age, error

def path_at_s(b, arc, s):
    if not arc[0] <= s <= arc[-1]:
        raise ValueError('reference lookahead outside path')
    idx = min(int(np.searchsorted(arc, s, side='right') - 1), len(arc) - 2)
    if arc[idx + 1] - arc[idx] <= 1e-05:
        raise ValueError('degenerate reference segment')
    f = (s - arc[idx]) / (arc[idx + 1] - arc[idx])
    return b[idx] + f * (b[idx + 1] - b[idx])

def lateral_candidate(p, h, v, b, s0, ego_yaw):
    arc = arc_lengths(b)
    ds = 0.5 * (v[:-1] + v[1:]) * DT
    dh = np.array([angle_diff(y, x) for x, y in zip(h[:-1], h[1:])])
    if np.any(ds < 1e-05):
        return None, 'degenerate interval'
    k = dh / ds
    cap = np.minimum(MAX_CURVATURE, MAX_LAT_ACCEL / np.maximum(np.maximum(v[:-1], v[1:]) ** 2, 1e-06))

    def assess(pc, hc):
        ok, dev = geometry(pc, hc, b, arc, s0, ego_yaw, RAW_CORRIDOR)
        if not ok:
            return False, dev
        pp = [pc[0]]
        hh = [hc[0]]
        for i, length in enumerate(ds):
            dhead = angle_diff(hc[i + 1], hc[i])
            for f in (0.25, 0.5, 0.75, 1.0):
                a = dhead * f
                mid = hc[i] + a / 2
                pp.append(pc[i] + length * f * np.sinc(a / (2 * np.pi)) * np.array([math.cos(mid), math.sin(mid)]))
                hh.append(hc[i] + a)
        return geometry(np.array(pp), np.array(hh), b, arc, s0, ego_yaw, RAW_CORRIDOR)
    reconstruct, _ = integrate(p[0], h[0], v, k)
    ok, dev = assess(p, h)
    if ok and np.max(np.linalg.norm(reconstruct - p, axis=1)) <= 0.04 and np.all(np.abs(k) <= cap + 1e-06):
        return (p, h, k, 1.0, dev), 'RAW'
    failures = []
    for scale in (1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1):
        kc = np.clip(k * scale, -cap, cap)
        pc, hc = integrate(p[0], h[0], v, kc)
        ok, dev = assess(pc, hc)
        if ok:
            return (pc, hc, kc, scale, dev), 'ATTENUATION'
        failures.append(f'{scale:g}:{dev:.3f}')
    choices = []
    for lookahead in (2.0, 3.0, 4.0):
        pc = [p[0].copy()]
        hc = [float(h[0])]
        kc = []
        try:
            for i, length in enumerate(ds):
                si, _, _ = project(pc[-1], b, arc, ego_yaw)
                goal = path_at_s(b, arc, si + lookahead)
                delta = goal - pc[-1]
                distance = float(np.linalg.norm(delta))
                if distance < 0.1:
                    raise ValueError('recovery target too close')
                alpha = angle_diff(math.atan2(delta[1], delta[0]), hc[-1])
                if abs(alpha) > math.pi / 4:
                    raise ValueError('recovery target outside forward cone')
                curvature = float(np.clip(2 * math.sin(alpha) / distance, -cap[i], cap[i]))
                a = length * curvature
                mid = hc[-1] + a / 2
                pc.append(pc[-1] + length * np.sinc(a / (2 * np.pi)) * np.array([math.cos(mid), math.sin(mid)]))
                hc.append(hc[-1] + a)
                kc.append(curvature)
            pc, hc, kc = (np.array(pc), np.array(hc), np.array(kc))
            ok, dev = assess(pc, hc)
            if ok:
                choices.append((dev, (pc, hc, kc, -1.0, dev), f'REFERENCE_RECOVERY L={lookahead:g}m'))
            else:
                failures.append(f'recovery{lookahead:g}:{dev:.3f}')
        except ValueError as exc:
            failures.append(f'recovery{lookahead:g}:{exc}')
    kc = np.zeros_like(k)
    pc, hc = integrate(p[0], h[0], v, kc)
    ok, dev = assess(pc, hc)
    if ok:
        choices.append((dev, (pc, hc, kc, 0.0, dev), 'ZERO_CURVATURE'))
    else:
        failures.append(f'zero:{dev:.3f}')
    if choices:
        _, result, detail = min(choices, key=lambda q: q[0])
        return (result, detail)
    return None, 'rejected dev(m; first failing knot or max checked): ' + ','.join(failures)

def adapt_reference(msg, cur, odom_t, b, arc, s0):
    p, h, v, ts = arrays(msg)
    if len(v) != 6 or not np.allclose(ts, np.arange(6) * 0.4, atol=0.001):
        raise ValueError('adapter expects original six-point PPO time grid')
    if np.any(v[1:] < 0.25) or np.any(np.diff(v) < 0.0) or v[1] - v[0] < 0.1:
        return msg, None
    dt = np.diff(ts)
    lead = min(MAX_REF_LEAD, (v[1] - v[0]) * REF_LOOKAHEAD / dt[0])
    lead = min(lead, max(0.0, cur[3] + MAX_REF_LEAD - v[0]))
    if lead < 0.05:
        return msg, None
    vr = v.copy()
    vr[0] += lead
    ds = 0.5 * (v[:-1] + v[1:]) * dt
    denom = vr[:-1] + vr[1:]
    if np.any(ds <= 1e-05) or np.any(denom <= 0.0):
        raise ValueError('degenerate accelerating path')
    dtr = 2.0 * ds / denom
    tr = np.r_[0.0, np.cumsum(dtr)]
    ar = np.diff(vr) / dtr
    k = np.array([angle_diff(h[i + 1], h[i]) for i in range(len(h) - 1)]) / ds
    if (not all(np.isfinite(a).all() for a in (vr, tr, ar, k))
            or vr.min() < 0.0 or vr.max() > MAX_SPEED + 0.0001
            or ar.min() < -3.01 or ar.max() > 1.51
            or np.any(np.abs(k) > MAX_CURVATURE + 1e-6)
            or np.any(np.abs(k) * np.maximum(vr[:-1], vr[1:]) ** 2 > MAX_LAT_ACCEL + 1e-6)):
        raise ValueError('adapted reference violates kinematic limits')
    pos = p[0].copy()
    for i, length in enumerate(ds):
        change = k[i] * length
        pos = pos + length * np.sinc(change / (2 * np.pi)) * np.array([math.cos(h[i] + change / 2), math.sin(h[i] + change / 2)])
        if np.linalg.norm(pos - p[i + 1]) > 0.04:
            raise ValueError('adapted path geometry mismatch')
    out = copy.deepcopy(msg)
    for i, q in enumerate(out.points):
        q.longitudinal_velocity_mps = float(vr[i])
        q.acceleration_mps2 = float(ar[max(0, i - 1)])
        ns = round(float(tr[i]) * 1000000000.0)
        q.time_from_start.sec = ns // 1000000000
        q.time_from_start.nanosec = ns % 1000000000
    age, err = current_check(out, cur, odom_t, b, arc, s0)
    return out, f'PID_REF={v[0]:.2f}->{vr[0]:.2f}m/s lead={lead:.2f} horizon={tr[-1]:.3f}s ref_tracking={err:.3f}m'


def check_ppo_structure(msg):
    #Reject invalid controller inputs, including duplicate or unordered points
    if msg.header.frame_id != 'map' or len(msg.points) != 6:
        raise ValueError('PPO reference frame/point count')
    xyz, times, headings = ([], [], [])
    for q in msg.points:
        p, o = (q.pose.position, q.pose.orientation)
        values = [
            p.x, p.y, p.z, o.x, o.y, o.z, o.w,
            q.longitudinal_velocity_mps, q.lateral_velocity_mps,
            q.acceleration_mps2, q.heading_rate_rps,
            q.front_wheel_angle_rad, q.rear_wheel_angle_rad
        ]
        if not np.isfinite(values).all():
            raise ValueError('nonfinite PPO reference field')
        if abs(np.linalg.norm(values[3:7]) - 1.0) > 0.01:
            raise ValueError('PPO quaternion not normalized')
        if not 0 <= q.longitudinal_velocity_mps <= MAX_SPEED + 0.0001:
            raise ValueError('PPO reference speed outside demo')
        if not -3.01 <= q.acceleration_mps2 <= 1.51:
            raise ValueError('PPO reference acceleration outside demo')
        t = q.time_from_start
        if not (t.sec >= 0 and 0 <= t.nanosec < 10 ** 9):
            raise ValueError('invalid ROS duration')
        times.append(int(t.sec) * 10 ** 9 + int(t.nanosec))
        xyz.append([p.x, p.y, p.z])
        headings.append(yaw(o))
    if times[0] != 0 or any((b <= a for a, b in zip(times, times[1:]))):
        raise ValueError('PPO time keys not strictly increasing')
    p = np.asarray(xyz)
    d = np.diff(p[:, :2], axis=0)
    ds = np.linalg.norm(d, axis=1)
    if np.any(ds < MIN_SEGMENT):
        raise ValueError(f'PPO duplicate/short spatial interval: min={ds.min():.6f}m')
    arc = np.r_[0.0, np.cumsum(ds)]
    if not np.isfinite(arc).all() or np.any(np.diff(arc) <= 0.0):
        raise ValueError('PPO arc keys not strictly increasing')
    tangent = np.column_stack((np.cos(headings[:-1]), np.sin(headings[:-1])))
    if np.any(np.sum(d * tangent, axis=1) <= 0.0):
        raise ValueError('PPO segment not forward along heading')
    v = np.array([q.longitudinal_velocity_mps for q in msg.points])
    a = np.diff(v) / (np.diff(times) * 1e-09)
    if np.any(a < -3.01) or np.any(a > 1.51):
        raise ValueError('PPO retimed interval acceleration outside demo')
    return float(ds.min())

class TrajectorySafetyFilter:

    def __init__(self, clock):
        self.clock = clock
        self.msg = {}
        self.received = {}
        self.history = deque()
        self.previous = None
        self.last_odom_stamp = None
        self.context_clear_since = None
        self.last_context_eval = None

    def save(self, key, msg):
        if key == 'odom':
            t = stamp_seconds(msg.header.stamp)
            if self.last_odom_stamp is not None and t < self.last_odom_stamp - 0.5:
                self.history.clear()
                self.previous = None
            if self.history and t < self.history[-1][0]:
                return
            try:
                x = state(msg)
            except ValueError:
                return
            if msg.header.frame_id != 'map':
                return
            if not self.history or t > self.history[-1][0]:
                self.history.append((t, x))
            self.last_odom_stamp = t
            while self.history and t - self.history[0][0] > HISTORY_SEC:
                self.history.popleft()
        self.msg[key] = msg
        self.received[key] = time.monotonic()

    def fresh(self, key, limit):
        if key not in self.msg or time.monotonic() - self.received[key] > limit:
            return False
        now = self.clock.now().nanoseconds / 1000000000.0
        t = stamp_seconds(self.msg[key].header.stamp)
        return now > 0 and t > 0 and (-0.05 <= now - t <= limit)

    def baseline(self):
        if not self.fresh('baseline', 0.5) or not self.fresh('odom', 0.25):
            return None
        msg = self.msg['baseline']
        if msg.header.frame_id != 'map' or len(msg.points) < 3:
            return None
        try:
            p = xy(msg.points)
            h = np.array([yaw(q.pose.orientation) for q in msg.points])
            v = np.array([q.longitudinal_velocity_mps for q in msg.points])
            z = np.array([q.pose.position.z for q in msg.points])
            if not all((np.isfinite(a).all() for a in (p, h, v, z))) or np.min(v) < -0.01:
                return None
            cur = state(self.msg['odom'])
            _, off, _ = project(cur[:2], p, arc_lengths(p), cur[2])
            if off > 0.5:
                return None
            return msg
        except Exception:
            return None

    def road_context(self):
        for key, limit in [('baseline', 0.5), ('odom', 0.25), ('objects', 0.7), ('lights', 1.0)]:
            if not self.fresh(key, limit):
                raise ValueError(f'{key} missing/stale')
            if self.msg[key].header.frame_id != 'map':
                raise ValueError(f'{key} frame mismatch')
        base = self.msg['baseline']
        odom = self.msg['odom']
        cur = state(odom)
        light = traffic_light_block_reason(self.msg['lights'].factors)
        if len(base.points) < 3:
            raise ValueError('baseline point count')
        b = xy(base.points)
        bv = np.array([q.longitudinal_velocity_mps for q in base.points])
        arc = arc_lengths(b)
        if not np.isfinite(b).all() or not np.isfinite(bv).all():
            raise ValueError('baseline nonfinite')
        s0, off, _ = project(cur[:2], b, arc, cur[2])
        if light:
            return light, b, arc, s0, cur
        if arc[-1] - s0 < 25:
            return 'endpoint within 25m', b, arc, s0, cur
        ahead = (arc >= s0 + 0.15) & (arc <= s0 + 25.0)
        if not ahead.any():
            raise ValueError('no reference ahead')
        if np.any(bv[ahead] < 0.15):
            return 'baseline stop within 25m', b, arc, s0, cur
        d = np.diff(b, axis=0)
        seg = (arc[1:] > s0) & (arc[:-1] < s0 + 25) & (np.diff(arc) > 1e-05)
        if any((abs(angle_diff(x, cur[2])) > MAX_HEADING for x in np.arctan2(d[:, 1], d[:, 0])[seg])):
            return 'bend / junction heuristic', b, arc, s0, cur
        if self.msg['objects'].objects:
            raise ValueError('objects present; empty-road demo only')
        if off > 0.5:
            raise ValueError(f'ego reference deviation {off:.2f}m')
        return None, b, arc, s0, cur

    def evaluate_context(self):
        context, b, arc, s0, cur = self.road_context()
        now = time.monotonic()
        if context or self.last_context_eval is None or now - self.last_context_eval > 0.25:
            self.context_clear_since = None
        self.last_context_eval = now
        if context:
            return context, b, arc, s0, cur
        if self.context_clear_since is None:
            self.context_clear_since = now
        if now - self.context_clear_since < CONTEXT_CLEAR_DWELL:
            return 'context clear dwell (2s continuous)', b, arc, s0, cur
        return None, b, arc, s0, cur

    def new_candidate(self, b, arc, s0, cur, t):
        if not self.fresh('ppo', MAX_PPO_AGE):
            raise ValueError('ppo missing/stale')
        msg = self.msg['ppo']
        stamp = stamp_seconds(msg.header.stamp)
        if msg.header.frame_id != 'map' or len(msg.points) != 6:
            raise ValueError('ppo frame/point count')
        p, h, v, ts = arrays(msg)
        if not np.allclose(ts, np.arange(6) * DT, atol=0.001):
            raise ValueError('time grid')
        a = np.diff(v) / DT
        if v.min() < 0 or v.max() > MAX_SPEED + 0.0001 or a.max() > 1.51 or (a.min() < -3.01):
            raise ValueError(f'kinematics vmax={v.max():.3f} a=[{a.min():.3f},{a.max():.3f}]')
        origin = interpolate_state(self.history, stamp)
        err = float(np.linalg.norm(p[0] - origin[:2]))
        if err > 0.2 or abs(angle_diff(h[0], origin[2])) > math.radians(10) or abs(v[0] - origin[3]) > 0.6:
            raise ValueError(f'origin mismatch at source stamp: pos={err:.3f}m')
        source_s, source_off, _ = project(origin[:2], b, arc, origin[2])
        if source_off > 0.5:
            raise ValueError('source origin outside reference')
        result, detail = lateral_candidate(p, h, v, b, source_s, origin[2])
        if result is None:
            raise ValueError('no feasible lateral candidate | ' + detail)
        pc, hc, k, scale, dev = result
        raw = np.array_equal(pc, p) and np.array_equal(hc, h)
        out = msg if raw else copy.deepcopy(msg)
        if not raw:
            for i, q in enumerate(out.points):
                q.pose.position.x = float(pc[i, 0])
                q.pose.position.y = float(pc[i, 1])
                q.pose.orientation.x = 0.0
                q.pose.orientation.y = 0.0
                q.pose.orientation.z = math.sin(hc[i] / 2)
                q.pose.orientation.w = math.cos(hc[i] / 2)
                if i:
                    q.acceleration_mps2 = float(a[i - 1])
                    q.heading_rate_rps = float(v[i] * k[i - 1])
                    q.front_wheel_angle_rad = math.atan(2.79 * k[i - 1])
        age, tracking = current_check(out, cur, t, b, arc, s0)
        raw_dev = max((project(q, b, arc, origin[2])[1] for q in p[1:]))
        correction = float(np.max(np.linalg.norm(pc - p, axis=1)))
        self.previous = copy.deepcopy(out)
        mode = 'PPO_RAW' if raw else 'PPO_CORRECTED'
        reason = (
            f'age={age:.3f}s origin={err:.3f}m tracking={tracking:.3f}m '
            f'vmax={v.max():.2f} raw_dev={raw_dev:.2f}m dev={dev:.2f}m '
            f'correction={correction:.2f}m scale={scale:.2f} | {detail}'
        )
        return mode, reason, out

    def check(self):
        try:
            context, b, arc, s0, cur = self.evaluate_context()
        except ValueError as exc:
            self.previous = None
            return 'STOP_REQUIRED', str(exc), None
        if context:
            self.previous = None
            return 'BASELINE_CONTEXT', context, self.msg['baseline']
        t = stamp_seconds(self.msg['odom'].header.stamp)
        previous = self.previous
        try:
            result = self.new_candidate(b, arc, s0, cur, t)
            check_ppo_structure(result[2])
            return result
        except ValueError as exc:
            self.previous = previous
            reason = str(exc)
        if self.previous is not None:
            age = self.clock.now().nanoseconds / 1000000000.0 - stamp_seconds(self.previous.header.stamp)
            if 0 <= age <= MAX_REUSE_AGE:
                try:
                    _, err = current_check(self.previous, cur, t, b, arc, s0)
                    check_ppo_structure(self.previous)
                    return 'PPO_PREVIOUS', f'{reason} | age={age:.3f}s tracking={err:.3f}m', self.previous
                except ValueError as exc:
                    reason += ' | previous: ' + str(exc)
        return 'STOP_REQUIRED', reason, None
