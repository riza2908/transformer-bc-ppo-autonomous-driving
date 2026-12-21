import math
import re
import numpy as np
POINT_SPACING = 10.0
POINTS_PER_GROUP = 8

def get_yaw(quaternion):
    sin_yaw = 2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y)
    cos_yaw = 1.0 - 2.0 * (quaternion.y ** 2 + quaternion.z ** 2)
    return math.atan2(sin_yaw, cos_yaw)

def get_nearest_centerline_point(lane, x, y):
    points = list(lane.centerline)
    best = None
    for i in range(len(points) - 1):
        p1 = points[i]
        p2 = points[i + 1]
        vx = float(p2.x - p1.x)
        vy = float(p2.y - p1.y)
        segment_length_squared = vx * vx + vy * vy
        if segment_length_squared < 1e-09:
            continue
        t = ((x - p1.x) * vx + (y - p1.y) * vy) / segment_length_squared
        t = max(0.0, min(1.0, t))
        near_x = float(p1.x + t * vx)
        near_y = float(p1.y + t * vy)
        distance = math.hypot(x - near_x, y - near_y)
        lane_heading = math.atan2(vy, vx)
        offset = (vx * (y - near_y) - vy * (x - near_x)) / math.sqrt(segment_length_squared)
        if best is None or distance < best[0]:
            best = (distance, offset, lane_heading, near_x, near_y)
    return best

def get_attribute(lane, name):
    if name in lane.attributes:
        return str(lane.attributes[name])
    return ''

def road_lane(lane):
    return get_attribute(lane, 'subtype') == 'road'

def yaw_difference(first, second):
    return math.atan2(math.sin(first - second), math.cos(first - second))

def find_ego_lane(lanes, x, y, yaw):
    candidates = []
    for lane in lanes:
        if not road_lane(lane):
            continue
        result = get_nearest_centerline_point(lane, x, y)
        if result is None:
            continue
        distance, offset, lane_yaw, _, _ = result
        delta_yaw = abs(yaw_difference(lane_yaw, yaw))
        if delta_yaw > math.radians(60):
            continue
        candidates.append((distance, delta_yaw, lane, offset))
    if not candidates:
        raise RuntimeError('No road lane aligned with the ego heading. Check the pose and map.')
    candidates.sort(key=lambda value: (value[0], value[1]))
    best = candidates[0]
    if best[0] > 5.0:
        raise RuntimeError(f'Nearest road lane is too far away ({best[0]:.1f} m). Check the projection.')
    return (best, candidates[:5])

def points_from_linestring(linestring):
    return [(float(point.x), float(point.y)) for point in linestring]

def project_s(polyline, x, y):
    best_distance = float('inf')
    best_s = 0.0
    accumulated = 0.0
    for i in range(len(polyline) - 1):
        x0, y0 = polyline[i]
        x1, y1 = polyline[i + 1]
        dx, dy = (x1 - x0, y1 - y0)
        length = math.hypot(dx, dy)
        if length < 1e-06:
            continue
        fraction = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / length ** 2))
        px, py = (x0 + fraction * dx, y0 + fraction * dy)
        distance = math.hypot(px - x, py - y)
        if distance < best_distance:
            best_distance = distance
            best_s = accumulated + fraction * length
        accumulated += length
    return best_s

def sample_s(polyline, target_s):
    accumulated = 0.0
    for i in range(len(polyline) - 1):
        x0, y0 = polyline[i]
        x1, y1 = polyline[i + 1]
        dx, dy = (x1 - x0, y1 - y0)
        length = math.hypot(dx, dy)
        if length < 1e-06:
            continue
        if target_s <= accumulated + length + 1e-06:
            fraction = max(0.0, min(1.0, (target_s - accumulated) / length))
            return (x0 + fraction * dx, y0 + fraction * dy, math.atan2(dy, dx))
        accumulated += length
    return None

def get_speed_limit(lane):
    if lane is None:
        return 0.0
    value = get_attribute(lane, 'speed_limit') or get_attribute(lane, 'maxspeed')
    match = re.search('[0-9]+(?:\\.[0-9]+)?', value)
    if not match:
        return 0.0
    speed = float(match.group())
    if 'km' in value.lower() or 'kph' in value.lower():
        return speed / 3.6
    if 'mph' in value.lower():
        return speed * 0.44704
    return speed / 3.6


def line_length(points):
    length = 0.0
    for i in range(len(points) - 1):
        length += math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
    return length

def direction_at_start(lane):
    points = points_from_linestring(lane.centerline)
    if len(points) < 2:
        return None
    a, b = (points[0], points[1])
    return math.atan2(b[1] - a[1], b[0] - a[0])

def direction_at_end(lane):
    points = points_from_linestring(lane.centerline)
    if len(points) < 2:
        return None
    a, b = (points[-2], points[-1])
    return math.atan2(b[1] - a[1], b[0] - a[0])

def angle_difference(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))

def get_following_chain(graph, start_lane, max_length=100.0):
    chain = [start_lane]
    branch_notes = []
    visited = {int(start_lane.id)}
    total_length = line_length(points_from_linestring(start_lane.centerline))
    for step in range(30):
        if total_length >= max_length:
            break
        current = chain[-1]
        choices = [lane for lane in graph.following(current) if get_attribute(lane, 'subtype') == 'road' and int(lane.id) not in visited]
        if not choices:
            break
        last_heading = direction_at_end(current)
        if last_heading is None:
            break
        candidates = []
        last_xy = points_from_linestring(current.centerline)[-1]
        for lane in choices:
            first_xy = points_from_linestring(lane.centerline)[0]
            gap = math.hypot(first_xy[0] - last_xy[0], first_xy[1] - last_xy[1])
            heading = direction_at_start(lane)
            if heading is None:
                continue
            angle = angle_difference(heading, last_heading)
            candidates.append((angle, gap, lane))
        if not candidates:
            break
        candidates.sort(key=lambda row: (row[0], row[1]))
        if len(candidates) > 1:
            ids = [int(row[2].id) for row in candidates]
            branch_notes.append(f'lanelet {current.id} branches to {ids}; selected {candidates[0][2].id} (straightest branch, not route-aware)')
        best_angle, best_gap, next_lane = candidates[0]
        if best_gap > 2.0 or best_angle > math.radians(75):
            branch_notes.append(f'connection {current.id}->{next_lane.id} is discontinuous: gap {best_gap:.2f} m, yaw {math.degrees(best_angle):.0f} deg')
            break
        chain.append(next_lane)
        visited.add(int(next_lane.id))
        total_length += line_length(points_from_linestring(next_lane.centerline))
    return (chain, branch_notes)

def concatenate_geometry(chain, field):
    points = []
    for lane in chain:
        segment = points_from_linestring(getattr(lane, field))
        if len(segment) < 2:
            break
        if not points:
            points.extend(segment)
        else:
            gap = math.hypot(segment[0][0] - points[-1][0], segment[0][1] - points[-1][1])
            if gap > 2.0:
                break
            points.extend(segment[1:] if gap < 0.05 else segment)
    return points

def add_group(result, group, chain, field, ego_x, ego_y, ego_yaw):
    if not chain:
        return
    path = concatenate_geometry(chain, field)
    if len(path) < 2:
        return
    start_s = project_s(path, ego_x, ego_y)
    speed_limit = get_speed_limit(chain[0])
    for index in range(POINTS_PER_GROUP):
        sample = sample_s(path, start_s + index * POINT_SPACING)
        if sample is None:
            continue
        x, y, heading = sample
        dx, dy = (x - ego_x, y - ego_y)
        local_x = math.cos(ego_yaw) * dx + math.sin(ego_yaw) * dy
        local_y = -math.sin(ego_yaw) * dx + math.cos(ego_yaw) * dy
        relative_heading = heading - ego_yaw
        result[group * 8 + index] = [
            local_x, local_y,
            math.cos(relative_heading), math.sin(relative_heading),
            speed_limit, float(group in (3, 4)), float(group), 1.0
        ]

def make_road_points(graph, current, left, right, ego_x, ego_y, ego_yaw):
    road = np.zeros((48, 8), dtype=np.float32)
    for group in range(6):
        road[group * 8:(group + 1) * 8, 6] = group
    current_chain, current_notes = get_following_chain(graph, current)
    right_chain, right_notes = get_following_chain(graph, right or current)
    left_chain, left_notes = get_following_chain(graph, left or current)
    add_group(road, 0, right_chain, 'rightBound', ego_x, ego_y, ego_yaw)
    add_group(road, 1, left_chain, 'leftBound', ego_x, ego_y, ego_yaw)
    add_group(road, 2, current_chain, 'centerline', ego_x, ego_y, ego_yaw)
    if left is not None:
        add_group(road, 3, left_chain, 'centerline', ego_x, ego_y, ego_yaw)
    if right is not None:
        add_group(road, 4, right_chain, 'centerline', ego_x, ego_y, ego_yaw)
    return (road, current_chain, current_notes + left_notes + right_notes)
