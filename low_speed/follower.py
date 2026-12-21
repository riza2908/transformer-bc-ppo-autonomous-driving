import math
import numpy as np
from settings import MAX_SPEED, MAX_ACCEL, MAX_BRAKE, MAX_LATERAL_ACCEL, POLICY_DT, WAYPOINT_DT


class FollowerSettings:
    dt = POLICY_DT
    waypoint_dt = WAYPOINT_DT
    preview_time_s = 1.0
    kp_lateral = 0.4
    kp_heading = 0.8
    kp_speed = 5.0
    max_lateral_accel = MAX_LATERAL_ACCEL
    max_steering_rate = 0.45
    max_accel = MAX_ACCEL
    max_brake = MAX_BRAKE
    accel_action_limit = 5.0
    steering_action_limit = math.pi / 4.0
    front_gap_m = 10.0
    rear_gap_m = 10.0
    min_ttc_s = 1.5
    road_margin_m = 0.15
    follow_time_s = 1.5
    minimum_front_gap_m = 6.0
    brake_ttc_s = 3.0


class TrajectoryFollower:
    def __init__(self, dt=POLICY_DT, guard_mode='balanced', use_longitudinal_guard=True):
        if guard_mode not in ('balanced', 'strict', 'off'):
            raise ValueError('guard_mode must be balanced, strict, or off')
        self.cfg = FollowerSettings()
        self.cfg.dt = dt
        self.cfg.kp_speed = 1.0 / dt
        self.cfg.guard_mode = guard_mode
        self.cfg.use_longitudinal_guard = use_longitudinal_guard
        self.reset()

    def reset(self):
        self.last_steer = 0.0
        self.last_debug = {}

    def to_world(self, points, ego):
        heading = float(ego.heading)
        c = math.cos(heading)
        s = math.sin(heading)
        rotation = np.array([[c, s], [-s, c]])
        return np.asarray(points) @ rotation + np.asarray(ego.position[:2])

    def to_local(self, points, ego):
        heading = float(ego.heading)
        c = math.cos(heading)
        s = math.sin(heading)
        rotation = np.array([[c, -s], [s, c]])
        return (np.asarray(points) - np.asarray(ego.position[:2])) @ rotation

    def get_lanes(self, ego, road):
        try:
            start, end, lane_id = ego.lane_index
            lanes = road.network.graph[start][end]
            if 0 <= int(lane_id) < len(lanes):
                return lanes
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            pass
        return None

    def lane_center_reference(self, ego, road):
        times = np.arange(1, 6) * self.cfg.waypoint_dt
        distances = max(float(ego.speed), 3.0) * times
        lanes = self.get_lanes(ego, road) if road is not None else None
        if lanes is None:
            return np.column_stack((distances, np.zeros(5)))

        lane = lanes[int(ego.lane_index[2])]
        start_s, _ = lane.local_coordinates(ego.position)
        world_points = np.array([lane.position(start_s + float(d), 0.0) for d in distances])
        return self.to_local(world_points, ego)

    def check_lane_change(self, world_end, ego, road, lanes):
        target_lane = int(np.argmin([
            abs(lane.local_coordinates(world_end)[1]) for lane in lanes
        ]))
        current_lane = int(ego.lane_index[2])

        if abs(target_lane - current_lane) > 1:
            return 'multi_lane_jump', target_lane
        if target_lane == current_lane:
            return None, target_lane

        lane = lanes[target_lane]
        ego_s, _ = lane.local_coordinates(ego.position)
        min_front = 18.0 if self.cfg.guard_mode == 'strict' else self.cfg.front_gap_m
        min_rear = 15.0 if self.cfg.guard_mode == 'strict' else self.cfg.rear_gap_m

        for car in road.vehicles:
            if car is ego:
                continue
            try:
                if car.lane_index[:2] != ego.lane_index[:2]:
                    continue
                if int(car.lane_index[2]) != target_lane:
                    continue

                car_s, _ = lane.local_coordinates(car.position)
                distance = float(car_s - ego_s)
                gap = abs(distance) - (float(ego.LENGTH) + float(car.LENGTH)) / 2.0

                if distance > 0:
                    closing_speed = float(ego.speed) - float(car.speed)
                    min_gap = min_front
                    unsafe_reason = 'unsafe_front_gap'
                else:
                    closing_speed = float(car.speed) - float(ego.speed)
                    min_gap = min_rear
                    unsafe_reason = 'unsafe_rear_gap'

                ttc = gap / closing_speed if closing_speed > 0.01 else float('inf')
                if gap < min_gap or ttc < self.cfg.min_ttc_s:
                    return unsafe_reason, target_lane
            except (AttributeError, TypeError, ValueError):
                continue

        return None, target_lane

    def check_lateral_safety(self, points, ego, road):
        if self.cfg.guard_mode == 'off' or road is None:
            return None, None

        lanes = self.get_lanes(ego, road)
        if lanes is None:
            return None, None

        world_points = self.to_world(points, ego)
        for point in world_points:
            inside_road = False
            for lane in lanes:
                s, lateral = lane.local_coordinates(point)
                width = float(lane.width_at(s)) if hasattr(lane, 'width_at') else float(getattr(lane, 'width', 4.0))
                lane_length = float(getattr(lane, 'length', float('inf')))
                if -2.0 <= s <= lane_length + 2.0 and abs(lateral) <= width / 2.0 + 1e-6:
                    inside_road = True
                    break
            if not inside_road:
                return 'outside_road', None

            right_s, right_y = lanes[0].local_coordinates(point)
            left_s, left_y = lanes[-1].local_coordinates(point)
            right_width = (float(lanes[0].width_at(right_s)) if hasattr(lanes[0], 'width_at')
                           else float(getattr(lanes[0], 'width', 4.0)))
            left_width = (float(lanes[-1].width_at(left_s)) if hasattr(lanes[-1], 'width_at')
                          else float(getattr(lanes[-1], 'width', 4.0)))
            if (right_y < -right_width / 2.0 + self.cfg.road_margin_m or
                    left_y > left_width / 2.0 - self.cfg.road_margin_m):
                return 'near_road_edge', None

        return self.check_lane_change(world_points[-1], ego, road, lanes)

    def check_trajectory(self, trajectory, ego, road):
        if not np.isfinite(trajectory).all():
            return 'non_finite', None
        if np.any(np.diff(np.r_[0.0, trajectory[:, 0]]) < -1e-5):
            return 'non_monotone_dx', None

        # Check the segments between predicted waypoints as well.
        waypoint_times = self.cfg.waypoint_dt * np.arange(1, 6)
        count = int(round(waypoint_times[-1] / self.cfg.dt))
        check_times = np.arange(1, count + 1) * self.cfg.dt
        times = np.r_[0.0, waypoint_times]
        xs = np.interp(check_times, times, np.r_[0.0, trajectory[:, 0]])
        ys = np.interp(check_times, times, np.r_[0.0, trajectory[:, 1]])
        return self.check_lateral_safety(np.column_stack((xs, ys)), ego, road)

    def find_front_vehicle(self, ego, road, target_lane):
        lanes = self.get_lanes(ego, road) if road is not None else None
        if lanes is None:
            return None

        current_lane = int(ego.lane_index[2])
        lane_ids = {current_lane}
        if target_lane is not None and abs(int(target_lane) - current_lane) <= 1:
            lane_ids.add(int(target_lane))

        nearest_car = None
        for lane_id in lane_ids:
            lane = lanes[lane_id]
            ego_s, _ = lane.local_coordinates(ego.position)
            for car in road.vehicles:
                if car is ego:
                    continue
                try:
                    if car.lane_index[:2] != ego.lane_index[:2]:
                        continue
                    if int(car.lane_index[2]) != lane_id:
                        continue
                    car_s, _ = lane.local_coordinates(car.position)
                    if car_s <= ego_s:
                        continue
                    gap = float(car_s - ego_s) - (float(ego.LENGTH) + float(car.LENGTH)) / 2.0
                    if nearest_car is None or gap < nearest_car[0]:
                        nearest_car = (gap, max(float(car.speed), 0.0), lane_id)
                except (AttributeError, IndexError, TypeError, ValueError):
                    continue
        return nearest_car

    def calculate_acceleration(self, target_speed, ego, road, target_lane):
        speed = max(float(ego.speed), 0.0)
        acceleration = self.cfg.kp_speed * (target_speed - speed)
        front = self.find_front_vehicle(ego, road, target_lane) if self.cfg.use_longitudinal_guard else None
        front_gap = float('inf')
        front_ttc = float('inf')
        safe_speed = float(target_speed)

        if front is not None:
            front_gap, front_speed, _ = front
            gap = max(front_gap, 0.0)
            closing = max(speed - front_speed, 0.0)
            if closing > 0.01:
                front_ttc = gap / closing

            speed_cap = front_speed + max(0.0, gap - self.cfg.minimum_front_gap_m) / self.cfg.follow_time_s
            if front_ttc < self.cfg.brake_ttc_s:
                speed_cap = min(speed_cap, front_speed)
            safe_speed = min(safe_speed, speed_cap)
            acceleration = min(acceleration, self.cfg.kp_speed * (safe_speed - speed))

            safe_region = self.cfg.minimum_front_gap_m + self.cfg.follow_time_s * speed
            if closing > 0.01 and gap < safe_region:
                available_gap = max(gap - self.cfg.minimum_front_gap_m, 0.5)
                stopping_acceleration = (front_speed ** 2 - speed ** 2) / (2.0 * available_gap)
                acceleration = min(acceleration, stopping_acceleration)

        acceleration = float(np.clip(acceleration, -self.cfg.max_brake, self.cfg.max_accel))
        brake_guard = acceleration < self.cfg.kp_speed * (target_speed - speed) - 1e-3
        return acceleration, brake_guard, front_gap, front_ttc, safe_speed

    def calculate_steering(self, points, ego):
        speed = max(float(ego.speed), 1.0)
        xs = np.r_[0.0, points[:, 0]]
        ys = np.r_[0.0, points[:, 1]]
        keep = np.r_[True, np.diff(xs) > 1e-6]
        xs, ys = xs[keep], ys[keep]
        if len(xs) < 2:
            self.last_steer = 0.0
            return 0.0, 0.0, 0.0

        lookahead = float(min(max(self.cfg.preview_time_s * speed, 2.0),max(float(xs[-1]), 0.0)))
        target_y = float(np.interp(lookahead, xs, ys))

        x_before = max(0.0, lookahead - 0.5)
        x_after = min(float(xs[-1]), lookahead + 0.5)
        y_before = float(np.interp(x_before, xs, ys))
        y_after = float(np.interp(x_after, xs, ys))
        path_heading = math.atan2(y_after - y_before, max(x_after - x_before, 1e-6))

        correction = self.cfg.kp_lateral * target_y / speed
        lateral_heading = math.asin(float(np.clip(correction, -0.5, 0.5)))
        desired_heading = float(np.clip(path_heading + lateral_heading, -0.5, 0.5))
        yaw_rate = self.cfg.kp_heading * desired_heading

        length = float(getattr(ego, 'LENGTH', 5.0))
        slip_value = length * yaw_rate / (2.0 * speed)
        slip = math.asin(float(np.clip(slip_value, -0.99, 0.99)))
        steering_target = math.atan(2.0 * math.tan(slip))

        lateral_value = length * self.cfg.max_lateral_accel / (2.0 * speed ** 2)
        max_slip = math.asin(float(np.clip(lateral_value, -0.99, 0.99)))
        max_safe_steering = math.atan(2.0 * math.tan(max_slip))
        max_steering = min(self.cfg.steering_action_limit, max_safe_steering)
        steering_target = float(np.clip(steering_target, -max_steering, max_steering))

        max_change = self.cfg.max_steering_rate * self.cfg.dt
        steering = float(np.clip(
            steering_target, self.last_steer - max_change, self.last_steer + max_change
        ))
        self.last_steer = steering
        return steering, lookahead, target_y

    def calculate_target_speed(self, trajectory, ego, fallback):
        if np.isfinite(trajectory[:, 2]).all():
            target_speed = float(np.interp(
                self.cfg.dt,
                [0.0, self.cfg.waypoint_dt],
                [float(ego.speed), float(trajectory[0, 2])],
            ))
            target_speed = float(np.clip(target_speed, 0.0, MAX_SPEED))
        else:
            target_speed = 0.0

        if fallback:
            return target_speed, min(target_speed, float(ego.speed))
        return target_speed, target_speed

    def control(self, trajectory, ego, road=None):
        trajectory = np.asarray(trajectory, dtype=np.float64)
        if trajectory.shape != (5, 3):
            raise ValueError(f'Expected trajectory (5,3), got {trajectory.shape}')

        reason, target_lane = self.check_trajectory(trajectory, ego, road)
        fallback = reason is not None

        if fallback:
            points = self.lane_center_reference(ego, road)
        else:
            points = trajectory[:, :2]

        steering, lookahead, target_y = self.calculate_steering(points, ego)
        raw_speed, target_speed = self.calculate_target_speed(trajectory, ego, fallback)
        acceleration, brake_guard, front_gap, front_ttc, safe_speed = self.calculate_acceleration(
            target_speed, ego, road, None if fallback else target_lane
        )

        action = np.array([
            np.clip(acceleration / self.cfg.accel_action_limit, -1, 1),
            np.clip(steering / self.cfg.steering_action_limit, -1, 1),
        ], dtype=np.float32)
        self.last_debug = {
            'fallback': fallback,
            'fallback_reason': reason,
            'target_lane': target_lane,
            'brake_guard': brake_guard,
            'front_gap_m': front_gap,
            'front_ttc_s': front_ttc,
            'predicted_speed_mps': raw_speed,
            'safe_speed_mps': safe_speed,
            'lookahead_m': round(lookahead, 2),
            'target_y_m': round(target_y, 3),
            'trajectory_end_dy_m': (float(trajectory[-1, 1])
                                    if np.isfinite(trajectory[-1, 1]) else float('nan')),
            'steering_deg': math.degrees(steering),
            'acceleration_mps2': acceleration,
        }
        return action
