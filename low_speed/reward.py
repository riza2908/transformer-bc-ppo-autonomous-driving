import math
from settings import TARGET_SPEED, POLICY_DT


def calculate_reward(speed, reference_speed, ttc, center_distance, lane_width,
                     crashed=False, offroad=False, headway_penalty=0.0, comfort_penalty=0.0):
    if lane_width <= 0 or reference_speed < 0:
        raise ValueError('Invalid reference speed or lane width')
    speed_reward = 1.0 - abs(speed - reference_speed) / TARGET_SPEED
    ttc_reward = -max(0.0, 1.0 - max(ttc, 0.0) / 3.0) - headway_penalty
    lane_reward = -abs(center_distance) / lane_width
    failure_reward = -50.0 if (crashed or offroad) else 0.0
    return {
        'speed': float(speed_reward), 'ttc': float(ttc_reward),
        'lane': float(lane_reward), 'failure': float(failure_reward),
        'comfort': -float(comfort_penalty),
        'total': float(speed_reward + ttc_reward + lane_reward + failure_reward - comfort_penalty),
    }


def highway_reward(ego, road, observation=None):
    speed = max(0.0, float(ego.speed))
    reference_speed = TARGET_SPEED
    lane_width = 4.0
    center_distance = 0.0
    ttc = math.inf
    headway_penalty = 0.0

    try:
        start, end, lane_id = ego.lane_index
        lanes = road.network.graph[start][end]
        lane = lanes[int(lane_id)]
        limit = getattr(lane, 'speed_limit', None)
        if limit is not None and float(limit) > 0:
            reference_speed = min(TARGET_SPEED, float(limit))
        closest = min(lanes, key=lambda l: abs(l.local_coordinates(ego.position)[1]))
        s, lateral = closest.local_coordinates(ego.position)
        lane_width = float(closest.width_at(s))
        center_distance = abs(lateral)
        ego_s, _ = lane.local_coordinates(ego.position)

        for car in road.vehicles:
            if car is ego or car.lane_index != ego.lane_index:
                continue
            front_s, _ = lane.local_coordinates(car.position)
            if front_s <= ego_s:
                continue
            gap = max(0.0, front_s - ego_s - (ego.LENGTH + car.LENGTH) / 2.0)
            front_speed = max(0.0, float(car.speed))
            closing = speed - front_speed
            if closing > 0.01:
                ttc = min(ttc, gap / closing)

            safe_target = front_speed + max(0.0, gap - 6.0) / 1.5
            if gap < 6.0:
                safe_target = min(safe_target, front_speed * gap / 6.0)
            reference_speed = min(reference_speed, safe_target)
            desired_gap = 3.0 + 1.5 * speed
            headway_penalty = max(headway_penalty, max(0.0, 1.0 - gap / desired_gap))
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        pass

    comfort = 0.0
    if observation is not None:
        from settings import POLICY_DT
        a_prev, a_now = observation['ego_history'][-2:, 1]
        jerk = (float(a_now) - float(a_prev)) / POLICY_DT
        comfort = 0.03 * (float(a_now) / 1.5)**2 + 0.01 * min((jerk / 3.0)**2, 9.0)

    return calculate_reward(speed, reference_speed, ttc, center_distance, lane_width,
                            crashed=bool(ego.crashed), offroad=not bool(ego.on_road),
                            headway_penalty=headway_penalty, comfort_penalty=comfort)


def extra_reward(ego, road, initial_lane, vehicles, old_lane, fallback,
                 steering_deg, previous_steering_deg):
    penalty = 0.5 * int(fallback)

    penalty += 0.06 * min((steering_deg / 10.0)**2, 9.0)
    steering_rate = (steering_deg - previous_steering_deg) / POLICY_DT
    penalty += 0.08 * min((steering_rate / 30.0)**2, 9.0)
    lane = road.network.get_lane(initial_lane if vehicles == 0 else ego.lane_index)
    s, offset = lane.local_coordinates(ego.position)
    width = max(float(lane.width_at(s)), 1.0)
    heading = float(ego.heading) - float(lane.heading_at(s))
    heading = math.atan2(math.sin(heading), math.cos(heading))
    if vehicles == 0:
        penalty += 1.2 * min(abs(float(offset)) / width, 2.0)
        penalty += 0.3 * min(abs(heading) / 0.2, 2.0)
        penalty += 0.5 * int(ego.lane_index != old_lane)
    else:
        penalty += 0.1 * min(abs(heading) / 0.2, 2.0)
    return -penalty
