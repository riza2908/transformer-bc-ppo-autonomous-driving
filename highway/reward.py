import math

def calculate_reward(speed, reference_speed, ttc, center_distance, lane_width,
                     crashed=False, offroad=False):

    if reference_speed <= 0 or lane_width <= 0:
        raise ValueError('Reference speed and lane width must be positive')

    speed_reward = 1.0 - abs(speed - reference_speed) / reference_speed
    ttc_reward = -max(0.0, 1.0 - max(ttc, 0.0) / 3.0)
    lane_reward = -abs(center_distance) / lane_width
    # A collision or off-road event ends the episode.
    failure_reward = -50.0 if (crashed or offroad) else 0.0

    return {
        'speed': float(speed_reward),
        'ttc': float(ttc_reward),
        'lane': float(lane_reward),
        'failure': float(failure_reward),
        'total': float(speed_reward + ttc_reward + lane_reward + failure_reward),
    }

def highway_reward(ego, road):
    speed = max(0.0, float(ego.speed))
    reference_speed = 30.0
    lane_width = 4.0
    center_distance = 0.0
    ttc = math.inf

    try:
        start, end, lane_id = ego.lane_index
        lanes = road.network.graph[start][end]
        current_lane = lanes[int(lane_id)]

        limit = getattr(current_lane, 'speed_limit', None)
        if limit is not None and math.isfinite(float(limit)) and float(limit) > 0:
            reference_speed = float(limit)

        closest_distance = math.inf
        for lane in lanes:
            s, lateral = lane.local_coordinates(ego.position)
            if abs(lateral) < closest_distance:
                closest_distance = abs(lateral)
                lane_width = float(lane.width_at(s)) if hasattr(lane, 'width_at') else float(getattr(lane, "width", 4.0))
        if math.isfinite(closest_distance):
            center_distance = closest_distance

        ego_s, _ = current_lane.local_coordinates(ego.position)
        for car in road.vehicles:
            if car is ego or car.lane_index != ego.lane_index:
                continue
            front_s, _ = current_lane.local_coordinates(car.position)
            if front_s <= ego_s:
                continue

            gap = max(0.0, front_s - ego_s - (ego.LENGTH + car.LENGTH) / 2.0)
            relative_speed = speed - float(car.speed)
            if relative_speed > 0.01:
                ttc = min(ttc, gap / relative_speed)

    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        pass

    return calculate_reward(
        speed=speed,
        reference_speed=reference_speed,
        ttc=ttc,
        center_distance=center_distance,
        lane_width=max(lane_width, 0.01),
        crashed=bool(ego.crashed),
        offroad=not bool(ego.on_road),
    )
