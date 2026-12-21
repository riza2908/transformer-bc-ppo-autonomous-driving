import json
import math
from pathlib import Path
import select
import subprocess
import sys

import numpy as np

def worker(model_dir, checkpoint):
    sys.path.insert(0, str(Path(model_dir).expanduser().resolve()))
    import torch
    from model import TrajectoryTransformer
    torch.set_num_threads(1)
    model = TrajectoryTransformer()
    weights = torch.load(Path(checkpoint).expanduser(), map_location='cpu', weights_only=True)
    if 'actor' in weights:
        weights = weights['actor']
    model.load_state_dict(weights, strict=True)
    model.eval()
    print(json.dumps({'ready': True}), flush=True)
    for line in sys.stdin:
        try:
            obs = json.loads(line)
            tensors = {key: torch.tensor(value, dtype=torch.float32).unsqueeze(0) for key, value in obs.items()}
            with torch.inference_mode():
                points = model(tensors)[0].numpy()
            if points.shape != (5, 3) or not np.isfinite(points).all():
                raise ValueError('Invalid prediction')
            print(json.dumps({'points': points.tolist()}), flush=True)
        except Exception as error:
            print(json.dumps({'error': str(error)}), flush=True)

def local_points_to_map(points, x, y, yaw, speed):
    result = [(x, y, yaw, speed, 0.0, 0.0)]
    px, py, previous_v, relative_yaw = (0.0, 0.0, speed, 0.0)
    c, s = (math.cos(yaw), math.sin(yaw))
    for i, (dx, dy, v) in enumerate(points):
        delta_x, delta_y = (dx - px, dy - py)
        if math.hypot(delta_x, delta_y) > 1e-05:
            chord_yaw = math.atan2(delta_y, delta_x)
            angle = chord_yaw - relative_yaw
            relative_yaw += 2.0 * math.atan2(math.sin(angle), math.cos(angle))
        result.append((
            x + c * dx - s * dy, y + s * dx + c * dy,
            yaw + relative_yaw, float(v), (float(v) - previous_v) / 0.4,
            (i + 1) * 0.4
        ))
        px, py, previous_v = (dx, dy, float(v))
    return result


def main():
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from nav_msgs.msg import Path as PathMsg
    from geometry_msgs.msg import PoseStamped
    from autoware_planning_msgs.msg import Trajectory, TrajectoryPoint
    from observation_adapter import ObservationAdapter, stamp_ns

    class PPOInference(ObservationAdapter):

        def __init__(self):
            super().__init__()
            default_dir = Path.home() / 'Python/Transformer_BC_PPO_LowSpeed'
            self.declare_parameter('model_dir', str(default_dir))
            self.declare_parameter('checkpoint', str(default_dir / 'ppo_runs_low_speed_recovery_100/best_rl_transformer.pth'))
            self.declare_parameter('model_python', sys.executable)
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
            self.path_pub = self.create_publisher(PathMsg, '/planning/ppo_shadow_path', qos)
            self.traj_pub = self.create_publisher(Trajectory, '/planning/ppo_shadow_trajectory', qos)
            command = [
                self.get_parameter('model_python').value,
                '-u', str(Path(__file__).resolve()), '--worker',
                self.get_parameter('model_dir').value,
                self.get_parameter('checkpoint').value,
            ]
            self.worker = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, bufsize=1
            )
            try:
                if not self.read_worker(30.0).get('ready'):
                    raise RuntimeError('Model worker did not start')
            except Exception:
                self.stop_worker()
                raise
            self.get_logger().info('PPO loaded. Publishing candidate trajectories only.')
            self.count = 0

        def read_worker(self, timeout):
            ready, _, _ = select.select([self.worker.stdout], [], [], timeout)
            if not ready:
                raise TimeoutError('Model worker timeout')
            line = self.worker.stdout.readline()
            if not line:
                raise RuntimeError('Model worker stopped; check Python path and checkpoint')
            return json.loads(line)

        def stop_worker(self):
            if self.worker.poll() is None:
                self.worker.terminate()
                try:
                    self.worker.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.worker.kill()
                    self.worker.wait()

        def make_observation(self, road):
            obs = super().make_observation(road)
            # Low-speed model was trained with a 4 m/s lane speed limit.
            road_input = obs['road_points'].copy()
            valid = road_input[:, 7] > 0.5
            road_input[valid, 4] = np.minimum(road_input[valid, 4], 4.0)
            model_obs = dict(obs, road_points=road_input)
            try:
                now = self.get_clock().now().nanoseconds
                msg = self.odom_msg
                age = (now - stamp_ns(msg.header.stamp)) / 1000000000.0
                if not 0 <= age <= 0.5:
                    return obs
                if not all((np.isfinite(a).all() for a in model_obs.values())):
                    return obs
                if self.worker.poll() is not None:
                    return obs
                self.worker.stdin.write(json.dumps({k: v.tolist() for k, v in model_obs.items()}) + '\n')
                self.worker.stdin.flush()
                output = self.read_worker(1.0)
                if 'error' in output:
                    raise ValueError(output['error'])
                points = np.asarray(output['points'], dtype=float)
                if points.shape != (5, 3) or not np.isfinite(points).all():
                    raise ValueError('Invalid shape/NaN')
                self.publish_prediction(points)
            except Exception as error:
                self.get_logger().error(f'PPO inference stopped: {error}')
                self.stop_worker()
            return obs

        def publish_prediction(self, points):
            frame = self.history[-1]
            msg = self.odom_msg
            speed = float(frame['ego_features'][0])
            values = local_points_to_map(points, *frame['position'], frame['heading'], speed)
            traj = Trajectory()
            traj.header = msg.header
            path = PathMsg()
            path.header = msg.header
            for x, y, yaw, v, a, t in values:
                point = TrajectoryPoint()
                point.pose.position.x = float(x)
                point.pose.position.y = float(y)
                point.pose.position.z = float(msg.pose.pose.position.z)
                point.pose.orientation.z = math.sin(yaw / 2)
                point.pose.orientation.w = math.cos(yaw / 2)
                point.longitudinal_velocity_mps = float(v)
                point.acceleration_mps2 = float(a)
                ns = round(t * 1000000000.0)
                point.time_from_start.sec = ns // 1000000000
                point.time_from_start.nanosec = ns % 1000000000
                traj.points.append(point)
                pose = PoseStamped()
                pose.header = traj.header
                pose.pose = point.pose
                path.poses.append(pose)
            self.traj_pub.publish(traj)
            self.path_pub.publish(path)
            self.count += 1
            if self.count % 5 == 1:
                acc = np.diff(np.r_[speed, points[:, 2]]) / 0.4
                self.get_logger().info(
                    f'PPO: ego={speed:.2f} v1={points[0, 2]:.2f} v5={points[-1, 2]:.2f} '
                    f'dx5={points[-1, 0]:.2f} dy5={points[-1, 1]:+.2f} '
                    f'a=[{acc.min():+.2f},{acc.max():+.2f}] m/s2'
                )
    rclpy.init()
    node = None
    try:
        node = PPOInference()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.stop_worker()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        worker(sys.argv[2], sys.argv[3])
    else:
        main()
