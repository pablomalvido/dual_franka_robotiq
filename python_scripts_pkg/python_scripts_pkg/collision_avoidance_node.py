
#!/usr/bin/env python3

import math
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration

from geometry_msgs.msg import PoseStamped, PointStamped
from tf2_ros import Buffer, TransformListener, TransformException
from tf2_geometry_msgs import do_transform_point

from custom_msgs.msg import SecondaryTaskVelocity


class FR3CollisionAvoidance(Node):

    def __init__(self):

        super().__init__('fr3_collision_avoidance')

        # ---------------------------------------------------------
        # PARAMETERS
        # ---------------------------------------------------------

        self.declare_parameter(
            'base_frame', 'fr3_link0'
        )

        self.declare_parameter(
            'chain_frames',
            [
                'fr3_link0',
                'fr3_link1',
                'fr3_link2',
                'fr3_link3',
                'fr3_link4',
                'fr3_link5',
                'fr3_link6',
                'fr3_link7',
                'fr3_link8'
            ]
        )

        self.declare_parameter(
            'obstacle_topic', '/obstacle_pose'
        )

        self.declare_parameter(
            'output_topic', '/fr3/secondary_task_velocity'
        )

        self.declare_parameter(
            'sample_spacing', 0.10
        )

        self.declare_parameter(
            'influence_distance', 0.30
        )

        self.declare_parameter(
            'min_distance', 0.10
        )

        self.declare_parameter(
            'max_velocity', 0.15
        )

        self.declare_parameter(
            'exponential_gain', 10.0
        )

        self.declare_parameter(
            'update_rate', 100.0
        )

        self.declare_parameter(
            'tf_timeout', 0.1
        )

        self.base_frame = self.get_parameter(
            'base_frame'
        ).value

        self.chain_frames = self.get_parameter(
            'chain_frames'
        ).value

        self.sample_spacing = float(
            self.get_parameter('sample_spacing').value
        )

        self.influence_distance = float(
            self.get_parameter('influence_distance').value
        )

        self.min_distance = float(
            self.get_parameter('min_distance').value
        )

        self.max_velocity = float(
            self.get_parameter('max_velocity').value
        )

        self.exponential_gain = float(
            self.get_parameter('exponential_gain').value
        )

        self.tf_timeout = float(
            self.get_parameter('tf_timeout').value
        )

        update_rate = float(
            self.get_parameter('update_rate').value
        )

        # ---------------------------------------------------------
        # PARAMETER VALIDATION
        # ---------------------------------------------------------

        if len(self.chain_frames) < 2:
            raise ValueError(
                'chain_frames must contain at least two frames.'
            )

        if self.sample_spacing <= 0.0:
            raise ValueError('sample_spacing must be positive.')

        if self.influence_distance <= 0.0:
            raise ValueError('influence_distance must be positive.')
        
        if self.min_distance <= 0.0:
            raise ValueError('min_distance must be positive.')

        if self.max_velocity < 0.0:
            raise ValueError('max_velocity cannot be negative.')

        if self.exponential_gain <= 0.0:
            raise ValueError('exponential_gain must be positive.')

        if update_rate <= 0.0:
            raise ValueError('update_rate must be positive.')

        # ---------------------------------------------------------
        # TF2
        # ---------------------------------------------------------

        self.tf_buffer = Buffer()

        self.tf_listener = TransformListener(
            self.tf_buffer,
            self
        )

        # ---------------------------------------------------------
        # OBSTACLE STATE
        # ---------------------------------------------------------

        self.obstacle_position_base = None

        # ---------------------------------------------------------
        # SUBSCRIBER
        # ---------------------------------------------------------

        obstacle_topic = self.get_parameter(
            'obstacle_topic'
        ).value

        self.obstacle_sub = self.create_subscription(
            PoseStamped,
            obstacle_topic,
            self.obstacle_callback,
            10
        )

        # ---------------------------------------------------------
        # PUBLISHER
        # ---------------------------------------------------------

        output_topic = self.get_parameter(
            'output_topic'
        ).value

        self.velocity_pub = self.create_publisher(
            SecondaryTaskVelocity,
            output_topic,
            10
        )

        # ---------------------------------------------------------
        # TIMER
        # ---------------------------------------------------------

        self.timer = self.create_timer(
            1.0 / update_rate,
            self.update
        )

        self.get_logger().info(
            'FR3 collision avoidance node initialized.'
        )

        self.get_logger().info(
            f'Base frame: {self.base_frame}'
        )

        self.get_logger().info(
            f'Chain frames: {self.chain_frames}'
        )

    # =============================================================
    # OBSTACLE CALLBACK
    # =============================================================

    def obstacle_callback(self, msg):

        try:

            # Transform obstacle position into robot base frame.

            transform = self.tf_buffer.lookup_transform(
                self.base_frame,
                msg.header.frame_id,
                Time(),
                timeout=Duration(seconds=self.tf_timeout)
            )

            obstacle_point = PointStamped()

            obstacle_point.header = msg.header

            obstacle_point.point = msg.pose.position

            obstacle_base = do_transform_point(
                obstacle_point,
                transform
            )

            self.obstacle_position_base = np.array([
                obstacle_base.point.x,
                obstacle_base.point.y,
                obstacle_base.point.z
            ])

        except TransformException as ex:

            self.get_logger().warning(
                f'Could not transform obstacle pose: {ex}'
            )

    # =============================================================
    # QUATERNION TO ROTATION MATRIX
    # =============================================================

    @staticmethod
    def quaternion_to_rotation_matrix(q):

        x = q.x
        y = q.y
        z = q.z
        w = q.w

        return np.array([

            [
                1.0 - 2.0 * (y*y + z*z),
                2.0 * (x*y - z*w),
                2.0 * (x*z + y*w)
            ],

            [
                2.0 * (x*y + z*w),
                1.0 - 2.0 * (x*x + z*z),
                2.0 * (y*z - x*w)
            ],

            [
                2.0 * (x*z - y*w),
                2.0 * (y*z + x*w),
                1.0 - 2.0 * (x*x + y*y)
            ]

        ])

    # =============================================================
    # GET FRAME TRANSFORM
    # =============================================================

    def get_frame_transform(self, frame_name):

        transform = self.tf_buffer.lookup_transform(
            self.base_frame,
            frame_name,
            Time(),
            timeout=Duration(seconds=self.tf_timeout)
        )

        translation = transform.transform.translation

        rotation = transform.transform.rotation

        position_base = np.array([
            translation.x,
            translation.y,
            translation.z
        ])

        rotation_base_frame = (
            self.quaternion_to_rotation_matrix(rotation)
        )

        return position_base, rotation_base_frame

    # =============================================================
    # GENERATE CONTROL POINTS ALONG THE KINEMATIC CHAIN
    # =============================================================

    def generate_control_points(self):

        control_points = []

        for i in range(len(self.chain_frames) - 1):

            previous_frame = self.chain_frames[i]

            next_frame = self.chain_frames[i + 1]

            # Get both frame positions in robot base coordinates.

            p0, R0 = self.get_frame_transform(
                previous_frame
            )

            p1, _ = self.get_frame_transform(
                next_frame
            )

            # Distance between consecutive frames.

            segment_vector = p1 - p0

            segment_length = np.linalg.norm(segment_vector)

            # Number of subdivisions.
            # Actual spacing will be <= sample_spacing.

            num_segments = max(
                1,
                int(math.ceil(
                    segment_length / self.sample_spacing
                ))
            )

            # Generate points along the straight segment.

            for j in range(num_segments + 1):

                alpha = j / num_segments

                point_base = (
                    p0 + alpha * segment_vector
                )

                # Express point position relative to previous frame.

                point_offset = (
                    R0.T @ (point_base - p0)
                )

                control_points.append({

                    'previous_frame': previous_frame,

                    'frame_index': i,

                    'point_base': point_base,

                    'point_offset': point_offset

                })

        return control_points

    # =============================================================
    # FIND CLOSEST CONTROL POINT TO OBSTACLE
    # =============================================================

    def find_closest_control_point(self, control_points):

        obstacle = self.obstacle_position_base

        closest_point = None

        minimum_distance = float('inf')

        for point in control_points:

            point_position = point['point_base']

            distance_vector = (
                point_position - obstacle
            )

            distance = np.linalg.norm(
                distance_vector
            )

            if distance < minimum_distance:

                minimum_distance = distance

                closest_point = point

        return closest_point, minimum_distance

    # =============================================================
    # COMPUTE REPULSIVE VELOCITY
    # =============================================================

    def calculate_repulsive_velocity(
        self,
        point_position,
        obstacle_position,
        distance
    ):

        # No collision avoidance outside influence distance.

        if distance >= self.influence_distance:

            return np.zeros(3)

        # Direction of maximum distance increase.
        #
        # This is the unit vector pointing FROM the obstacle
        # TO the robot control point.

        direction = (
            point_position - obstacle_position
        )

        direction_norm = np.linalg.norm(direction)

        # Direction is undefined if both positions coincide.

        if direction_norm < 1e-9:

            return np.zeros(3)

        direction = direction / direction_norm

        # Exponentially increasing velocity as distance decreases.
        #
        # At distance = influence_distance:
        # velocity magnitude = 0
        #
        # At distance = 0:
        # velocity magnitude = max_velocity

        gain = self.exponential_gain

        influence = self.influence_distance

        numerator = (
            math.exp(-gain * max((distance-self.min_distance),0.0))
            -
            math.exp(-gain * (influence-self.min_distance))
        )

        denominator = (
            1.0 - math.exp(-gain * (influence-self.min_distance))
        )

        velocity_magnitude = (
            self.max_velocity *
            numerator / denominator
        )

        velocity_magnitude = np.clip(
            velocity_magnitude,
            0.0,
            self.max_velocity
        )

        # Desired velocity expressed in robot base coordinates.

        velocity_base = (
            velocity_magnitude * direction
        )

        return velocity_base

    # =============================================================
    # PUBLISH RESULT
    # =============================================================

    def publish_result(
        self,
        closest_point=None,
        distance=float('inf'),
        velocity=None
    ):

        msg = SecondaryTaskVelocity()

        msg.header.stamp = self.get_clock().now().to_msg()

        msg.header.frame_id = self.base_frame

        if velocity is None:

            velocity = np.zeros(3)

        msg.velocity.x = float(velocity[0])
        msg.velocity.y = float(velocity[1])
        msg.velocity.z = float(velocity[2])

        msg.distance = float(distance)

        if closest_point is not None:

            msg.previous_frame = (
                closest_point['previous_frame']
            )

            msg.frame_index = int(
                closest_point['frame_index']
            )

            offset = closest_point['point_offset']

            msg.point_offset.x = float(offset[0])
            msg.point_offset.y = float(offset[1])
            msg.point_offset.z = float(offset[2])

            position = closest_point['point_base']

            msg.control_point_position.x = float(position[0])
            msg.control_point_position.y = float(position[1])
            msg.control_point_position.z = float(position[2])

        self.velocity_pub.publish(msg)

    # =============================================================
    # MAIN UPDATE LOOP
    # =============================================================

    def update(self):

        # No obstacle information available.

        if self.obstacle_position_base is None:

            self.publish_result()

            return

        try:

            # -----------------------------------------------------
            # 1. Generate control points along robot links.
            # -----------------------------------------------------

            control_points = self.generate_control_points()

            if not control_points:

                self.publish_result()

                return

            # -----------------------------------------------------
            # 2. Find closest control point to obstacle.
            # -----------------------------------------------------

            closest_point, distance = (
                self.find_closest_control_point(
                    control_points
                )
            )

            if closest_point is None:

                self.publish_result()

                return

            # -----------------------------------------------------
            # 3. Check influence distance.
            # -----------------------------------------------------

            if distance >= self.influence_distance:

                # No repulsive velocity is computed.

                self.publish_result(
                    closest_point=closest_point,
                    distance=distance,
                    velocity=np.zeros(3)
                )

                return

            # -----------------------------------------------------
            # 4. Calculate repulsive Cartesian velocity.
            # -----------------------------------------------------

            velocity = self.calculate_repulsive_velocity(

                closest_point['point_base'],

                self.obstacle_position_base,

                distance
            )

            # -----------------------------------------------------
            # 5. Publish secondary task information.
            # -----------------------------------------------------

            self.publish_result(

                closest_point=closest_point,

                distance=distance,

                velocity=velocity
            )

        except TransformException as ex:

            self.get_logger().warning(
                f'TF lookup failed during update: {ex}'
            )

            # Publish zero velocity if robot transforms are missing.

            self.publish_result()

        except Exception as ex:

            self.get_logger().error(
                f'Collision avoidance error: {ex}'
            )

            self.publish_result()


# =============================================================
# MAIN
# =============================================================

def main(args=None):

    rclpy.init(args=args)

    node = FR3CollisionAvoidance()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.publish_result()

        node.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':

    main()
