
#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from visualization_msgs.msg import (
    InteractiveMarkerControl,
    InteractiveMarker,
    Marker,
    InteractiveMarkerFeedback
)

from interactive_markers.interactive_marker_server import (
    InteractiveMarkerServer
)

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Header


class InteractiveObstacleNode(Node):

    def __init__(self):

        super().__init__('interactive_obstacle_node')

        # ---------------------------------------------------------
        # PARAMETERS
        # ---------------------------------------------------------

        self.declare_parameter('base_frame', 'fr3_link0')
        self.declare_parameter('obstacle_topic', '/obstacle_pose')
        self.declare_parameter('marker_namespace', 'obstacle_marker')

        self.declare_parameter(
            'initial_position',
            [-0.2, 0.0, 1.3]
        )

        self.declare_parameter('marker_scale', 0.15)

        self.base_frame = self.get_parameter(
            'base_frame'
        ).value

        self.obstacle_topic = self.get_parameter(
            'obstacle_topic'
        ).value

        self.marker_namespace = self.get_parameter(
            'marker_namespace'
        ).value

        self.initial_position = self.get_parameter(
            'initial_position'
        ).value

        self.marker_scale = float(
            self.get_parameter('marker_scale').value
        )

        # ---------------------------------------------------------
        # PUBLISHER
        # ---------------------------------------------------------

        self.obstacle_publisher = self.create_publisher(
            PoseStamped,
            self.obstacle_topic,
            10
        )

        # ---------------------------------------------------------
        # INTERACTIVE MARKER SERVER
        # ---------------------------------------------------------

        self.server = InteractiveMarkerServer(
            self,
            self.marker_namespace
        )

        # ---------------------------------------------------------
        # CREATE MARKER
        # ---------------------------------------------------------

        self.create_interactive_marker()

        # ---------------------------------------------------------
        # FEEDBACK SUBSCRIBER
        # ---------------------------------------------------------

        feedback_topic = (
            '/' + self.marker_namespace + '/feedback'
        )

        self.marker_subscription = self.create_subscription(
            InteractiveMarkerFeedback,
            feedback_topic,
            self.marker_callback,
            10
        )

        self.get_logger().info(
            'Interactive obstacle initialized.'
        )

        self.get_logger().info(
            f'Publishing obstacle pose: {self.obstacle_topic}'
        )

        self.get_logger().info(
            f'Feedback topic: {feedback_topic}'
        )

    # =============================================================
    # ADD 6-DOF CONTROL
    # =============================================================

    def add_6dof_control(self, axis, mode, name):

        control = InteractiveMarkerControl()

        control.orientation.w = 1.0

        if axis == 'x':
            control.orientation.x = 1.0

        elif axis == 'y':
            control.orientation.y = 1.0

        elif axis == 'z':
            control.orientation.z = 1.0

        control.name = name

        control.orientation_mode = (
            InteractiveMarkerControl.FIXED
        )

        control.interaction_mode = mode

        self.int_marker.controls.append(control)

    # =============================================================
    # CREATE INTERACTIVE MARKER
    # =============================================================

    def create_interactive_marker(self):

        self.int_marker = InteractiveMarker()

        self.int_marker.header.frame_id = self.base_frame

        self.int_marker.header.stamp = (
            self.get_clock().now().to_msg()
        )

        self.int_marker.name = 'obstacle'

        self.int_marker.description = '6-DOF Obstacle'

        self.int_marker.scale = 0.3

        # ---------------------------------------------------------
        # INITIAL POSITION
        # ---------------------------------------------------------

        self.int_marker.pose.position.x = float(
            self.initial_position[0]
        )

        self.int_marker.pose.position.y = float(
            self.initial_position[1]
        )

        self.int_marker.pose.position.z = float(
            self.initial_position[2]
        )

        self.int_marker.pose.orientation.w = 1.0

        # ---------------------------------------------------------
        # VISUAL SPHERE
        # ---------------------------------------------------------

        obstacle_marker = Marker()

        obstacle_marker.type = Marker.SPHERE

        obstacle_marker.action = Marker.ADD

        obstacle_marker.scale.x = self.marker_scale
        obstacle_marker.scale.y = self.marker_scale
        obstacle_marker.scale.z = self.marker_scale

        obstacle_marker.color.r = 1.0
        obstacle_marker.color.g = 0.1
        obstacle_marker.color.b = 0.1
        obstacle_marker.color.a = 0.8

        visual_control = InteractiveMarkerControl()

        visual_control.name = 'obstacle_visual'

        visual_control.always_visible = True

        visual_control.interaction_mode = (
            InteractiveMarkerControl.NONE
        )

        visual_control.markers.append(obstacle_marker)

        self.int_marker.controls.append(visual_control)

        # ---------------------------------------------------------
        # ROTATION CONTROLS
        # ---------------------------------------------------------

        self.add_6dof_control(
            'x',
            InteractiveMarkerControl.ROTATE_AXIS,
            'rotate_x'
        )

        self.add_6dof_control(
            'y',
            InteractiveMarkerControl.ROTATE_AXIS,
            'rotate_y'
        )

        self.add_6dof_control(
            'z',
            InteractiveMarkerControl.ROTATE_AXIS,
            'rotate_z'
        )

        # ---------------------------------------------------------
        # TRANSLATION CONTROLS
        # ---------------------------------------------------------

        self.add_6dof_control(
            'x',
            InteractiveMarkerControl.MOVE_AXIS,
            'move_x'
        )

        self.add_6dof_control(
            'y',
            InteractiveMarkerControl.MOVE_AXIS,
            'move_y'
        )

        self.add_6dof_control(
            'z',
            InteractiveMarkerControl.MOVE_AXIS,
            'move_z'
        )

        # ---------------------------------------------------------
        # INSERT MARKER
        # ---------------------------------------------------------

        self.server.insert(self.int_marker)

        self.server.applyChanges()

        # Publish initial pose.

        self.publish_obstacle_pose(self.int_marker.pose)

    # =============================================================
    # INTERACTIVE MARKER FEEDBACK CALLBACK
    # =============================================================

    def marker_callback(self, feedback):

        if feedback.marker_name != self.int_marker.name:
            return

        if feedback.event_type in (
            InteractiveMarkerFeedback.POSE_UPDATE,
            InteractiveMarkerFeedback.MOUSE_UP
        ):

            self.publish_obstacle_pose(feedback.pose)

    # =============================================================
    # PUBLISH OBSTACLE POSE
    # =============================================================

    def publish_obstacle_pose(self, pose):

        msg = PoseStamped()

        msg.header = Header()

        msg.header.stamp = self.get_clock().now().to_msg()

        msg.header.frame_id = self.base_frame

        msg.pose = pose

        self.obstacle_publisher.publish(msg)

        # self.get_logger().info(
        #     f'Obstacle position: '
        #     f'x={pose.position.x:.3f}, '
        #     f'y={pose.position.y:.3f}, '
        #     f'z={pose.position.z:.3f}'
        # )


# =============================================================
# MAIN
# =============================================================

def main(args=None):

    rclpy.init(args=args)

    node = InteractiveObstacleNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':

    main()
