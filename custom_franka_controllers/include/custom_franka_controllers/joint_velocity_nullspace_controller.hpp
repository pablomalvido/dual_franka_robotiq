// Copyright (c) 2023 Franka Robotics GmbH
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <string>
#include <vector>
#include <memory>
#include <limits>

#include <Eigen/Dense>

#include <controller_interface/controller_interface.hpp>
#include <rclcpp/rclcpp.hpp>

#include <franka/robot_state.h>
#include <franka/model.h>
#include "franka_semantic_components/franka_robot_model.hpp"

#include <custom_msgs/msg/secondary_task_velocity.hpp>

#include <kdl/chain.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <kdl/chainjnttojacsolver.hpp>
#include <kdl/jacobian.hpp>
#include <kdl/jntarray.hpp>
#include <kdl/frames.hpp>

using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

namespace custom_franka_controllers {

/**
 * The joint velocity nullspace controller
 */
class JointVelocityNullspaceController : public controller_interface::ControllerInterface {
 public:
  [[nodiscard]] controller_interface::InterfaceConfiguration command_interface_configuration()
      const override;
  [[nodiscard]] controller_interface::InterfaceConfiguration state_interface_configuration()
      const override;
  controller_interface::return_type update(const rclcpp::Time& time,
                                           const rclcpp::Duration& period) override;
  CallbackReturn on_init() override;
  CallbackReturn on_configure(const rclcpp_lifecycle::State& previous_state) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State& previous_state) override;

 private:
    std::string arm_id_;
    std::string robot_description_;
    bool is_gazebo{false};
    rclcpp::Duration elapsed_time_ = rclcpp::Duration(0, 0);
    static constexpr int num_joints = 7;

    using Vector7d = Eigen::Matrix<double, 7, 1>;
    using Matrix67d = Eigen::Matrix<double, 6, 7>;
    using Matrix37d = Eigen::Matrix<double, 3, 7>;


    // Primary task: KDL chain from robot base to end effector
    KDL::Chain primary_chain_;

    std::unique_ptr<KDL::ChainJntToJacSolver> primary_jacobian_solver_;

    // Secondary task: KDL chain from robot base to the link containing P
    KDL::Chain secondary_chain_;

    std::unique_ptr<KDL::ChainJntToJacSolver> secondary_jacobian_solver_;
    std::unique_ptr<KDL::ChainFkSolverPos_recursive> secondary_fk_solver_;

    // Mapping between secondary KDL chain joints and FR3 joints.
    // Each entry identifies the corresponding index in q_.
    std::vector<int> secondary_chain_joint_indices_;

    // Joint acceleration limits (rad/s^2).
    // Configure these according to your application.
    Vector7d max_joint_acceleration_{10,10,10,10,10,10,10}; //Not used

    // Previous commanded velocity
    Vector7d previous_joint_velocity_command_{Vector7d::Zero()}; //Not used

    // Robot state
    bool read_robot_state(Vector7d& q, Vector7d& dq);

    // Primary task
    bool calculate_primary_jacobian(
        Eigen::MatrixXd& J1,
        bool position_only);

    void calculate_primary_velocity(
        const Vector7d& q,
        Eigen::VectorXd& x1_dot_desired,
        bool position_only);

    // Secondary task
    bool calculate_secondary_jacobian(
        franka::Frame secondary_frame,
        const Eigen::Vector3d& secondary_point_offset,
        Matrix37d& J2);

    void calculate_secondary_task(
        Matrix37d& J2,
        Eigen::Vector3d& x2_dot_desired);

    // Mathematical utilities
    Eigen::MatrixXd pseudoinverse(
        const Eigen::MatrixXd& J);

    // ROS 2 subscriber callback
    void secondary_task_callback(
        const custom_msgs::msg::SecondaryTaskVelocity::SharedPtr msg);

    // Secondary task subscriber
    rclcpp::Subscription<
        custom_msgs::msg::SecondaryTaskVelocity>::SharedPtr
        secondary_task_subscriber_;

    // Latest secondary task information
    std::string secondary_frame_name_;
    std::string secondary_frame_name_updated_;

    Eigen::Vector3d secondary_point_offset_{Eigen::Vector3d::Zero()};
    Eigen::Vector3d secondary_point_offset_updated_{Eigen::Vector3d::Zero()};

    Eigen::Vector3d secondary_velocity_{Eigen::Vector3d::Zero()};
    Eigen::Vector3d secondary_velocity_updated_{Eigen::Vector3d::Zero()};
    Eigen::Vector3d secondary_velocity_cmd_{Eigen::Vector3d::Zero()};

    double secondary_distance_{std::numeric_limits<double>::infinity()};

    bool secondary_task_received_{false};

    Vector7d limit_joint_velocities(
        const Vector7d& requested_velocity,
        const rclcpp::Duration& period);

    const Vector7d max_joint_velocity_ = [] {
        Vector7d limits;
        limits <<
            1.5,
            1.5,
            1.5,
            1.5,
            2.5,
            2.5,
            2.5;
        return limits;
    }();

    std::unique_ptr<franka_semantic_components::FrankaRobotModel> franka_robot_model_;
    const std::string k_robot_state_interface_name{"robot_state"};
    const std::string k_robot_model_interface_name{"robot_model"};

};

}  // namespace franka_example_controllers
