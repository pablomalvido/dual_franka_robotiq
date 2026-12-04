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

#include <controller_interface/controller_interface.hpp>
#include <rclcpp/rclcpp.hpp>

using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

namespace franka_example_controllers {

/**
 * The joint velocity example controller
 */
class JointVelocityExampleController : public controller_interface::ControllerInterface {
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
    const int num_joints = 7;
    rclcpp::Duration elapsed_time_ = rclcpp::Duration(0, 0);

    static constexpr int num_joints = 7;

    using Vector7d = Eigen::Matrix<double, 7, 1>;
    using Matrix67d = Eigen::Matrix<double, 6, 7>;
    using Matrix37d = Eigen::Matrix<double, 3, 7>;

    // Robot state
    Vector7d q_;
    Vector7d dq_;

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

    // Coordinates of P relative to the secondary link frame.
    KDL::Vector secondary_point_offset_;

    // Joint velocity limits (rad/s)
    Vector7d max_joint_velocity_{1.5,1.5,1.5,1.5,2.5,2.5,2.5};

    // Joint acceleration limits (rad/s^2).
    // Configure these according to your application.
    Vector7d max_joint_acceleration_{10,10,10,10,10,10,10};

    // Previous commanded velocity
    Vector7d previous_joint_velocity_command_;
};

}  // namespace franka_example_controllers
