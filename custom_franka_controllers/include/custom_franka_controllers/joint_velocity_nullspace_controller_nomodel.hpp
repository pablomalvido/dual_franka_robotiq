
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
#include <memory>
#include <limits>
#include <array>

#include <Eigen/Dense>

#include <controller_interface/controller_interface.hpp>
#include <rclcpp/rclcpp.hpp>

#include <custom_msgs/msg/secondary_task_velocity.hpp>

#include <kdl/chain.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <kdl/chainjnttojacsolver.hpp>
#include <kdl/jacobian.hpp>
#include <kdl/jntarray.hpp>
#include <kdl/frames.hpp>

using CallbackReturn =
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

namespace custom_franka_controllers {

/**
 * The joint velocity nullspace controller
 */
class JointVelocityNullspaceControllerNomodel
    : public controller_interface::ControllerInterface {

 public:

    [[nodiscard]]
    controller_interface::InterfaceConfiguration
    command_interface_configuration() const override;

    [[nodiscard]]
    controller_interface::InterfaceConfiguration
    state_interface_configuration() const override;

    controller_interface::return_type update(
        const rclcpp::Time& time,
        const rclcpp::Duration& period) override;

    CallbackReturn on_init() override;

    CallbackReturn on_configure(
        const rclcpp_lifecycle::State& previous_state) override;

    CallbackReturn on_activate(
        const rclcpp_lifecycle::State& previous_state) override;


 private:

    // --------------------------------------------------
    // Robot configuration
    // --------------------------------------------------

    std::string arm_id_;

    std::string robot_description_;

    bool is_gazebo{false};

    rclcpp::Duration elapsed_time_ = rclcpp::Duration(0, 0);

    static constexpr int num_joints = 7;

    // Robot frames.
    std::string base_frame_;

    std::string primary_frame_;


    // --------------------------------------------------
    // Eigen types
    // --------------------------------------------------

    using Vector7d = Eigen::Matrix<double, 7, 1>;

    using Matrix67d = Eigen::Matrix<double, 6, 7>;

    using Matrix37d = Eigen::Matrix<double, 3, 7>;


    // --------------------------------------------------
    // KDL kinematics
    // --------------------------------------------------

    // Primary task: base -> end effector.

    KDL::Chain primary_chain_;

    std::unique_ptr<KDL::ChainJntToJacSolver>
        primary_jacobian_solver_;


    // Secondary tasks: base -> FR3 links 1 through 8.
    //
    // Each chain contains only the joints influencing
    // its corresponding link.

    std::array<KDL::Chain, 8> secondary_chains_;

    std::array<
        std::unique_ptr<KDL::ChainJntToJacSolver>,
        8
    > secondary_jacobian_solvers_;

    std::array<
        std::unique_ptr<KDL::ChainFkSolverPos_recursive>,
        8
    > secondary_fk_solvers_;


    // Initialize all KDL chains and solvers from URDF.

    bool initialize_kinematics();


    // --------------------------------------------------
    // Robot state
    // --------------------------------------------------

    bool read_robot_state(
        Vector7d& q,
        Vector7d& dq);


    // --------------------------------------------------
    // Primary task
    // --------------------------------------------------

    bool calculate_primary_jacobian(
        const Vector7d& q,
        Eigen::MatrixXd& J1,
        bool position_only);

    void calculate_primary_velocity(
        const Vector7d& q,
        const Eigen::Vector3d& current_velocity,
        Eigen::VectorXd& x1_dot_desired,
        bool position_only);


    // --------------------------------------------------
    // Secondary task
    // --------------------------------------------------

    bool calculate_secondary_jacobian(
        const std::string& secondary_frame,
        const Eigen::Vector3d& secondary_point_offset,
        const Vector7d& q,
        Matrix37d& J2);

    void calculate_secondary_task(
        const Vector7d& q,
        Matrix37d& J2,
        Eigen::Vector3d& x2_dot_desired);


    // --------------------------------------------------
    // Mathematical utilities
    // --------------------------------------------------

    Eigen::MatrixXd pseudoinverse(
        const Eigen::MatrixXd& J);


    // --------------------------------------------------
    // ROS 2 subscriber
    // --------------------------------------------------

    void secondary_task_callback(
        const custom_msgs::msg::SecondaryTaskVelocity::SharedPtr msg);

    rclcpp::Subscription<
        custom_msgs::msg::SecondaryTaskVelocity
    >::SharedPtr secondary_task_subscriber_;


    // --------------------------------------------------
    // Latest secondary task information
    // --------------------------------------------------

    std::string secondary_frame_name_;

    std::string secondary_frame_name_updated_;

    Eigen::Vector3d secondary_point_offset_{
        Eigen::Vector3d::Zero()};

    Eigen::Vector3d secondary_point_offset_updated_{
        Eigen::Vector3d::Zero()};

    Eigen::Vector3d secondary_velocity_{
        Eigen::Vector3d::Zero()};

    Eigen::Vector3d secondary_velocity_updated_{
        Eigen::Vector3d::Zero()};

    Eigen::Vector3d secondary_velocity_cmd_{
        Eigen::Vector3d::Zero()};

    double secondary_distance_{
        std::numeric_limits<double>::infinity()};

    bool secondary_task_received_{false};


    // --------------------------------------------------
    // Joint velocity limitations
    // --------------------------------------------------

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

    bool print_{false};
    int iter{0};

    Eigen::Vector3d initial_ee_position_ = Eigen::Vector3d::Zero();
    bool initial_ee_position_initialized_ = false;
    std::unique_ptr<KDL::ChainFkSolverPos_recursive> primary_fk_solver_;


    // --------------------------------------------------
    // Unused / reserved parameters
    // --------------------------------------------------

    // Joint acceleration limits (rad/s^2).
    Vector7d max_joint_acceleration_{
        10, 10, 10, 10, 10, 10, 10};

    // Previous commanded velocity.
    Vector7d previous_joint_velocity_command_{
        Vector7d::Zero()};
};

}  // namespace custom_franka_controllers
