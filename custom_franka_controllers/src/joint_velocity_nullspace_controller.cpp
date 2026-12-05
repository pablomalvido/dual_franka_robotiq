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

#include <custom_franka_controllers/default_robot_behavior_utils.hpp>
#include <custom_franka_controllers/joint_velocity_nullspace_controller.hpp>
#include <custom_franka_controllers/robot_utils.hpp>
#include <custom_msgs/msg/secondary_task_velocity.hpp>

#include <cassert>
#include <cmath>
#include <exception>
#include <string>
#include <functional>

#include <Eigen/Eigen>
#include <Eigen/Dense>
#include <Eigen/SVD>

#include <kdl/chain.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <kdl/chainjnttojacsolver.hpp>
#include <kdl/jacobian.hpp>
#include <kdl/jntarray.hpp>
#include <kdl/frames.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>

namespace custom_franka_controllers {

controller_interface::InterfaceConfiguration
JointVelocityNullspaceController::command_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;

  for (int i = 1; i <= num_joints; ++i) {
    config.names.push_back(arm_id_ + "_joint" + std::to_string(i) + "/velocity");
  }
  return config;
}

controller_interface::InterfaceConfiguration
JointVelocityNullspaceController::state_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (int i = 1; i <= num_joints; ++i) {
    config.names.push_back(arm_id_ + "_joint" + std::to_string(i) + "/position");
    config.names.push_back(arm_id_ + "_joint" + std::to_string(i) + "/velocity");
  }
  for (const auto& franka_robot_model_name : franka_robot_model_->get_state_interface_names()) {
    config.names.push_back(franka_robot_model_name);
  }
  return config;
}

controller_interface::return_type JointVelocityNullspaceController::update(
    const rclcpp::Time& time,
    const rclcpp::Duration& period) {

  secondary_frame_name_updated_ = secondary_frame_name_;
  secondary_point_offset_updated_ = secondary_point_offset_;
  secondary_velocity_updated_ = secondary_velocity_;

  const double smoothing_alpha_ = 0.99;
  secondary_velocity_cmd_ = (1.0 - smoothing_alpha_) * secondary_velocity_cmd_ + smoothing_alpha_ * secondary_velocity_updated_;

  // 1. Read robot state
  Eigen::Matrix<double, 7, 1> q;
  Eigen::Matrix<double, 7, 1> dq;

  if (!read_robot_state(q, dq)) {
    RCLCPP_ERROR(
        get_node()->get_logger(),
        "Failed to read robot state.");

    for (int i = 0; i < 7; ++i) {
        command_interfaces_[i].set_value(0.0);
    }

    return controller_interface::return_type::ERROR;
  }

  // 2. Calculate forward kinematics and Jacobians
  Eigen::MatrixXd J1;
  //Eigen::MatrixXd J2;

  bool position_only_ = true; // Set to true if you only want to consider position control
  if (!calculate_primary_jacobian(J1, position_only_)) {
    RCLCPP_ERROR(
        get_node()->get_logger(),
        "Failed to calculate primary Jacobian.");

    for (int i = 0; i < 7; ++i) {
        command_interfaces_[i].set_value(0.0);
    }

    return controller_interface::return_type::ERROR;
  }
  //calculate_secondary_jacobian(franka::Frame::kJoint4, Eigen::Vector3d(0.0, 0.0, 0.1), J2); //For example, controlling a point 10 cm along the local Z-axis of joint 4

  // 3. Calculate primary task velocity
  Eigen::VectorXd x1_dot_desired;
  calculate_primary_velocity(q, x1_dot_desired, position_only_);

  // 4. Calculate primary joint velocity
  Eigen::MatrixXd J1_pinv = pseudoinverse(J1);

  Eigen::VectorXd q_dot_primary =
      J1_pinv * x1_dot_desired;

  // 5. Calculate nullspace projector
  Eigen::Matrix<double, 7, 7> N1 =
      Eigen::Matrix<double, 7, 7>::Identity()
      - J1_pinv * J1;

  // 6. Calculate secondary task Jacobian and Cartesian velocity.
  Eigen::Matrix<double, 3, 7> J2;
  Eigen::Vector3d x2_dot_desired;

  calculate_secondary_task(J2, x2_dot_desired);

  // 7. Calculate projected secondary Jacobian
  Eigen::MatrixXd J2_projected = J2 * N1;

  // 8. Calculate secondary joint velocity
  Eigen::VectorXd q_dot_secondary =
      pseudoinverse(J2_projected) *
      (x2_dot_desired - J2 * q_dot_primary);

  // 9. Combine both tasks
  Eigen::Matrix<double, 7, 1> q_dot_command =
      q_dot_primary + q_dot_secondary;

  // 10. Apply safety limits
  q_dot_command = limit_joint_velocities(q_dot_command, period);

  // 11. Send joint velocity commands
  for (int i = 0; i < 7; ++i) {
      command_interfaces_[i].set_value(q_dot_command[i]);
  }

  return controller_interface::return_type::OK;
}

CallbackReturn JointVelocityNullspaceController::on_init() {
  try {
    auto_declare<bool>("gazebo", true); //Change this to false if you are not using Gazebo
    auto_declare<std::string>("robot_description", "");
  } catch (const std::exception& e) {
    fprintf(stderr, "Exception thrown during init stage with message: %s \n", e.what());
    return CallbackReturn::ERROR;
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn JointVelocityNullspaceController::on_configure(
    const rclcpp_lifecycle::State& /*previous_state*/) {
    is_gazebo = get_node()->get_parameter("gazebo").as_bool();

    auto parameters_client =
        std::make_shared<rclcpp::AsyncParametersClient>(get_node(), "robot_state_publisher");
    parameters_client->wait_for_service();

    auto future = parameters_client->get_parameters({"robot_description"});
    auto result = future.get();
    if (!result.empty()) {
        robot_description_ = result[0].value_to_string();
        if (robot_description_.empty()) {
        RCLCPP_ERROR(get_node()->get_logger(), "robot_description parameter is empty.");
        return CallbackReturn::ERROR;
        }
    } else {
        RCLCPP_ERROR(get_node()->get_logger(), "Failed to get robot_description parameter.");
    }

    arm_id_ = robot_utils::getRobotNameFromDescription(robot_description_, get_node()->get_logger());

    franka_robot_model_ = std::make_unique<franka_semantic_components::FrankaRobotModel>(
      franka_semantic_components::FrankaRobotModel(arm_id_ + "/" + k_robot_model_interface_name,
                                                   arm_id_ + "/" + k_robot_state_interface_name));

    RCLCPP_INFO(
    get_node()->get_logger(),
    "################# TEST 1");
    // if (!is_gazebo) {
    //     auto client = get_node()->create_client<franka_msgs::srv::SetFullCollisionBehavior>(
    //         "service_server/set_full_collision_behavior");
    //     auto request = DefaultRobotBehavior::getDefaultCollisionBehaviorRequest();

    //     auto future_result = client->async_send_request(request);
    //     future_result.wait_for(robot_utils::time_out);

    //     auto success = future_result.get();
    //     if (!success) {
    //         RCLCPP_FATAL(get_node()->get_logger(), "Failed to set default collision behavior.");
    //         return CallbackReturn::ERROR;
    //     } else {
    //         RCLCPP_INFO(get_node()->get_logger(), "Default collision behavior set.");
    //     }
    // }

    RCLCPP_INFO(
    get_node()->get_logger(),
    "################# TEST 2");

    // Subscriber for the secondary collision-avoidance velocity.
    secondary_task_subscriber_ =
        get_node()->create_subscription<
            custom_msgs::msg::SecondaryTaskVelocity>(
            "/secondary_task_velocity",
            rclcpp::QoS(10),
            std::bind(
                &JointVelocityNullspaceController::secondary_task_callback,
                this,
                std::placeholders::_1));

    RCLCPP_INFO(
        get_node()->get_logger(),
        "########### Subscribed to /secondary_task_velocity");

    return CallbackReturn::SUCCESS;
}

CallbackReturn JointVelocityNullspaceController::on_activate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  elapsed_time_ = rclcpp::Duration(0, 0);

  franka_robot_model_->assign_loaned_state_interfaces(state_interfaces_);
  return CallbackReturn::SUCCESS;
}

bool JointVelocityNullspaceController::read_robot_state(
    Vector7d& q,
    Vector7d& dq)
{
    if (state_interfaces_.size() < 2 * num_joints) {
        return false;
    }

    for (int i = 0; i < num_joints; ++i) {

        const double position =
            state_interfaces_[2 * i].get_value();

        const double velocity =
            state_interfaces_[2 * i + 1].get_value();

        if (!std::isfinite(position) ||
            !std::isfinite(velocity)) {
            return false;
        }

        q[i] = position;
        dq[i] = velocity;
    }

    return true;
}

bool JointVelocityNullspaceController::calculate_primary_jacobian(
    Eigen::MatrixXd& J1,
    bool position_only)
{
    std::array<double, 42> jacobian_array = franka_robot_model_->getZeroJacobian(franka::Frame::kEndEffector);
    Eigen::Matrix<double, 6, 7> J_full = Eigen::Map<const Eigen::Matrix<double, 6, 7, Eigen::ColMajor>>(jacobian_array.data());
    if (position_only) {
        J1 = J_full.topRows(3);
    } else {
        J1 = J_full;
    }

    return J1.allFinite();
}

bool JointVelocityNullspaceController::calculate_secondary_jacobian(
    franka::Frame secondary_frame,
    const Eigen::Vector3d& secondary_point_offset,
    Matrix37d& J2)
{
    // 1. Get the Jacobian of the selected frame.
    std::array<double, 42> jacobian_array =
        franka_robot_model_->getZeroJacobian(secondary_frame);

    Eigen::Matrix<double, 6, 7> J_frame =
        Eigen::Map<
            const Eigen::Matrix<double, 6, 7, Eigen::ColMajor>
        >(jacobian_array.data());

    // 2. Get the pose of the selected frame.
    std::array<double, 16> pose_array =
        franka_robot_model_->getPoseMatrix(secondary_frame);

    Eigen::Matrix4d T_base_frame =
        Eigen::Map<
            const Eigen::Matrix<double, 4, 4, Eigen::ColMajor>
        >(pose_array.data());

    // 3. Transform the point offset into the base frame.
    Eigen::Vector3d r =
        T_base_frame.block<3, 3>(0, 0) *
        secondary_point_offset;

    // 4. Construct skew-symmetric matrix.
    Eigen::Matrix3d skew_r;

    skew_r <<
         0.0,   -r.z(),  r.y(),
         r.z(),  0.0,   -r.x(),
        -r.y(),  r.x(),  0.0;

    // 5. Extract linear and angular Jacobians.
    Eigen::Matrix<double, 3, 7> Jv =
        J_frame.topRows<3>();

    Eigen::Matrix<double, 3, 7> Jw =
        J_frame.bottomRows<3>();

    // 6. Calculate Jacobian at point P.
    J2 = Jv - skew_r * Jw;

    return J2.allFinite();
}

Eigen::MatrixXd JointVelocityNullspaceController::pseudoinverse(
    const Eigen::MatrixXd& J)
{
    if (J.rows() == 0 || J.cols() == 0 ||
        !J.allFinite()) {
        return Eigen::MatrixXd::Zero(
            J.cols(), J.rows());
    }

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        J,
        Eigen::ComputeThinU | Eigen::ComputeThinV);

    const Eigen::VectorXd singular_values =
        svd.singularValues();

    const double sigma_max =
        singular_values.size() > 0
            ? singular_values(0)
            : 0.0;

    const double tolerance =
        std::numeric_limits<double>::epsilon() *
        std::max(J.rows(), J.cols()) *
        sigma_max;

    Eigen::VectorXd inverse_singular_values =
        Eigen::VectorXd::Zero(singular_values.size());

    for (int i = 0; i < singular_values.size(); ++i) {

        if (singular_values(i) > tolerance) {
            inverse_singular_values(i) =
                1.0 / singular_values(i);
        }
    }

    return svd.matrixV() *
           inverse_singular_values.asDiagonal() *
           svd.matrixU().transpose();
}

Eigen::MatrixXd pseudoinverse_damped(
    const Eigen::MatrixXd& J,
    double lambda = 0.01)
{
    Eigen::MatrixXd A =
        J * J.transpose();

    A.diagonal().array() += lambda * lambda;

    Eigen::LDLT<Eigen::MatrixXd> ldlt(A);

    if (ldlt.info() != Eigen::Success) {
        return Eigen::MatrixXd::Zero(
            J.cols(), J.rows());
    }

    return J.transpose() *
           ldlt.solve(
               Eigen::MatrixXd::Identity(
                   J.rows(), J.rows()));
}

void JointVelocityNullspaceController::calculate_primary_velocity(
    const Vector7d& q,
    Eigen::VectorXd& x1_dot_desired,
    bool position_only)
{
    if (position_only) {
        x1_dot_desired = Eigen::Vector3d::Zero();
    } else {
        x1_dot_desired = Eigen::Matrix<double, 6, 1>::Zero();
    }
}

void JointVelocityNullspaceController::calculate_secondary_task(
    Eigen::Matrix<double, 3, 7>& J2,
    Eigen::Vector3d& x2_dot_desired)
{
    // Initialize outputs to zero.
    J2.setZero();
    x2_dot_desired.setZero();

    // Check whether a secondary task message has been received.
    if (!secondary_task_received_) {
        return;
    }

    if (!secondary_velocity_cmd_.allFinite() ||
        !secondary_point_offset_updated_.allFinite()) {
        return;
    }

    // Convert the received frame name into a libfranka frame.
    franka::Frame secondary_frame;

    if (secondary_frame_name_updated_ == "fr3_link1")
        secondary_frame = franka::Frame::kJoint1;
    else if (secondary_frame_name_updated_ == "fr3_link2")
        secondary_frame = franka::Frame::kJoint2;
    else if (secondary_frame_name_updated_ == "fr3_link3")
        secondary_frame = franka::Frame::kJoint3;
    else if (secondary_frame_name_updated_ == "fr3_link4")
        secondary_frame = franka::Frame::kJoint4;
    else if (secondary_frame_name_updated_ == "fr3_link5")
        secondary_frame = franka::Frame::kJoint5;
    else if (secondary_frame_name_updated_ == "fr3_link6")
        secondary_frame = franka::Frame::kJoint6;
    else if (secondary_frame_name_updated_ == "fr3_link7")
        secondary_frame = franka::Frame::kJoint7;
    else if (secondary_frame_name_updated_ == "fr3_link8")
        secondary_frame = franka::Frame::kEndEffector;
    else {
        RCLCPP_WARN_THROTTLE(
            get_node()->get_logger(),
            *get_node()->get_clock(),
            2000,
            "Unknown secondary frame: %s",
            secondary_frame_name_updated_.c_str());

        return;
    }

    // Calculate the Jacobian at the secondary control point.
    if (!calculate_secondary_jacobian(
            secondary_frame,
            secondary_point_offset_updated_,
            J2)) {
        J2.setZero();
        return;
    }

    // Assign the desired Cartesian velocity.
    x2_dot_desired = secondary_velocity_cmd_;
}

void JointVelocityNullspaceController::secondary_task_callback(
    const custom_msgs::msg::SecondaryTaskVelocity::SharedPtr msg)
{
    // Store the latest secondary task information.
    secondary_frame_name_ = msg->previous_frame;

    secondary_point_offset_ <<
        msg->point_offset.x,
        msg->point_offset.y,
        msg->point_offset.z;

    secondary_velocity_ <<
        msg->velocity.x,
        msg->velocity.y,
        msg->velocity.z;

    secondary_distance_ = msg->distance;

    secondary_task_received_ = true;
}

Eigen::Matrix<double, 7, 1> JointVelocityNullspaceController::limit_joint_velocities(
    const Vector7d& requested_velocity,
    const rclcpp::Duration& /*period*/)
{
    // Reject invalid commands.
    if (!requested_velocity.allFinite()) {
        RCLCPP_ERROR(
            get_node()->get_logger(),
            "Invalid joint velocity command. Sending zero velocity.");

        return Vector7d::Zero();
    }

    // Calculate the scaling factor needed to respect every joint limit.
    double scaling_factor = 1.0;

    for (int i = 0; i < 7; ++i) {
        const double velocity_ratio =
            std::abs(requested_velocity[i]) / max_joint_velocity_[i];

        scaling_factor = std::max(scaling_factor, velocity_ratio);
    }

    // Scale all joints proportionally, preserving the commanded direction.
    Vector7d limited_velocity =
        requested_velocity / scaling_factor;

    // Log if velocity limitation was necessary.
    if (scaling_factor > 1.0) {
        RCLCPP_WARN_THROTTLE(
            get_node()->get_logger(),
            *get_node()->get_clock(),
            1000,
            "Joint velocity limitation applied. Scaling factor: %.3f",
            1.0 / scaling_factor);
    }

    return limited_velocity;
}

}  // namespace custom_franka_controllers
#include "pluginlib/class_list_macros.hpp"
// NOLINTNEXTLINE
PLUGINLIB_EXPORT_CLASS(custom_franka_controllers::JointVelocityNullspaceController,
                       controller_interface::ControllerInterface)
