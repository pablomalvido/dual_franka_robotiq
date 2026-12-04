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

#include <franka_example_controllers/default_robot_behavior_utils.hpp>
#include <franka_example_controllers/joint_velocity_example_controller.hpp>
#include <franka_example_controllers/robot_utils.hpp>

#include <cassert>
#include <cmath>
#include <exception>
#include <string>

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

namespace franka_example_controllers {

controller_interface::InterfaceConfiguration
JointVelocityExampleController::command_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;

  for (int i = 1; i <= num_joints; ++i) {
    config.names.push_back(arm_id_ + "_joint" + std::to_string(i) + "/velocity");
  }
  return config;
}

controller_interface::InterfaceConfiguration
JointVelocityExampleController::state_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (int i = 1; i <= num_joints; ++i) {
    config.names.push_back(arm_id_ + "_joint" + std::to_string(i) + "/position");
    config.names.push_back(arm_id_ + "_joint" + std::to_string(i) + "/velocity");
  }
  return config;
}

controller_interface::return_type JointVelocityExampleController::update(
    const rclcpp::Time& time,
    const rclcpp::Duration& period) {
  // 1. Read robot state
  Eigen::Matrix<double, 7, 1> q;
  Eigen::Matrix<double, 7, 1> dq;

  read_robot_state(q, dq);

  // 2. Calculate forward kinematics and Jacobians
  Eigen::MatrixXd J1;
  Eigen::MatrixXd J2;

  bool position_only_ = true; // Set to true if you only want to consider position control
  calculate_primary_jacobian(J1, position_only_);
  calculate_secondary_jacobian(franka::Frame::kJoint4, Eigen::Vector3d(0.0, 0.0, 0.1), J2); //For example, controlling a point 10 cm along the local Z-axis of joint 4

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

  // 6. Calculate secondary task velocity
  Eigen::VectorXd x2_dot_desired;
  calculate_secondary_velocity(q, x2_dot_desired);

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

CallbackReturn JointVelocityExampleController::on_init() {
  try {
    auto_declare<bool>("gazebo", false);
    auto_declare<std::string>("robot_description", "");
  } catch (const std::exception& e) {
    fprintf(stderr, "Exception thrown during init stage with message: %s \n", e.what());
    return CallbackReturn::ERROR;
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn JointVelocityExampleController::on_configure(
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

  if (!is_gazebo) {
    auto client = get_node()->create_client<franka_msgs::srv::SetFullCollisionBehavior>(
        "service_server/set_full_collision_behavior");
    auto request = DefaultRobotBehavior::getDefaultCollisionBehaviorRequest();

    auto future_result = client->async_send_request(request);
    future_result.wait_for(robot_utils::time_out);

    auto success = future_result.get();
    if (!success) {
      RCLCPP_FATAL(get_node()->get_logger(), "Failed to set default collision behavior.");
      return CallbackReturn::ERROR;
    } else {
      RCLCPP_INFO(get_node()->get_logger(), "Default collision behavior set.");
    }
  }

  return CallbackReturn::SUCCESS;
}

CallbackReturn JointVelocityExampleController::on_activate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  elapsed_time_ = rclcpp::Duration(0, 0);
  return CallbackReturn::SUCCESS;
}

bool JointVelocityExampleController::read_robot_state(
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

bool JointVelocityExampleController::calculate_primary_jacobian(
    Eigen::MatrixXd& J1,
    bool position_only)
{
    std::array<double, 42> jacobian_array = model_handle_->getZeroJacobian(franka::Frame::kEndEffector);
    Eigen::Matrix<double, 6, 7> J_full = Eigen::Map<const Eigen::Matrix<double, 6, 7, Eigen::ColMajor>>(jacobian_array.data());
    if (position_only) {
        J1 = J_full.topRows(3);
    } else {
        J1 = J_full;
    }

    return J1.allFinite();
}

bool JointVelocityExampleController::calculate_secondary_jacobian(
    franka::Frame secondary_frame,
    const Eigen::Vector3d& secondary_point_offset,
    Matrix37d& J2)
{
    // 1. Get the Jacobian of the selected frame.
    std::array<double, 42> jacobian_array =
        model_handle_->getZeroJacobian(secondary_frame);

    Eigen::Matrix<double, 6, 7> J_frame =
        Eigen::Map<
            const Eigen::Matrix<double, 6, 7, Eigen::ColMajor>
        >(jacobian_array.data());

    // 2. Get the pose of the selected frame.
    std::array<double, 16> pose_array =
        model_handle_->getPoseMatrix(secondary_frame);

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

Eigen::MatrixXd JointVelocityExampleController::pseudoinverse(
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

void JointVelocityExampleController::calculate_primary_velocity(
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

}  // namespace franka_example_controllers
#include "pluginlib/class_list_macros.hpp"
// NOLINTNEXTLINE
PLUGINLIB_EXPORT_CLASS(franka_example_controllers::JointVelocityExampleController,
                       controller_interface::ControllerInterface)
