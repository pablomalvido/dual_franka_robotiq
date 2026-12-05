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
#include <custom_franka_controllers/joint_velocity_nullspace_controller_nomodel.hpp>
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
#include <kdl/tree.hpp>
#include <kdl_parser/kdl_parser.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>

namespace custom_franka_controllers {

controller_interface::InterfaceConfiguration
JointVelocityNullspaceControllerNomodel::command_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;

  for (int i = 1; i <= num_joints; ++i) {
    config.names.push_back(arm_id_ + "_joint" + std::to_string(i) + "/velocity");
  }
  return config;
}

controller_interface::InterfaceConfiguration
JointVelocityNullspaceControllerNomodel::state_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (int i = 1; i <= num_joints; ++i) {
    config.names.push_back(arm_id_ + "_joint" + std::to_string(i) + "/position");
    config.names.push_back(arm_id_ + "_joint" + std::to_string(i) + "/velocity");
  }
  return config;
}

controller_interface::return_type JointVelocityNullspaceControllerNomodel::update(
    const rclcpp::Time& time,
    const rclcpp::Duration& period) {

  secondary_frame_name_updated_ = secondary_frame_name_;
  secondary_point_offset_updated_ = secondary_point_offset_;
  secondary_velocity_updated_ = secondary_velocity_;

  if (iter > 50){
    print_ = true;
    iter = 0;
  }
  else{
    iter++;
  }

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
  if (!calculate_primary_jacobian(q, J1, position_only_)) {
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
  Eigen::Vector3d current_velocity = J1 * dq;
  calculate_primary_velocity(q, current_velocity, x1_dot_desired, position_only_);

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


  calculate_secondary_task(q, J2, x2_dot_desired);

  // 7. Calculate projected secondary Jacobian
  Eigen::MatrixXd J2_projected = J2 * N1;

  // 8. Calculate secondary joint velocity
  Eigen::VectorXd q_dot_secondary =
      pseudoinverse(J2_projected) *
      (x2_dot_desired - J2 * q_dot_primary);

  if (print_){
    RCLCPP_INFO(
                get_node()->get_logger(),
                "q_dot_secondary: velocity=[%.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f]",
                q_dot_secondary[0],
                q_dot_secondary[1],
                q_dot_secondary[2],
                q_dot_secondary[3],
                q_dot_secondary[4],
                q_dot_secondary[5],
                q_dot_secondary[6]);
  }

  // 9. Combine both tasks
  Eigen::Matrix<double, 7, 1> q_dot_command =
      q_dot_primary + q_dot_secondary;

  // 10. Apply safety limits
  q_dot_command = limit_joint_velocities(q_dot_command, period);

  if (print_){
    RCLCPP_INFO(
                get_node()->get_logger(),
                "q_dot_command: velocity=[%.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f]",
                q_dot_command[0],
                q_dot_command[1],
                q_dot_command[2],
                q_dot_command[3],
                q_dot_command[4],
                q_dot_command[5],
                q_dot_command[6]);
    }

  // 11. Send joint velocity commands
  for (int i = 0; i < 7; ++i) {
      command_interfaces_[i].set_value(q_dot_command[i]);
  }
  print_ = false;
  return controller_interface::return_type::OK;
}

CallbackReturn JointVelocityNullspaceControllerNomodel::on_init() {
  try {
    auto_declare<bool>("gazebo", false); //Change this to false if you are not using Gazebo
    auto_declare<std::string>("robot_description", "");
  } catch (const std::exception& e) {
    fprintf(stderr, "Exception thrown during init stage with message: %s \n", e.what());
    return CallbackReturn::ERROR;
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn JointVelocityNullspaceControllerNomodel::on_configure(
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

    base_frame_ = arm_id_ + "_link0";
    primary_frame_ = arm_id_ + "_link8";

    if (!initialize_kinematics()) {
        return CallbackReturn::ERROR;
    }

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
            "/fr3/secondary_task_velocity",
            rclcpp::QoS(10),
            std::bind(
                &JointVelocityNullspaceControllerNomodel::secondary_task_callback,
                this,
                std::placeholders::_1));

    RCLCPP_INFO(
        get_node()->get_logger(),
        "########### Subscribed to /fr3/secondary_task_velocity");

    return CallbackReturn::SUCCESS;
}

CallbackReturn JointVelocityNullspaceControllerNomodel::on_activate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  elapsed_time_ = rclcpp::Duration(0, 0);

  // Read the current joint positions.
    Vector7d q;
    Vector7d dq;

    if (!read_robot_state(q, dq)) {
        RCLCPP_ERROR(
            get_node()->get_logger(),
            "Failed to read robot state during activation.");

        return CallbackReturn::ERROR;
    }

    // Convert joint positions to KDL.
    KDL::JntArray q_kdl(num_joints);

    for (int i = 0; i < num_joints; ++i) {
        q_kdl(i) = q[i];
    }

    // Calculate initial EE pose.
    KDL::Frame initial_ee_pose;

    if (primary_fk_solver_->JntToCart(
            q_kdl,
            initial_ee_pose) < 0) {

        RCLCPP_ERROR(
            get_node()->get_logger(),
            "Failed to calculate initial EE position.");

        return CallbackReturn::ERROR;
    }

    // Store initial Cartesian position in the base frame.
    initial_ee_position_ <<
        initial_ee_pose.p.x(),
        initial_ee_pose.p.y(),
        initial_ee_pose.p.z();

    initial_ee_position_initialized_ = true;

    RCLCPP_INFO(
        get_node()->get_logger(),
        "Initial EE position: [%.4f, %.4f, %.4f]",
        initial_ee_position_.x(),
        initial_ee_position_.y(),
        initial_ee_position_.z());

  return CallbackReturn::SUCCESS;
}

bool JointVelocityNullspaceControllerNomodel::read_robot_state(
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

bool JointVelocityNullspaceControllerNomodel::calculate_primary_jacobian(
    const Vector7d& q,
    Eigen::MatrixXd& J1,
    bool position_only)
{
    // Convert Eigen joint positions into KDL.
    KDL::JntArray q_kdl(num_joints);

    for (int i = 0; i < num_joints; ++i) {
        q_kdl(i) = q[i];
    }

    // Calculate the Jacobian.
    KDL::Jacobian jacobian(num_joints);

    if (primary_jacobian_solver_->JntToJac(
            q_kdl,
            jacobian) < 0) {

        return false;
    }

    // KDL Jacobian:
    // Rows 0-2: linear velocity
    // Rows 3-5: angular velocity

    if (position_only) {
        J1 = jacobian.data.topRows(3);
    } else {
        J1 = jacobian.data;
    }

    return J1.allFinite();
}

bool JointVelocityNullspaceControllerNomodel::calculate_secondary_jacobian(
    const std::string& secondary_frame,
    const Eigen::Vector3d& secondary_point_offset,
    const Vector7d& q,
    Matrix37d& J2)
{
    // --------------------------------------------------
    // 1. Identify the selected link.
    // --------------------------------------------------

    int link_index = -1;

    for (int i = 1; i <= 8; ++i) {

        const std::string link_name =
            arm_id_ + "_link" + std::to_string(i);

        if (secondary_frame == link_name) {
            link_index = i - 1;
            break;
        }
    }

    if (link_index < 0) {
        RCLCPP_WARN_THROTTLE(
            get_node()->get_logger(),
            *get_node()->get_clock(),
            2000,
            "Unknown secondary frame: %s",
            secondary_frame.c_str());

        return false;
    }

    const KDL::Chain& chain =
        secondary_chains_[link_index];

    const unsigned int num_chain_joints =
        chain.getNrOfJoints();

    // --------------------------------------------------
    // 2. Extract the corresponding joint positions.
    // --------------------------------------------------

    KDL::JntArray q_kdl(num_chain_joints);

    for (unsigned int i = 0; i < num_chain_joints; ++i) {
        q_kdl(i) = q[i];
    }

    // --------------------------------------------------
    // 3. Calculate the Jacobian at the link origin.
    // --------------------------------------------------

    KDL::Jacobian jacobian(num_chain_joints);

    if (secondary_jacobian_solvers_[link_index]->JntToJac(
            q_kdl,
            jacobian) < 0) {

        return false;
    }

    // --------------------------------------------------
    // 4. Calculate the link pose using forward kinematics.
    // --------------------------------------------------

    KDL::Frame link_pose;

    if (secondary_fk_solvers_[link_index]->JntToCart(
            q_kdl,
            link_pose) < 0) {

        return false;
    }

    // --------------------------------------------------
    // 5. Transform the local point offset into the base frame.
    // --------------------------------------------------

    const KDL::Vector offset_local(
        secondary_point_offset.x(),
        secondary_point_offset.y(),
        secondary_point_offset.z());

    const KDL::Vector offset_base =
        link_pose.M * offset_local;

    const Eigen::Vector3d r(
        offset_base.x(),
        offset_base.y(),
        offset_base.z());

    // --------------------------------------------------
    // 6. Extract linear and angular Jacobians.
    // --------------------------------------------------

    Eigen::Matrix<double, 6, 7> J_full =
        Eigen::Matrix<double, 6, 7>::Zero();

    // Copy the available joint columns.
    J_full.leftCols(num_chain_joints) = jacobian.data;

    const Eigen::Matrix<double, 3, 7> Jv =
        J_full.topRows(3);

    const Eigen::Matrix<double, 3, 7> Jw =
        J_full.bottomRows(3);

    // --------------------------------------------------
    // 7. Calculate the Jacobian at the offset point.
    // --------------------------------------------------

    Eigen::Matrix3d skew_r;

    skew_r <<
         0.0,   -r.z(),  r.y(),
         r.z(),  0.0,   -r.x(),
        -r.y(),  r.x(),  0.0;

    J2 = Jv - skew_r * Jw;

    return J2.allFinite();
}

Eigen::MatrixXd JointVelocityNullspaceControllerNomodel::pseudoinverse(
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

void JointVelocityNullspaceControllerNomodel::calculate_primary_velocity(
    const Vector7d& q,
    const Eigen::Vector3d& current_velocity,
    Eigen::VectorXd& x1_dot_desired,
    bool position_only)
{
    if (!position_only) {
        x1_dot_desired =
            Eigen::Matrix<double, 6, 1>::Zero();
        return;
    }

    if (!initial_ee_position_initialized_) {
        x1_dot_desired = Eigen::Vector3d::Zero();
        return;
    }

    // Convert joint positions to KDL.
    KDL::JntArray q_kdl(num_joints);

    for (int i = 0; i < num_joints; ++i) {
        q_kdl(i) = q[i];
    }

    // Calculate current EE pose.
    KDL::Frame current_ee_pose;

    if (primary_fk_solver_->JntToCart(
            q_kdl,
            current_ee_pose) < 0) {

        x1_dot_desired = Eigen::Vector3d::Zero();

        RCLCPP_ERROR_THROTTLE(
            get_node()->get_logger(),
            *get_node()->get_clock(),
            1000,
            "Failed to calculate current EE position.");

        return;
    }

    // Current Cartesian EE position.
    Eigen::Vector3d current_position(
        current_ee_pose.p.x(),
        current_ee_pose.p.y(),
        current_ee_pose.p.z());

    // Cartesian position error.
    Eigen::Vector3d position_error =
        initial_ee_position_ - current_position;

    // Proportional Cartesian position controller.
    const double Kp = 0.1;  // [1/s]
    const double Kd = 0.1;  // Dimensionless

    //x1_dot_desired = Kp * position_error - Kd * current_velocity; // 
    x1_dot_desired = Eigen::Vector3d::Zero();
}

void JointVelocityNullspaceControllerNomodel::calculate_secondary_task(
    const Vector7d& q,
    Matrix37d& J2,
    Eigen::Vector3d& x2_dot_desired)
{
    J2.setZero();
    x2_dot_desired.setZero();

    if (!secondary_task_received_) {
        return;
    }

    if (!secondary_velocity_cmd_.allFinite() ||
        !secondary_point_offset_updated_.allFinite()) {
        return;
    }

    if (!calculate_secondary_jacobian(
            secondary_frame_name_updated_,
            secondary_point_offset_updated_,
            q,
            J2)) {

        J2.setZero();
        return;
    }

    x2_dot_desired = secondary_velocity_cmd_;
    if (print_){
        RCLCPP_INFO(
                get_node()->get_logger(),
                "Secondary speed: velocity=[%.3f, %.3f, %.3f]",
                x2_dot_desired[0],
                x2_dot_desired[1],
                x2_dot_desired[2]);
    }
}

void JointVelocityNullspaceControllerNomodel::secondary_task_callback(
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
    // RCLCPP_INFO(
    //         get_node()->get_logger(),
    //         "Received secondary task: frame=%s, offset=[%.3f, %.3f, %.3f], velocity=[%.3f, %.3f, %.3f], distance=%.3f",
    //         secondary_frame_name_.c_str(),
    //         secondary_point_offset_.x(),
    //         secondary_point_offset_.y(),
    //         secondary_point_offset_.z(),
    //         secondary_velocity_.x(),
    //         secondary_velocity_.y(),
    //         secondary_velocity_.z(),
    //         secondary_distance_);
}

Eigen::Matrix<double, 7, 1> JointVelocityNullspaceControllerNomodel::limit_joint_velocities(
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

bool JointVelocityNullspaceControllerNomodel::initialize_kinematics()
{
    KDL::Tree robot_tree;

    // Parse the URDF.
    if (!kdl_parser::treeFromString(robot_description_, robot_tree)) {
        RCLCPP_ERROR(
            get_node()->get_logger(),
            "Failed to parse robot_description into KDL tree.");

        return false;
    }

    // --------------------------------------------------
    // PRIMARY CHAIN: base -> end effector
    // --------------------------------------------------

    if (!robot_tree.getChain(
            base_frame_,
            primary_frame_,
            primary_chain_)) {

        RCLCPP_ERROR(
            get_node()->get_logger(),
            "Failed to construct primary KDL chain: %s -> %s",
            base_frame_.c_str(),
            primary_frame_.c_str());

        return false;
    }

    if (primary_chain_.getNrOfJoints() != num_joints) {
        RCLCPP_ERROR(
            get_node()->get_logger(),
            "Primary chain has %u joints instead of 7.",
            primary_chain_.getNrOfJoints());

        return false;
    }

    primary_jacobian_solver_ =
        std::make_unique<KDL::ChainJntToJacSolver>(
            primary_chain_);

    primary_fk_solver_ =
        std::make_unique<KDL::ChainFkSolverPos_recursive>(
            primary_chain_);

    // --------------------------------------------------
    // SECONDARY CHAINS: base -> FR3 links 1 through 8
    // --------------------------------------------------

    for (int i = 0; i < 8; ++i) {

        const std::string link_name =
            arm_id_ + "_link" + std::to_string(i + 1);

        if (!robot_tree.getChain(
                base_frame_,
                link_name,
                secondary_chains_[i])) {

            RCLCPP_ERROR(
                get_node()->get_logger(),
                "Failed to construct secondary chain to %s.",
                link_name.c_str());

            return false;
        }

        secondary_jacobian_solvers_[i] =
            std::make_unique<KDL::ChainJntToJacSolver>(
                secondary_chains_[i]);

        secondary_fk_solvers_[i] =
            std::make_unique<KDL::ChainFkSolverPos_recursive>(
                secondary_chains_[i]);

        RCLCPP_INFO(
            get_node()->get_logger(),
            "Initialized secondary chain to %s (%u joints).",
            link_name.c_str(),
            secondary_chains_[i].getNrOfJoints());
    }

    RCLCPP_INFO(
        get_node()->get_logger(),
        "KDL kinematics initialized successfully.");

    return true;
}

}  // namespace custom_franka_controllers
#include "pluginlib/class_list_macros.hpp"
// NOLINTNEXTLINE
PLUGINLIB_EXPORT_CLASS(custom_franka_controllers::JointVelocityNullspaceControllerNomodel,
                       controller_interface::ControllerInterface)
