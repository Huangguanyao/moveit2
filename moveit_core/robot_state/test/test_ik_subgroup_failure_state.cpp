#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

#include <moveit/kinematics_base/kinematics_base.hpp>
#include <moveit/robot_model/joint_model_group.hpp>
#include <moveit/robot_model/robot_model.hpp>
#include <moveit/robot_state/robot_state.hpp>
#include <rclcpp/rclcpp.hpp>
#include <srdfdom/model.h>
#include <urdf_parser/urdf_parser.h>

namespace
{
class DeterministicIKSolver : public kinematics::KinematicsBase
{
public:
  DeterministicIKSolver(std::string joint_name, bool succeeds)
  : joint_names_{std::move(joint_name)}, succeeds_(succeeds)
  {
  }

  bool getPositionIK(const geometry_msgs::msg::Pose&, const std::vector<double>&, std::vector<double>&,
                     moveit_msgs::msg::MoveItErrorCodes&, const kinematics::KinematicsQueryOptions&) const override
  {
    return false;
  }

  bool searchPositionIK(const geometry_msgs::msg::Pose&, const std::vector<double>&, double,
                        std::vector<double>& solution, moveit_msgs::msg::MoveItErrorCodes& error,
                        const kinematics::KinematicsQueryOptions&) const override
  {
    return answer(solution, error);
  }

  bool searchPositionIK(const geometry_msgs::msg::Pose&, const std::vector<double>&, double,
                        const std::vector<double>&, std::vector<double>& solution,
                        moveit_msgs::msg::MoveItErrorCodes& error,
                        const kinematics::KinematicsQueryOptions&) const override
  {
    return answer(solution, error);
  }

  bool searchPositionIK(const geometry_msgs::msg::Pose&, const std::vector<double>&, double,
                        std::vector<double>& solution, const IKCallbackFn&,
                        moveit_msgs::msg::MoveItErrorCodes& error,
                        const kinematics::KinematicsQueryOptions&) const override
  {
    return answer(solution, error);
  }

  bool searchPositionIK(const geometry_msgs::msg::Pose&, const std::vector<double>&, double,
                        const std::vector<double>&, std::vector<double>& solution, const IKCallbackFn&,
                        moveit_msgs::msg::MoveItErrorCodes& error,
                        const kinematics::KinematicsQueryOptions&) const override
  {
    return answer(solution, error);
  }

  bool getPositionFK(const std::vector<std::string>&, const std::vector<double>&,
                     std::vector<geometry_msgs::msg::Pose>&) const override
  {
    return false;
  }

  const std::vector<std::string>& getJointNames() const override
  {
    return joint_names_;
  }

  const std::vector<std::string>& getLinkNames() const override
  {
    return tip_names_;
  }

  void setTip(std::string tip)
  {
    tip_names_ = {std::move(tip)};
  }

private:
  bool answer(std::vector<double>& solution, moveit_msgs::msg::MoveItErrorCodes& error) const
  {
    if (!succeeds_)
    {
      error.val = moveit_msgs::msg::MoveItErrorCodes::NO_IK_SOLUTION;
      return false;
    }
    solution = {0.7};
    error.val = moveit_msgs::msg::MoveItErrorCodes::SUCCESS;
    return true;
  }

  std::vector<std::string> joint_names_;
  std::vector<std::string> tip_names_;
  bool succeeds_;
};
}  // namespace

TEST(RobotState, FailedSubgroupIKPreservesState)
{
  if (!rclcpp::ok())
    rclcpp::init(0, nullptr);

  const std::string urdf_xml = R"(
    <robot name="tiny_dual">
      <link name="base"/><link name="tip_a"/><link name="tip_b"/>
      <joint name="joint_a" type="revolute"><parent link="base"/><child link="tip_a"/><axis xyz="0 0 1"/><limit lower="-2" upper="2" effort="10" velocity="1"/></joint>
      <joint name="joint_b" type="revolute"><parent link="base"/><child link="tip_b"/><axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="10" velocity="1"/></joint>
    </robot>)";
  const std::string srdf_xml = R"(
    <robot name="tiny_dual">
      <group name="alpha_arm"><chain base_link="base" tip_link="tip_a"/></group>
      <group name="zeta_arm"><chain base_link="base" tip_link="tip_b"/></group>
      <group name="dual_arm"><group name="alpha_arm"/><group name="zeta_arm"/></group>
    </robot>)";

  auto urdf = urdf::parseURDF(urdf_xml);
  ASSERT_TRUE(urdf);
  auto srdf = std::make_shared<srdf::Model>();
  ASSERT_TRUE(srdf->initString(*urdf, srdf_xml));
  auto model = std::make_shared<moveit::core::RobotModel>(urdf, srdf);

  std::map<std::string, moveit::core::SolverAllocatorFn> allocators;
  allocators["alpha_arm"] = [](const moveit::core::JointModelGroup* group) {
    auto solver = std::make_shared<DeterministicIKSolver>("joint_a", true);
    solver->setValues("robot_description", group->getName(), "base", {"tip_a"}, 0.0);
    solver->setTip("tip_a");
    return solver;
  };
  allocators["zeta_arm"] = [](const moveit::core::JointModelGroup* group) {
    auto solver = std::make_shared<DeterministicIKSolver>("joint_b", false);
    solver->setValues("robot_description", group->getName(), "base", {"tip_b"}, 0.0);
    solver->setTip("tip_b");
    return solver;
  };
  model->setKinematicsAllocators(allocators);

  moveit::core::RobotState state(model);
  state.setToDefaultValues();
  const auto* group = model->getJointModelGroup("dual_arm");
  ASSERT_TRUE(group);
  std::vector<double> before;
  state.copyJointGroupPositions(group, before);

  EigenSTL::vector_Isometry3d poses(2, Eigen::Isometry3d::Identity());
  const std::vector<std::string> tips{"tip_a", "tip_b"};
  EXPECT_FALSE(state.setFromIK(group, poses, tips, 0.01));

  std::vector<double> after;
  state.copyJointGroupPositions(group, after);
  EXPECT_EQ(before, after);
}
