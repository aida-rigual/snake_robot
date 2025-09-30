cmake_minimum_required(VERSION 3.5)
project(urdf_example)

# Default to C99
if(NOT CMAKE_C_STANDARD)
  set(CMAKE_C_STANDARD 99)
endif()

# Default to C++14
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclpy REQUIRED)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

# Install resource directories
install(
  DIRECTORY mesh description launch worlds config
  DESTINATION share/${PROJECT_NAME}
)

# Install Python scripts
install(
  PROGRAMS 
    scripts/csv_joint_state_publisher.py  # Added your new script
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/analyze_robot.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()