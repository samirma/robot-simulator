# SO-101 wire image: the Jazzy wire base plus what the approved community boot runs --
# ros2_control's controller_manager and the ros2_controllers the bringup spawns -- and, at
# /opt/rsim_ws, the simulator's stand-in for the hardware plugin the boot's robot_description
# names (feetech_ros2_driver/FeetechHardwareInterface; its sources are bind-mounted read-only
# for the build step alone). Every package comes from the base image's dated snapshots (ROS:
# snapshots.ros.org jazzy 2026-09-11; Ubuntu: snapshot.ubuntu.com noble 20261008T213000Z), the
# stock packages the boot runs also by the release the interface file records
# (ros2_controllers 4.42.1, diagnostics 4.2.7, pal_statistics 2.8.2; the build suffix is per
# architecture, hence the `*`). ros2_control 4.48.1, which the snapshot carries as 4.48.0, is
# built from its recorded revision in place of it, and parallel_gripper_controller is rebuilt
# from its recorded revision with one uninitialised member fixed (below). The wrist camera
# (usb_cam) is simulated (wire/ros2_usb_cam.py), so no camera driver is installed.
ARG BASE
FROM ${BASE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-controller-manager ros-jazzy-hardware-interface ros-jazzy-controller-interface \
      ros-jazzy-joint-trajectory-controller=4.42.1-1noble.* \
      ros-jazzy-joint-state-broadcaster=4.42.1-1noble.* \
      ros-jazzy-parallel-gripper-controller=4.42.1-1noble.* \
      ros-jazzy-position-controllers=4.42.1-1noble.* \
      ros-jazzy-diagnostic-updater=4.2.7-1noble.* \
      ros-jazzy-pal-statistics=2.8.2-1noble.* \
      ros-jazzy-pal-statistics-msgs=2.8.2-1noble.* \
      ros-jazzy-control-msgs ros-jazzy-ros2-control-cmake ros-jazzy-ament-cmake-gen-version-h \
    && rm -rf /var/lib/apt/lists/*
# The base image builds Fast DDS 2.14.7 over the snapshot's 2.14.6 package, whose CMake files for
# its own build type ("none") still name the 2.14.6 library that build replaced; without them a
# C++ package finds the 2.14.7 one.
RUN cd /opt/ros/jazzy/share/fastrtps/cmake && grep -q "2\.14\.7" fastrtps-shared-targets-release.cmake \
    && rm fastrtps-shared-targets-none.cmake fast-discovery-server-targets-none.cmake
# ros2_control 4.48.1 (b7f1a5d): every ros2_control package the boot loads. Two compile jobs
# keep the large translation units within a default Docker VM's memory.
ARG ROS2_CONTROL_REV=b7f1a5d420443c7a079f4c81e80d5e39759acf4c
RUN source /opt/ros/jazzy/setup.bash \
    && build() { cmake -S "$1" -B "/tmp/build/${1##*/}" -DCMAKE_BUILD_TYPE=Release \
                   -DCMAKE_INSTALL_PREFIX=/opt/ros/jazzy -DBUILD_TESTING=OFF \
                 && cmake --build "/tmp/build/${1##*/}" -j2 \
                 && cmake --install "/tmp/build/${1##*/}" \
                 && grep -q "<version>$2</version>" "/opt/ros/jazzy/share/${1##*/}/package.xml"; } \
    && git init -q /tmp/rc2 \
    && git -C /tmp/rc2 fetch -q --depth 1 https://github.com/ros-controls/ros2_control "$ROS2_CONTROL_REV" \
    && git -C /tmp/rc2 checkout -q FETCH_HEAD \
    && for p in controller_manager_msgs joint_limits hardware_interface controller_interface \
                controller_manager; do build "/tmp/rc2/$p" 4.48.1 > /tmp/build.log 2>&1 \
                || { tail -60 /tmp/build.log; exit 1; }; done \
    && rm -rf /tmp/rc2 /tmp/build /tmp/build.log
# parallel_gripper_controller 4.42.1 (ros2_controllers aacd842, the recorded revision) copies its
# member `computed_command_` into the action result's state.effort[0] but never initialises or
# writes it, so /gripper_controller/gripper_cmd returns whatever the heap held (e.g. 5.2e+170).
# The recorded boot configures no effort state interface (state_interfaces: position, velocity;
# /joint_states carries no effort): effort is not measured, so the wire reports 0.0. Rebuilt from
# the pinned revision with that one member zero-initialised, in place of the apt library; nothing
# else changes.
ARG ROS2_CONTROLLERS_REV=aacd842600a09d556b983ac3d53a0983e9ebcbb1
RUN git init -q /tmp/rc && cd /tmp/rc \
    && git fetch -q --depth 1 https://github.com/ros-controls/ros2_controllers "$ROS2_CONTROLLERS_REV" \
    && git checkout -q FETCH_HEAD \
    && hdr=parallel_gripper_controller/include/parallel_gripper_controller/parallel_gripper_action_controller.hpp \
    && grep -q '^  double computed_command_;' "$hdr" \
    && sed -i 's/^  double computed_command_;/  double computed_command_ = 0.0;/' "$hdr" \
    && grep -q '^  double computed_command_ = 0.0;' "$hdr" \
    && source /opt/ros/jazzy/setup.bash \
    && { cmake -S parallel_gripper_controller -B /tmp/pgc -DCMAKE_BUILD_TYPE=Release \
           -DCMAKE_INSTALL_PREFIX=/opt/ros/jazzy -DBUILD_TESTING=OFF \
         && cmake --build /tmp/pgc -j2 && cmake --install /tmp/pgc; } > /tmp/build.log 2>&1 \
    || { tail -60 /tmp/build.log; exit 1; }; \
    cd / && rm -rf /tmp/rc /tmp/pgc /tmp/build.log
# the servo bus stand-in, compiled into the image's workspace
RUN --mount=type=bind,source=feetech_ros2_driver,target=/opt/rsim/simulator/shared/wire/docker/so101/feetech_ros2_driver,ro \
    source /opt/ros/jazzy/setup.bash && mkdir -p /opt/rsim_ws && cd /opt/rsim_ws \
    && colcon build --base-paths /opt/rsim/simulator/shared/wire/docker/so101 \
         --packages-select feetech_ros2_driver --cmake-args -DCMAKE_BUILD_TYPE=Release \
         > /tmp/build.log 2>&1 || { tail -60 /tmp/build.log; exit 1; }; \
    rm -f /tmp/build.log && test -f /opt/rsim_ws/install/feetech_ros2_driver/lib/libfeetech_ros2_driver.so
RUN source /opt/ros/jazzy/setup.bash && source /opt/rsim_ws/install/setup.bash \
    && ros2 pkg prefix controller_manager && ros2 pkg prefix feetech_ros2_driver \
    && ls /opt/ros/jazzy/lib/controller_manager/ros2_control_node /opt/ros/jazzy/lib/controller_manager/spawner
LABEL org.rsim.wire=so101 org.rsim.ros2_control=b7f1a5d420443c7a079f4c81e80d5e39759acf4c \
      org.rsim.ros2_controllers=aacd842600a09d556b983ac3d53a0983e9ebcbb1
