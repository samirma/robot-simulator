# AiNex wire image: the Noetic wire base plus the vendor's own workspace at the path its
# boot uses (/home/ubuntu/ros_ws), from the pinned Hiwonder/ainex revision: the message
# packages (ainex_interfaces, ros_robot_controller, sensor_msgs_ext), the board node
# (ros_robot_controller), the gait engine and controller (ainex_kinematics, with its
# aarch64 CPython 3.8 extension modules walking_module.so and kinematics.so), ainex_sdk,
# imu_calib and the calibration files, the app node (ainex_app) with the example package
# it imports and reads its calibration from (ainex_example), the gamepad mapper
# joystick_control.py (ainex_peripherals); the stock packages its boot
# runs (image_proc, imu_complementary_filter, web_video_server) and the state-machine
# library the app imports (python3-transitions, Ubuntu's). The board and GPIO hardware are
# simulated at run time (wire/robots/sim_libs), so the vendor code runs unchanged. Every package comes
# from the base image's dated snapshots (ROS: snapshots.ros.org noetic 2025-05-29; Ubuntu:
# snapshot.ubuntu.com focal 20261002T223000Z), the stock nodes also by the release the
# interface file records (image_proc 1.17.0, imu_complementary_filter 1.2.7, joy 1.15.1; the
# build suffix is per architecture, hence the `*`); /face_detect's mediapipe and the packages
# it needs come from PyPI, each by version and sha256 (mediapipe.txt), into /opt/mediapipe,
# on that node's path only.
ARG BASE
FROM ${BASE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# (apt retries: the archive snapshot can answer a request 503 Service Unavailable)
RUN apt-get -o Acquire::Retries=10 update && apt-get -o Acquire::Retries=10 install -y --no-install-recommends \
      ros-noetic-imu-complementary-filter=1.2.7-1focal.* \
      ros-noetic-image-proc=1.17.0-1focal.* \
      ros-noetic-joy=1.15.1-1focal.* \
      ros-noetic-web-video-server \
      ros-noetic-nodelet ros-noetic-dynamic-reconfigure ros-noetic-message-generation \
      libeigen3-dev python3-opencv python3-serial python3-scipy python3-transitions \
    && rm -rf /var/lib/apt/lists/*
ENV AINEX_REV=e8fe2a816797cf83054135160df5a82ec3596a69
RUN mkdir -p /opt/rsim_src /home/ubuntu/ros_ws/src && cd /opt/rsim_src && git init -q ainex && cd ainex \
 && git remote add origin https://github.com/Hiwonder/ainex.git \
 && git fetch -q --depth 1 origin ${AINEX_REV} && git checkout -q FETCH_HEAD \
 && mkdir -p /home/ubuntu/ros_ws/src/ainex_driver /home/ubuntu/ros_ws/src/third_party \
 && cp -r src/ainex_interfaces src/ainex_calibration src/ainex_app src/ainex_example \
          src/ainex_peripherals /home/ubuntu/ros_ws/src/ \
 && cp -r src/ainex_driver/ros_robot_controller src/ainex_driver/ainex_kinematics \
          src/ainex_driver/ainex_sdk /home/ubuntu/ros_ws/src/ainex_driver/ \
 && cp -r src/third_party/ros-sensor_msgs_ext src/third_party/imu_calib /home/ubuntu/ros_ws/src/third_party/ \
 && source /opt/ros/noetic/setup.bash && cd /home/ubuntu/ros_ws \
 && catkin_make -DCMAKE_BUILD_TYPE=Release > /tmp/build.log 2>&1 || (tail -60 /tmp/build.log; exit 1)
RUN mkdir -p /home/ubuntu/software/ainex_controller/ActionGroups /home/ubuntu/.ros/camera_info \
 && source /home/ubuntu/ros_ws/devel/setup.bash \
 && python3 -c "import transitions, ainex_app.common, ainex_example.pid_track, ainex_example.approach_object, ainex_example.visual_patrol, ainex_kinematics.gait_manager, ainex_sdk.voice_play" \
 && test -f /home/ubuntu/ros_ws/src/ainex_example/config/calib.yaml \
 && test -f "$(rospack find ainex_peripherals)/scripts/joystick_control.py"
# (the list is simulator data: a read-only BuildKit bind mount for this step, never a copy,
# at the path the wire's read-only mount of the simulator puts it at run time)
RUN --mount=type=bind,source=mediapipe.txt,target=/opt/rsim/simulator/shared/wire/docker/ainex/mediapipe.txt,ro \
    apt-get -o Acquire::Retries=10 update \
 && apt-get -o Acquire::Retries=10 install -y --no-install-recommends python3-pip \
 && rm -rf /var/lib/apt/lists/* \
 && pip3 install --no-cache-dir --no-deps --require-hashes --target /opt/mediapipe \
      -r /opt/rsim/simulator/shared/wire/docker/ainex/mediapipe.txt \
 && PYTHONPATH=/opt/mediapipe python3 -c "import mediapipe as mp; mp.solutions.drawing_utils; mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)"
LABEL org.rsim.wire=ainex org.rsim.ainex=e8fe2a816797cf83054135160df5a82ec3596a69 org.rsim.mediapipe=0.10.9
