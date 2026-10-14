# ROSMASTER X3 PLUS wire image: the Noetic wire base plus what its recorded boot runs that
# needs no hardware (imu_filter_madgwick, robot_localization's EKF, joy, and the
# web_video_server of the arm camera's usb_cam-test.launch and the image_transport plugins compressed,
# compressedDepth and theora its camera publisher carries) and:
#   * the vendor's yahboomcar_msgs, yahboomcar_bringup (the real driver_node script,
#     base_node and dynamic_reconfigure configs) and yahboomcar_ctrl (yahboom_joy), from
#     the pinned workspace archive yahboomcar_ws.zip (sha256 13d752e0..., put into the build
#     context by spawn.sh from the verified cache). The driver runs unchanged against the
#     simulator's board library (wire/robots/sim_libs/Rosmaster_Lib.py);
#   * orbbec_camera's messages and services, from Orbbec's public OrbbecSDK_ROS1 v1.4.2
#     (commit 7ef885a4), whose msg/ and srv/ files are byte-identical to the vendor's own
#     copy in software.zip (orbbec_camera 1.2.9; robots_specs/rosmaster_x3_plus/import.md),
#     built by the simulator's message-only package description (orbbec_camera_msgs/). That
#     description is simulator code, so it reaches the image only through read-only mounts
#     (simulator spec §2.4), never a copy: a BuildKit bind mount, read-only, for the build, at
#     the path where the wire's read-only mount of the simulator puts it at run time, and the
#     workspace's src/orbbec_camera is a link to that path (rospkg and catkin follow links).
# The stock ROS packages are at the releases the robot's own Docker image ships
# (robots_specs/rosmaster_x3_plus/ros.yml, source x3_image: yahboomtechnology/ros-noetic:3.0.4):
# robot_state_publisher 1.15.2, tf 1.13.2, geometry2's tf2 and tf2_ros 0.7.7, imu_filter_madgwick
# 1.2.6, robot_localization 2.7.7, joy 1.15.1 (the release of the copy in the vendor's workspace),
# diagnostic_updater 1.11.0, dynamic_reconfigure 1.7.3, image_common's image_transport and
# camera_info_manager 1.12.0, web_video_server 0.2.2, the image_transport plugins 1.15.0, and the
# client libraries roscpp and rospy 1.17.0 with roscpp's XML-RPC library xmlrpcpp 1.17.0. That
# image's ROS packages are exactly the builds of one dated snapshot of the ROS repository,
# snapshots.ros.org noetic 2025-01-30, so this layer installs ROS packages from that snapshot alone
# (signed by the ROS snapshot key the base image holds), in place of the base image's: the stock
# packages and client libraries by their release (the build suffix is per architecture, hence the
# `*`), brought down from the base image's newer ones; every other ROS package stays the base
# image's (ROS infrastructure: rosbridge_suite 0.11.17). Ubuntu packages come from the base
# image's dated archive snapshot (snapshot.ubuntu.com focal 20261002T223000Z).
ARG BASE
FROM ${BASE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# (apt retries: the archive snapshot can answer a request 503 Service Unavailable)
RUN test -s /usr/share/keyrings/ros1-snapshots-archive-keyring.gpg \
    && echo "deb [ signed-by=/usr/share/keyrings/ros1-snapshots-archive-keyring.gpg ] http://snapshots.ros.org/noetic/2025-01-30/ubuntu focal main" \
         > /etc/apt/sources.list.d/ros1-snapshots.list \
    && ! grep -rqs 'packages.ros.org\|noetic/final\|noetic/2025-05-29' /etc/apt/sources.list /etc/apt/sources.list.d \
    && apt-get -o Acquire::Retries=10 update \
    && apt-get -o Acquire::Retries=10 install -y --no-install-recommends --allow-downgrades \
      ros-noetic-robot-state-publisher=1.15.2-1focal.* \
      ros-noetic-tf=1.13.2-1focal.* \
      ros-noetic-tf2=0.7.7-1focal.* ros-noetic-tf2-ros=0.7.7-1focal.* ros-noetic-tf2-msgs=0.7.7-1focal.* \
      ros-noetic-tf2-py=0.7.7-1focal.* ros-noetic-tf2-kdl=0.7.7-1focal.* \
      ros-noetic-imu-filter-madgwick=1.2.6-1focal.* \
      ros-noetic-robot-localization=2.7.7-1focal.* \
      ros-noetic-joy=1.15.1-1focal.* \
      ros-noetic-diagnostic-updater=1.11.0-1focal.* \
      ros-noetic-dynamic-reconfigure=1.7.3-1focal.* \
      ros-noetic-image-transport=1.12.0-1focal.* ros-noetic-camera-info-manager=1.12.0-1focal.* \
      ros-noetic-camera-calibration-parsers=1.12.0-1focal.* \
      ros-noetic-web-video-server=0.2.2-1focal.* \
      ros-noetic-compressed-image-transport=1.15.0-1focal.* \
      ros-noetic-compressed-depth-image-transport=1.15.0-1focal.* \
      ros-noetic-theora-image-transport=1.15.0-1focal.* \
      ros-noetic-roscpp=1.17.0-1focal.* ros-noetic-rospy=1.17.0-1focal.* \
      ros-noetic-xmlrpcpp=1.17.0-1focal.* \
      ros-noetic-message-generation \
    && rm -rf /var/lib/apt/lists/*
COPY vendor/yahboomcar_msgs /opt/rsim_ws/src/yahboomcar_msgs
COPY vendor/yahboomcar_bringup /opt/rsim_ws/src/yahboomcar_bringup
COPY vendor/yahboomcar_ctrl /opt/rsim_ws/src/yahboomcar_ctrl
ARG ORBBEC_MSGS=/opt/rsim/simulator/shared/wire/docker/rosmaster_x3_plus/orbbec_camera_msgs
RUN mkdir -p /opt/rsim_src && cd /opt/rsim_src && git init -q ob && cd ob \
 && git remote add origin https://github.com/orbbec/OrbbecSDK_ROS1.git \
 && git fetch -q --depth 1 origin 7ef885a4a168df02948ca97da216751a83d40471 \
 && git checkout -q FETCH_HEAD \
 && ln -s ${ORBBEC_MSGS} /opt/rsim_ws/src/orbbec_camera
RUN --mount=type=bind,source=orbbec_camera_msgs,target=/opt/rsim/simulator/shared/wire/docker/rosmaster_x3_plus/orbbec_camera_msgs,ro \
    source /opt/ros/noetic/setup.bash && cd /opt/rsim_ws \
 && catkin_make -DCMAKE_BUILD_TYPE=Release > /tmp/build.log 2>&1 || (tail -40 /tmp/build.log; exit 1)
LABEL org.rsim.wire=rosmaster_x3_plus org.rsim.ros_snapshot=noetic/2025-01-30
