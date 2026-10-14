# myAGV wire image: the Noetic wire base with the stock ROS packages the boot and its camera boot
# run at the releases the robot's own system image ships (robots_specs/myagv/ros.yml, source
# myagv_image: robot_state_publisher 1.15.2, joint_state_publisher 1.15.1, tf 1.13.2, geometry2's
# tf2 and tf2_ros 0.7.5, image_common's image_transport and camera_info_manager 1.12.0, and the
# image_transport plugins compressed, compressedDepth and theora 1.14.0 that image carries, with
# their dynamic_reconfigure 1.7.3, and the client libraries roscpp and rospy 1.15.14 with roscpp's
# XML-RPC library xmlrpcpp 1.15.14), plus the vendor's own robot_pose_ekf (a modified copy that
# publishes nav_msgs/Odometry), built from the pinned myagv_ros revision. That image's ROS packages
# are the builds of one dated snapshot of the ROS repository, snapshots.ros.org noetic 2022-10-12,
# so this layer installs ROS packages from that snapshot alone (signed by the ROS snapshot key the
# base image holds), in place of the base image's: the stock packages and client libraries by
# their release (the build suffix is per architecture, hence the `*`), brought down from the base
# image's newer ones; every other ROS package stays the base image's (ROS infrastructure:
# rosbridge_suite 0.11.17). Its one Ubuntu package (liborocos-bfl-dev) comes from the base image's
# dated Ubuntu archive snapshot (snapshot.ubuntu.com focal 20261002T223000Z).
ARG BASE
FROM ${BASE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# (apt retries: the archive snapshot can answer a request 503 Service Unavailable)
RUN test -s /usr/share/keyrings/ros1-snapshots-archive-keyring.gpg \
    && echo "deb [ signed-by=/usr/share/keyrings/ros1-snapshots-archive-keyring.gpg ] http://snapshots.ros.org/noetic/2022-10-12/ubuntu focal main" \
         > /etc/apt/sources.list.d/ros1-snapshots.list \
    && ! grep -rqs 'packages.ros.org\|noetic/final\|noetic/2025-05-29' /etc/apt/sources.list /etc/apt/sources.list.d \
    && apt-get -o Acquire::Retries=10 update \
    && apt-get -o Acquire::Retries=10 install -y --no-install-recommends --allow-downgrades \
      ros-noetic-robot-state-publisher=1.15.2-1focal.* \
      ros-noetic-joint-state-publisher=1.15.1-1focal.* \
      ros-noetic-tf=1.13.2-1focal.* \
      ros-noetic-tf2=0.7.5-1focal.* ros-noetic-tf2-ros=0.7.5-1focal.* ros-noetic-tf2-msgs=0.7.5-1focal.* \
      ros-noetic-tf2-py=0.7.5-1focal.* ros-noetic-tf2-kdl=0.7.5-1focal.* \
      ros-noetic-image-transport=1.12.0-1focal.* ros-noetic-camera-info-manager=1.12.0-1focal.* \
      ros-noetic-camera-calibration-parsers=1.12.0-1focal.* \
      ros-noetic-compressed-image-transport=1.14.0-1focal.* \
      ros-noetic-compressed-depth-image-transport=1.14.0-1focal.* \
      ros-noetic-theora-image-transport=1.14.0-1focal.* \
      ros-noetic-dynamic-reconfigure=1.7.3-1focal.* \
      ros-noetic-roscpp=1.15.14-1focal.* ros-noetic-rospy=1.15.14-1focal.* \
      ros-noetic-xmlrpcpp=1.15.14-1focal.* \
      liborocos-bfl-dev \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/rsim_src /opt/rsim_ws/src && cd /opt/rsim_src \
 && git init -q myagv_ros && cd myagv_ros \
 && git remote add origin https://github.com/elephantrobotics/myagv_ros.git \
 && git fetch -q --depth 1 origin c71f3cc574e5ed1973a925238eabe88662cfa701 \
 && git checkout -q FETCH_HEAD \
 && cp -r robot_pose_ekf /opt/rsim_ws/src/ \
 && source /opt/ros/noetic/setup.bash && cd /opt/rsim_ws \
 && catkin_make -DCMAKE_BUILD_TYPE=Release > /tmp/build.log 2>&1 || (tail -40 /tmp/build.log; exit 1)
LABEL org.rsim.wire=myagv org.rsim.myagv_ros=c71f3cc574e5ed1973a925238eabe88662cfa701 \
      org.rsim.ros_snapshot=noetic/2022-10-12
