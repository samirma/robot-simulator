# Message-only build of the orbbec_camera package: its msg/ and srv/ are the pinned
# OrbbecSDK_ROS1 release's, read where the image's Dockerfile checks it out (/opt/rsim_src/ob);
# the camera driver itself is simulated. This directory reaches the image only through
# read-only mounts: a bind mount while the image is built, and the wire's read-only mount of
# the simulator at run time, where the workspace's src/orbbec_camera links to it.
cmake_minimum_required(VERSION 3.0.2)
project(orbbec_camera)
find_package(catkin REQUIRED COMPONENTS message_generation std_msgs sensor_msgs)
add_message_files(DIRECTORY /opt/rsim_src/ob/msg FILES DeviceInfo.msg Extrinsics.msg Metadata.msg)
add_service_files(DIRECTORY /opt/rsim_src/ob/srv FILES GetBool.srv SetBool.srv GetCameraInfo.srv
                  GetCameraParams.srv GetDeviceInfo.srv GetInt32.srv GetString.srv SetInt32.srv
                  SetString.srv)
generate_messages(DEPENDENCIES std_msgs sensor_msgs)
catkin_package(CATKIN_DEPENDS message_runtime std_msgs sensor_msgs)
