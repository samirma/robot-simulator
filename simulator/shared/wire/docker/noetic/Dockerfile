# Wire base image, ROS 1: ROS Noetic (the distribution every ROS 1 robot of the robot
# specification records) with rosbridge_suite and the stock ROS packages the recorded
# boots run. Built by spawn.sh on first use, from pinned sources: the base image by digest
# (multi-arch; arm64 on Apple silicon); every ROS package from the dated Noetic snapshot
# below (snapshots.ros.org; the last Noetic sync, identical to the `final` snapshot the base
# image points at), the boots' stock nodes also by their exact release (the build suffix is
# per architecture, hence the `*`); and every Ubuntu package from the dated snapshot of the
# Ubuntu archive below (snapshot.ubuntu.com: the focal archive, every pocket the base image
# uses, as published at 2026-10-02 22:30 UTC, the state the wire images were built and
# checked against; signed by the Ubuntu archive key the base image holds; one URL serves
# every architecture), never the live archives the base image points at. Robot layers built
# on this image install from these same snapshots, except that a robot whose own system image
# ships older ROS releases installs its ROS packages from the one dated ROS snapshot that
# image's packages are the builds of, its boot's stock packages at that image's releases (the
# myAGV's and the ROSMASTER X3 PLUS's layers).
FROM ros:noetic-ros-base@sha256:72b8bc59035dc0a5b8e07aae28c16caa84192971d72d207c72ed734fb1d5e97d
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
RUN test -s /usr/share/keyrings/ros1-snapshots-archive-keyring.gpg \
    && for suite in focal focal-updates focal-backports focal-security; do \
         echo "deb https://snapshot.ubuntu.com/ubuntu/20261002T223000Z $suite main restricted universe multiverse"; \
       done > /etc/apt/sources.list \
    && echo "deb [ signed-by=/usr/share/keyrings/ros1-snapshots-archive-keyring.gpg ] http://snapshots.ros.org/noetic/2025-05-29/ubuntu focal main" \
         > /etc/apt/sources.list.d/ros1-snapshots.list \
    && ! grep -rqs 'packages.ros.org\|noetic/final' /etc/apt/sources.list /etc/apt/sources.list.d \
    && ! grep -rqsE '(archive|ports|security)\.ubuntu\.com' /etc/apt/sources.list /etc/apt/sources.list.d
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-noetic-rosbridge-server=0.11.17-1focal.* \
      ros-noetic-rosbridge-library=0.11.17-1focal.* \
      ros-noetic-rosapi=0.11.17-1focal.* \
      ros-noetic-robot-state-publisher=1.15.3-1focal.* \
      ros-noetic-joint-state-publisher=1.15.2-1focal.* \
      ros-noetic-tf=1.13.4-1focal.* \
      ros-noetic-tf2-ros ros-noetic-xacro ros-noetic-sensor-msgs ros-noetic-nav-msgs \
      ros-noetic-trajectory-msgs ros-noetic-control-msgs ros-noetic-std-srvs \
      ros-noetic-actionlib ros-noetic-actionlib-msgs ros-noetic-diagnostic-msgs \
      ros-noetic-image-transport ros-noetic-camera-info-manager \
      ros-noetic-cv-bridge \
      python3-yaml python3-numpy python3-catkin-tools git build-essential \
    && rm -rf /var/lib/apt/lists/*
ENV ROS_DISTRO=noetic RSIM_DIALECT=ros1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
LABEL org.rsim.wire=noetic org.rsim.rosbridge=0.11.17 org.rsim.ros_snapshot=noetic/2025-05-29 \
      org.rsim.ubuntu_snapshot=focal/20261002T223000Z
