# ROSMASTER X3 PLUS

* **Robot id:** `rosmaster_x3_plus`
* **Folder:** `robots_specs/rosmaster_x3_plus/`
* **Manufacturer:** Yahboom
* **Kind:** `mobile_manipulator`.
* **Embodiment:** ROSMASTER X3 PLUS: aluminium chassis with four 80 mm mecanum wheels on 520
  geared motors with Hall encoders, and a 6-DOF bus-servo arm (five joints and the gripper
  servo). Controller: Yahboom's ROS expansion board V3.0 (STM32F103, firmware Rosmaster V3.5.1,
  `/dev/myserial` at 115200 baud, ICM20948 IMU: V3.0 upgraded it from V1.0's MPU9250), driven from the
  main computer, a Jetson Orin NX SUPER or Orin Nano SUPER: one variant in Yahboom's courses
  (`19.For Jetson Orin-ROS1`), which run all of ROS 1, ROS Noetic, in the Docker container of
  `yahboomtechnology/ros-noetic`: tag `3.0.1` in the tutorials, no longer published; the stock ROS
  packages are those of `3.0.4`, the one tag Docker Hub publishes (`ros.yml` source `x3_image`).
  The product's Raspberry Pi 5 variant (ROS 1 in
  `yahboomtechnology/ros-melodic:1.4.1`) and Jetson Nano 4GB variant (Ubuntu 18.04 + ROS Melodic)
  are not described by this record. Lidar: YDLIDAR
  4ROS (ToF), `/dev/ydlidar`. Cameras: Orbbec Astra Pro Plus RGB-D camera (colour, depth and IR
  streams), and a USB UVC camera on the arm wrist (URDF `mono_link`; Yahboom's udev rule names
  it `/dev/camera_usb`), which the authoritative boot does not start (camera boot below).
* **Official product:** <https://category.yahboom.net/products/rosmaster-x3-plus>
* **Official URDF:** `robots_specs/rosmaster_x3_plus/yahboomcar_X3plus.urdf`
* **MuJoCo model:** `robots_specs/rosmaster_x3_plus/model.xml`, derived (Yahboom publishes no
  MJCF); conversion steps, adaptations and estimates in
  `robots_specs/rosmaster_x3_plus/import.md`.
* **ROS interface:** `robots_specs/rosmaster_x3_plus/ros.yml` (ROS 1).
* **Official tutorial source:** <https://github.com/YahboomTechnology/ROSMASTERX3-PLUS>,
  branch `main`, revision `9732c62247dfb57a899aea01e4fe72ed434bac6d`.
* **Official code download:**
  <https://drive.google.com/file/d/1SRg1aD_u8kyxxjm4vp0cFYxu8Ddj2sXU>,
  `ROSMASTER-X3Plus_ROS1_code.zip`; the URDF and meshes are in `yahboomcar_ws.zip`.
* **URDF SHA-256:** `17c7c8fac92774f0d0cd093fb7500704d3b5149998cb8b60c958f5352646919c`.
* **Workspace archive SHA-256:**
  `13d752e04cba3e34116912c3903bbe194e5ca5185c304036fb0ddedb59937162`.
* **Authoritative boot:** in the Docker container that `~/run_docker.sh` starts on the Jetson,
  which every Orin course enters first (`19.For Jetson Orin-ROS1/07.Docker-orin/5`, §5.5–§5.6),
  with `ROBOT_TYPE=X3plus` (and `RPLIDAR_TYPE=4ROS`) exported as the
  tutorials set them, `roslaunch yahboomcar_nav laser_astrapro_bringup.launch`, which the
  tutorials start before every lidar, camera, mapping and navigation course. From
  `yahboomcar_ws.zip`: `yahboomcar_ws/src/yahboomcar_nav/launch/laser_astrapro_bringup.launch`,
  the included `yahboomcar_bringup/launch/bringup.launch` with its parameter file
  `yahboomcar_bringup/param/robot_localization.yaml`, `yahboomcar_ctrl/launch/yahboom_joy.launch`,
  and `robot_description` from `yahboomcar_description/urdf/yahboomcar_X3plus.urdf` through
  `xacro --inorder` (`bringup.launch` L8-L9); from the
  same download's `software.zip`: `ydlidar_ros_driver/launch/TG.launch` and
  `orbbec-ros-sdk/launch/astraproplus.launch` with `astra_frames.launch`.
* **Boot robot_description:** `robots_specs/rosmaster_x3_plus/robot_description.urdf`, the exact
  `robot_description` the boot loads: the standard output of `xacro --inorder` on the pinned
  `yahboomcar_X3plus.urdf` that `bringup.launch` L8-L9 runs, as roslaunch stores it (unstripped).
  Its SHA-256 is `ros.yml`'s `model.robot_description.content.sha256`; how it was generated is
  recorded in `ros.yml`'s `/robot_description` parameter row.
* **Camera boot** (manufacturer): the arm's USB camera, `roslaunch usb_cam usb_cam-test.launch`
  run beside the authoritative boot (in a second terminal entering the same container with
  `docker exec`, §5.8 of the same tutorial), as Yahboom's
  `yahboomcar_voice_ctrl/launch/voice_ctrl_colorTracker.launch` runs it with the Astra (L5, L7
  with `VideoSwitch:=false`), in the version Yahboom's tutorial writes over usb_cam 0.3.7's file
  on the robot (`19.For Jetson Orin-ROS1/06.Linux operating system/7. Web page real-time
  monitoring.pdf`, §7.2): `/usb_cam` on `/dev/video0`, 640×480 `yuyv`, frame `usb_cam`, and
  `web_video_server`; `image_view` only with `open_view:=true`. Which device is `/dev/video0`
  while the Astra, itself a UVC device, is attached is not established, and the sources conflict:
  the Orin container's `run_docker.sh` (`19.For Jetson Orin-ROS1/07.Docker-orin/5`, §5.5) passes
  only named devices, `--device=/dev/camera_usb` for the arm camera and `/dev/camera_depth`, with no
  `/dev/video0`, no `-v /dev` and no `--privileged`; the record keeps the launch's literal
  `/dev/video0`.
* **Documentation:** <http://www.yahboom.net/study/ROSMASTER-X3-PLUS>

The tutorial repository is not the robot's complete ROS source; use the pinned
vendor code download to establish the interface. Preserve the official base, arm,
gripper and sensor geometry. The interface description must cover driving and
its stop, odometry, arm and gripper control, transforms and camera/lidar streams.
