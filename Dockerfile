# Base image with ROS 2 Humble and Gazebo already installed
FROM osrf/ros:humble-desktop

# Environment settings
ENV DEBIAN_FRONTEND=noninteractive
ENV WORKSPACE=/ros2_ws

# Setup workspace directory
RUN mkdir -p ${WORKSPACE}/src
WORKDIR ${WORKSPACE}

# Install essential dependencies
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-colcon-common-extensions \
    ros-humble-gazebo-ros-pkgs \
    ros-humble-turtlebot3 \
    ros-humble-turtlebot3-msgs \
    ros-humble-turtlebot3-simulations \
    tmux \
    nano \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages for PyTorch and visualization
RUN pip3 install --no-cache-dir \
    torch \
    numpy \
    matplotlib \
    tensorboard \
    gymnasium

# Setup environment sourcing
RUN echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc \
    && echo "export TURTLEBOT3_MODEL=burger" >> ~/.bashrc

CMD ["bash"]
