# What Isaac Sim needs of a machine that the machine may not have, for
# PartCAD's 'docker' sandbox: the image the Isaac Sim plugin names as its
# 'dockerImage'.
#
# PartCAD runs a plugin that declares 'gpu: true' in a container of the image it
# names, handed every GPU and every driver capability through the NVIDIA
# Container Toolkit, wherever the machine has the toolkit -- and on the host
# otherwise. The toolkit brings the driver: its CUDA, its Vulkan and its OpenGL
# libraries, matched to the host's. What it does not bring is everything a
# program loads on top of the driver, and that is what this image is:
#
#   * Ubuntu 24.04, whose glibc (2.39) is above the 2.35 Isaac Sim 6.2 asks for;
#   * CPython 3.12, the one Isaac Sim 6.2 is built for, with 'venv', in which
#     PartCAD builds the sandbox's environments;
#   * the Vulkan loader and the X, GL and system libraries Kit -- the application
#     Isaac Sim is -- loads even when it shows nothing.
#
# Isaac Sim itself is not in it. PartCAD's sandbox builds an environment of its
# own in the container, which sees none of the image's Python packages, and
# installs the plugin's 'pythonRequirements' into it from NVIDIA's index --
# once, into a directory on the host that outlives the container -- exactly as
# a sandbox on the host does. So the image carries nothing of NVIDIA's, and
# whoever runs the plugin installs Isaac Sim under their own acceptance of
# NVIDIA's licence, as on the host.
FROM ubuntu:24.04

# Ubuntu's mirrors are briefly out of step with their own indexes while an
# update is published; a few retries ride that out.
RUN printf 'Acquire::Retries "5";\n' > /etc/apt/apt.conf.d/80-retries

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        python3 \
        python3-venv \
        libvulkan1 \
        libegl1 \
        libgl1 \
        libglu1-mesa \
        libglx0 \
        libopengl0 \
        libglib2.0-0t64 \
        libgomp1 \
        libatomic1 \
        libnss3 \
        libdbus-1-3 \
        libx11-6 \
        libx11-xcb1 \
        libxext6 \
        libxrender1 \
        libxi6 \
        libxrandr2 \
        libxinerama1 \
        libxcursor1 \
        libxt6t64 \
        libsm6 \
        libice6 \
        libxkbcommon0 \
        libxkbcommon-x11-0 \
        libxcb1 \
    && rm -rf /var/lib/apt/lists/*

# Where the Vulkan loader looks for the NVIDIA driver, which the toolkit mounts
# into the container but does not always describe to the loader.
RUN mkdir -p /usr/share/vulkan/icd.d \
    && printf '%s\n' '{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"}}' \
        > /usr/share/vulkan/icd.d/nvidia_icd.json

# Every GPU, and every driver capability: compute for CUDA, graphics and display
# for Vulkan, which Kit initializes whatever it draws. PartCAD asks for the same
# when it hands the container the GPU; stated here for whoever runs the image
# by hand.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all

LABEL org.opencontainers.image.source="https://github.com/partcad/partcad-sim-isaac"
LABEL org.opencontainers.image.description="What NVIDIA Isaac Sim needs of a machine, for PartCAD's Isaac Sim simulation plugin's docker sandbox: Python 3.12 and Kit's libraries, and none of NVIDIA's software"
LABEL org.opencontainers.image.licenses="Apache-2.0"
