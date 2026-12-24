# SM2ITH: Safe Mobile Manipulation with Interactive Human Prediction via
# Task-Hierarchical Bilevel Model Predictive Control (D'Orazio et al., ICRA 2026)
# PyBullet simulation of the README ("Run Pybullet Simulation"), headless, CPU only.
#
# Build:
#   docker build -t sm2ith:demo .
# Run the demo (acados code generation + the simulation of config/simulation_stretch.yaml, twice, checked
# by docker/demo/evaluate.py; about 5 minutes; -e STRICT=1 counts every criterion in the exit code):
#   docker run --rm sm2ith:demo
# Keep the trajectories: add  -e DEMO_OUT=/out -v <writable folder>:/out
# Other scenarios: see docker/demo/run_batch.py
FROM ros:humble-ros-base-jammy

ARG JOBS=2
ARG ACADOS_COMMIT=b4bf5cd640cd8e55863e41e06509435025f9c20b
ARG TERA_VERSION=v0.0.34

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git curl ca-certificates python3-pip python3-dev \
        ros-humble-tf-transformations ros-humble-control-msgs ros-humble-xacro ros-humble-nav-msgs \
        python3-ament-package ros-humble-rosidl-typesupport-c \
    && rm -rf /var/lib/apt/lists/*

# pinocchio with the CasADi bindings, from robotpkg as in the README (/opt/openrobots)
RUN mkdir -p /etc/apt/keyrings \
    && curl -fsSL --retry 5 http://robotpkg.openrobots.org/packages/debian/robotpkg.asc -o /etc/apt/keyrings/robotpkg.asc \
    && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/robotpkg.asc] http://robotpkg.openrobots.org/packages/debian/pub jammy robotpkg" \
        > /etc/apt/sources.list.d/robotpkg.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        robotpkg-py310-pinocchio=3.4.0 robotpkg-pinocchio=3.4.0 \
        robotpkg-py310-casadi=3.6.7 robotpkg-casadi=3.6.7 \
        robotpkg-py310-eigenpy=3.10.3 robotpkg-py310-coal=3.0.1 robotpkg-coal=3.0.1 robotpkg-qpoases=3.2.1r1 \
    && rm -rf /var/lib/apt/lists/*

# acados at the commit of the README; t_renderer is fetched here because acados asks for it interactively
RUN git clone https://github.com/acados/acados.git /opt/acados && cd /opt/acados \
    && git checkout ${ACADOS_COMMIT} && git submodule update --recursive --init
RUN cd /opt/acados && mkdir -p build && cd build \
    && cmake -DACADOS_PYTHON=ON .. && make -j${JOBS} && make install -j${JOBS} \
    && mkdir -p /opt/acados/bin \
    && curl -fsSL --retry 5 -o /opt/acados/bin/t_renderer \
        https://github.com/acados/tera_renderer/releases/download/${TERA_VERSION}/t_renderer-${TERA_VERSION}-linux \
    && chmod +x /opt/acados/bin/t_renderer

# Python requirements of the README; the versions are pinned only to repeat the tested set
COPY requirements.txt /tmp/requirements.txt
COPY docker/constraints.txt /tmp/constraints.txt
RUN python3 -m pip install --no-cache-dir --retries 10 --timeout 60 \
        -r /tmp/requirements.txt -c /tmp/constraints.txt scipy matplotlib \
    && python3 -m pip install --no-cache-dir --no-deps -e /opt/acados/interfaces/acados_template \
    && python3 -m pip install --no-cache-dir --retries 10 -c /tmp/constraints.txt future-fstrings Deprecated
RUN git clone https://github.com/sybrenstuvel/Python-RVO2.git /tmp/rvo2 \
    && cd /tmp/rvo2 && python3 -m pip install --no-cache-dir . --no-build-isolation && rm -rf /tmp/rvo2

# libGL and glib for the OpenCV that pyb_utils imports
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 osrr
USER osrr
ENV WORKSPACE=/home/osrr/sm2ith_ws/src/sm2ith
COPY --chown=osrr:osrr . ${WORKSPACE}

# The code imports itself as sm2ith.sm2ith_staging.sm2ith_bmpc..., a path that the repository does not have:
# a symlink gives that name to the clone, so the sources stay unchanged.
RUN mkdir -p /home/osrr/shim/sm2ith && ln -s ${WORKSPACE} /home/osrr/shim/sm2ith/sm2ith_staging \
    && cd /home/osrr/sm2ith_ws && . /opt/ros/humble/setup.sh \
    && colcon build --symlink-install --parallel-workers ${JOBS} \
        --packages-select sm2ith_utils sm2ith_plan sm2ith_control sm2ith_simulator sm2ith_run

ENV ACADOS_SOURCE_DIR=/opt/acados \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/openrobots/bin:$PATH \
    LD_LIBRARY_PATH=/opt/acados/lib:/opt/openrobots/lib \
    PYTHONPATH=/home/osrr/shim:/opt/openrobots/lib/python3.10/site-packages
WORKDIR ${WORKSPACE}
CMD ["bash", "docker/demo/run_demo.bash"]
