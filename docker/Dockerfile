# mxl-gpu: the agent image (also carries libmxl-gpu, its headers and mxl-gpu-test).
#
#   docker build -f docker/Dockerfile -t mxl-gpu-agent .
#   docker run --runtime nvidia --gpus all -v /Volumes/mxl:/Volumes/mxl --user 1000:1000 mxl-gpu-agent
ARG MXL_REF=218ddaa0a08c12ffe75fc475ae65aa3d9eef16d7

FROM debian:trixie AS build
ARG MXL_REF
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git cmake ninja-build g++ curl zip unzip tar pkg-config python3 \
    && rm -rf /var/lib/apt/lists/*
COPY scripts/build-mxl.sh /src/scripts/build-mxl.sh
RUN MXL_REF=${MXL_REF} /src/scripts/build-mxl.sh /opt/mxl
COPY CMakeLists.txt /src/
COPY include /src/include
COPY src /src/src
COPY agent /src/agent
COPY tools /src/tools
COPY tests /src/tests
COPY third_party /src/third_party
RUN cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/mxl-gpu \
        -DCMAKE_PREFIX_PATH="/opt/mxl;/tmp/mxl-build/build/vcpkg_installed/x64-linux" \
    && cmake --build /build \
    && ctest --test-dir /build --output-on-failure \
    && cmake --install /build \
    && test -x /opt/mxl-gpu/bin/mxl-gpu-agent

FROM debian:trixie-slim
ARG MXL_REF
COPY --from=build /opt/mxl/lib/ /opt/mxl/lib/
COPY --from=build /opt/mxl-gpu/ /opt/mxl-gpu/
RUN echo /opt/mxl/lib > /etc/ld.so.conf.d/mxl.conf && echo /opt/mxl-gpu/lib >> /etc/ld.so.conf.d/mxl.conf && ldconfig \
    && ! ldd /opt/mxl-gpu/bin/mxl-gpu-agent | grep "not found"
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    MXL_GPU_AGENT_ROOT=/Volumes/mxl \
    PATH=/opt/mxl-gpu/bin:$PATH
LABEL org.opencontainers.image.title="mxl-gpu-agent" \
      org.opencontainers.image.source="https://github.com/livemotionch/mxl-gpu" \
      org.opencontainers.image.licenses="MIT" \
      io.dmf.mxl.revision="${MXL_REF}"
USER 1000:1000
ENTRYPOINT ["/opt/mxl-gpu/bin/mxl-gpu-agent"]
