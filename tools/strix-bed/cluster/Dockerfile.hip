# HIP compile bed for gfx1151 (Strix Halo): builds the ROCm backend, no GPU needed.
FROM rocm/dev-ubuntu-24.04:latest
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build git python3 \
        hipblas-dev rocblas-dev \
    && rm -rf /var/lib/apt/lists/*
