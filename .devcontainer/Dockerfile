# --- Stage 1: Builder ---
FROM nvcr.io/nvidia/pytorch:25.02-py3 AS builder

ARG DEBIAN_FRONTEND=noninteractive
ARG TZ=Etc/UTC

ENV MAX_JOBS=16
ENV TORCH_NVCC_FLAGS="-Xfatbin -compress-all"

SHELL ["/bin/bash", "-lc"]

# Install build dependencies
RUN apt-get update \
	&& apt-get install -y --no-install-recommends \
		git \
		cmake \
		wget \
		build-essential \
		ninja-build \
		libopenblas-dev \
	&& rm -rf /var/lib/apt/lists/*

# Install MinkowskiEngine for CUDA 12.8
# ARG CUDA_SM_LIST="6.0 6.1 6.2 7.0 7.2 7.5 8.0 8.6 8.9 9.0 12.0"
ARG CUDA_SM_LIST="6.1 12.0"
ENV CMAKE_CUDA_ARCHITECTURES=${CUDA_SM_LIST} \
	TORCH_CUDA_ARCH_LIST=${CUDA_SM_LIST}

RUN git clone https://github.com/CiSong10/MinkowskiEngine.git \
    && cd MinkowskiEngine \
    && git checkout cuda12-installation \
	# Apply the fix for error: Compilation: compiler finds both std::to_address and cuda::std::to_address (https://github.com/NVIDIA/MinkowskiEngine/issues/596)
	&& sed -i 's/\bauto __raw = __to_address(__r.get());/auto __raw = std::__to_address(__r.get());/' /usr/include/c++/13/bits/shared_ptr_base.h \
	&& python setup.py install --force_cuda --blas=openblas

# Install Pytorch3d
RUN git clone https://github.com/facebookresearch/pytorch3d.git \
	&& cd pytorch3d \
	&& python setup.py install

# Install FoAR dependencies
RUN pip install open3d tqdm easydict einops diffusers rosbags

# --- Stage 2: Runtime ---
FROM nvcr.io/nvidia/pytorch:25.02-py3 AS runtime

ENV OMP_NUM_THREADS=16

# Copy installed packages from builder
COPY --from=builder /usr/local /usr/local
COPY --from=builder /root/.cache /root/.cache

RUN apt-get update \
	&& apt-get install -y --no-install-recommends \
		sudo \
		libx11-6 \
		libgl1 \
	&& rm -rf /var/lib/apt/lists/*

# Rename existing user 'ubuntu' to 'otokatli'
ARG NEW_USER=otokatli
RUN usermod -l ${NEW_USER} ubuntu \
 && usermod -d /home/${NEW_USER} -m ${NEW_USER} \
 && echo "${NEW_USER} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${NEW_USER} \
 && chmod 0440 /etc/sudoers.d/${NEW_USER}

# Switch to non-root user
USER ${NEW_USER}
WORKDIR /home/${NEW_USER}/workspace

# Restore normal shell prompt
RUN echo 'export PS1="\u@\h:\w\$ "' >> /home/${NEW_USER}/.bashrc \
    && echo "export PROMPT_COMMAND=''" >> /home/${NEW_USER}/.bashrc \
	&& echo 'export PS1="\[\e[38;5;39m\]\u\[\e[38;5;45m\]@\[\e[38;5;51m\]\h \[\e[38;5;195m\]\w \[\033[0m\]$ "' >> /home/${NEW_USER}/.bashrc \
	&& sed -i 's/#force_color_prompt=yes/force_color_prompt=yes/' /home/${NEW_USER}/.bashrc \
	&& echo 'alias ls="ls --color=auto"' >> /home/${NEW_USER}/.bashrc

CMD ["/bin/bash"]
