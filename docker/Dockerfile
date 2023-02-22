# FROM ubuntu:18.04
FROM nvidia/cuda:11.3.0-cudnn8-devel-ubuntu20.04
# FROM nvidia/cuda:11.3.1-cudnn8-devel-ubuntu18.04
# FROM nvidia/cuda:10.2-cudnn8-devel-ubuntu18.04

RUN apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/3bf863cc.pub
RUN apt-get update 


RUN apt-get install -y \
    curl \
    ca-certificates \
    vim \
    sudo \
    git \
    bzip2 \
    libx11-6 \
    wget \
    zip tar unzip \
 && rm -rf /var/lib/apt/lists/*

RUN apt-get update
RUN apt-get install -y gcc
RUN apt-get install -y tmux
RUN apt-get install -y make
RUN apt-get install -y --reinstall build-essential
RUN apt-get install -y libboost-dev

ENV DEBIAN_FRONTEND noninteractive
RUN apt-get update -y && \
    apt-get install -y build-essential libfuse-dev libcurl4-openssl-dev libxml2-dev pkg-config libssl-dev mime-support automake libtool 
RUN apt-get install lsb-release -y

RUN apt-get update
RUN apt-get install ffmpeg libsm6 libxext6  -y
# RUN apt install libopenblas-dev -y

# Create a working directory.
RUN mkdir /app
WORKDIR /app

# Create a non-root user and switch to it.
RUN adduser --disabled-password --gecos '' --shell /bin/bash user \
 && chown -R user:user /app
RUN echo "user ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/90-user
USER user

# All users can use /home/user as their home directory.
ENV HOME=/home/user
RUN chmod 777 /home/user

# install Miniconda
RUN curl -so ~/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
 && chmod +x ~/miniconda.sh \
 && ~/miniconda.sh -b -p ~/miniconda \
 && rm ~/miniconda.sh
ENV PATH=/home/user/miniconda/bin:$PATH
ENV CONDA_AUTO_UPDATE_CONDA=false

# Create a Python 3.9 environment.
RUN /home/user/miniconda/bin/conda install conda-build
RUN /home/user/miniconda/bin/conda create -y --name cardiac_motion python=3.9
RUN /home/user/miniconda/bin/conda clean -ya

ENV CONDA_DEFAULT_ENV=cardiac_motion
ENV CONDA_PREFIX=/home/user/miniconda/envs/$CONDA_DEFAULT_ENV
ENV PATH=$CONDA_PREFIX/bin:$PATH


ENV TORCH=1.12
ENV CUDA=cu113
RUN conda install -c anaconda libopenblas
RUN conda install numpy=1.23.5 -c conda-forge
RUN conda install pytorch=${TORCH} torchvision torchaudio cudatoolkit=11.3 -c pytorch
RUN conda install tqdm -c conda-forge
RUN conda install jupyter -c anaconda
RUN conda install pytorch-lightning -c conda-forge
RUN conda install mlflow==2.1.1 -c conda-forge
RUN pip install pyg-lib torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-1.12.0+${CUDA}.html
RUN pip install torch-geometric
RUN pip install easydict
# RUN conda install pyg -c pyg -c conda-forge

RUN pip install torch-cluster -f https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html
RUN pip install torch-spline-conv -f https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html
# Install vtk and others
RUN pip install vtk meshio vedo trimesh pyvista icosphere 
RUN pip install surgeon_pytorch

# Install psbody-mesh
WORKDIR /home/user
RUN git clone https://github.com/MPI-IS/mesh.git
WORKDIR mesh
RUN make all

RUN pip install nvgpu

RUN pip install -U numpy==1.23.5
RUN pip install pyDeprecate==0.3.1
RUN pip install setuptools==59.5.0

WORKDIR $HOME
