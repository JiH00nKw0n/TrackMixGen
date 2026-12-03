export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# Source me: TrackMixGen native environments on the Kakao B200 servers (two nodes sharing one gpfs volume).
# Usage: source "$TMG_HOME/setup/env.sh" [train|robosuite|cpgen|openpi]
B="$TMG_HOME"
export TMG_NATIVE_ROOT=$B TMG_REPO=$B/TrackMixGen
export PATH=$B/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PREFIX_1 CONDA_SHLVL VIRTUAL_ENV PYTHONPATH PYTHONHOME
export UV_CACHE_DIR=$B/cache/uv UV_PYTHON_INSTALL_DIR=$B/python UV_PYTHON_PREFERENCE=only-managed UV_PYTHON_BIN_DIR=$B/bin
export PIP_CACHE_DIR=$B/cache/pip XDG_CACHE_HOME=$B/cache TMPDIR=$B/tmp CONDA_PKGS_DIRS=$B/cache/conda_pkgs
export HF_HOME=$B/cache/huggingface HF_HUB_DISABLE_TELEMETRY=1 TORCH_HOME=$B/cache/torch WANDB_DIR=$B/tmp WANDB_CACHE_DIR=$B/cache/wandb
export CUDA_CACHE_PATH=$B/cache/nv_compute CONDA_ENVS_DIRS=$B/envs UV_TOOL_DIR=$B/tools/uv UV_TOOL_BIN_DIR=$B/bin TRITON_CACHE_DIR=$B/cache/triton TORCH_EXTENSIONS_DIR=$B/cache/torch_extensions MPLCONFIGDIR=$B/cache/mpl
export GIT_TERMINAL_PROMPT=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export TMG_DATA_ROOT=${TMG_DATA_ROOT:-$B/tmg_data}
export SYSGL=$B/envs/sysgl CUDA128=$B/envs/cuda-12.8
# GL: libglvnd (libEGL.so.1, libOpenGL) and Mesa (OSMesa, llvmpipe) from conda-forge; NVIDIA EGL vendor from the host driver
_gl() {
  export LD_LIBRARY_PATH=$SYSGL/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export PYOPENGL_PLATFORM=${TMG_GL:-egl} MUJOCO_GL=${TMG_GL:-egl}
  if [ "${TMG_GL:-egl}" = egl ]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json TMG_RENDER=egl
    export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
  fi
}
case "${1:-}" in
  train)     source $B/envs/train/bin/activate; export TMG_IMAGE=native/train ;;
  robosuite) source $B/envs/robosuite/bin/activate; _gl; export TMG_IMAGE=native/robosuite TMG_MIMICGEN_SRC=$B/src/robosuite/mimicgen ;;
  cpgen)     source $B/envs/cpgen/bin/activate; _gl; export TMG_IMAGE=native/cpgen TMG_CPGEN_SRC=$B/src/cpgen/cpgen TMG_MIMICGEN_SRC=$B/src/cpgen/mimicgen
             export CUDA_HOME=$CUDA128 PYTORCH3D_NO_EXTENSION=1 ;;
  openpi)    cd $B/openpi && source .venv/bin/activate && cd - >/dev/null
             export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENPI_DATA_HOME=$B/cache/openpi ;;
  "") ;;
  *) echo "env.sh: unknown env $1" >&2 ;;
esac
export TMG_REVISION=1e1a248
