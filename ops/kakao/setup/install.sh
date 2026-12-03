#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# Installs the TrackMixGen native envs under $TMG_HOME (no GPU use: CUDA_VISIBLE_DEVICES is empty).
B="$TMG_HOME"
source $B/setup/env.sh ""
export CUDA_VISIBLE_DEVICES=""
L=$B/logs; mkdir -p $L $B/cache $B/tmp $B/src/robosuite $B/src/cpgen $B/bin $B/envs
R=$B/TrackMixGen
st() { echo "$(date '+%F %T') $*" >> $L/status.txt; }
run_stage() { local n=$1 rc; st "START $n"; ( set -euxo pipefail; "stage_$n" ) > $L/$n.log 2>&1; rc=$?; if [ $rc = 0 ]; then st "OK $n"; else st "FAIL $n (rc=$rc)"; fi; }
clone() { [ -d "$2/.git" ] || git clone -q "$1" "$2"; git -C "$2" checkout -q "$3"; }
UVP() { uv pip install --python "$@"; }

stage_tools() {
  [ -x $B/bin/uv ] || { /opt/conda/bin/python -m venv $B/tools/bootstrap && $B/tools/bootstrap/bin/pip install -q --no-cache-dir uv && cp $B/tools/bootstrap/bin/uv $B/tools/bootstrap/bin/uvx $B/bin/; }
  uv --version
  uv python install 3.10 3.11 3.12
}
stage_train() {
  local P=$B/envs/train/bin/python
  [ -x $P ] || uv venv --python 3.12 --seed $B/envs/train
  UVP $P -r $R/requirements/train-torch.txt
  UVP $P -r $R/requirements/train.txt
  UVP $P --no-deps -e $R
  uv pip freeze --python $P > $L/freeze_train.txt; uv pip check --python $P || true
}
stage_robosuite() {
  local P=$B/envs/robosuite/bin/python S=$B/src/robosuite
  [ -x $P ] || uv venv --python 3.10 --seed $B/envs/robosuite
  export CMAKE_POLICY_VERSION_MINIMUM=3.5
  grep -v -E '^(robomimic|mimicgen|robosuite_task_zoo) @' $R/requirements/robosuite.lock > $B/tmp/robosuite_pypi.txt
  UVP $P -r $B/tmp/robosuite_pypi.txt
  UVP $P -r $R/requirements/robosuite-torch.txt
  clone https://github.com/ARISE-Initiative/robomimic $S/robomimic d309eaecc18acf4152a830a895a6984b8ac71b05
  clone https://github.com/NVlabs/mimicgen $S/mimicgen 72bd767c255545f462e7ccfb2731f2e5d4c1d9bb
  clone https://github.com/ARISE-Initiative/robosuite-task-zoo $S/robosuite_task_zoo 74eab7f88214c21ca1ae8617c2b2f8d19718a9ed
  UVP $P --no-deps -e $S/robomimic -e $S/mimicgen -e $S/robosuite_task_zoo
  UVP $P --no-deps -e $R
  egl_stub $P
  uv pip freeze --python $P > $L/freeze_robosuite.txt; uv pip check --python $P || true
}
egl_stub() {  # what the Makefile mounts over egl_probe/__init__.py when RENDER=egl
  local d=$($1 -c 'import egl_probe,os;print(os.path.dirname(egl_probe.__file__))')
  [ -f $d/__init__.py.orig ] || cp $d/__init__.py $d/__init__.py.orig
  cp $R/docker/egl_stub/egl_probe_init.py $d/__init__.py
}
stage_sysgl() {
  local M=/opt/conda/bin/mamba
  [ -d $SYSGL/conda-meta ] || $M create -y -p $SYSGL -c conda-forge --override-channels libglvnd libegl libgl libopengl libglx
  $M install -y -p $SYSGL -c conda-forge --override-channels mesalib || $M install -y -p $SYSGL -c conda-forge --override-channels libosmesa || true
  $M install -y -p $SYSGL -c conda-forge --override-channels "ffmpeg>=6,<8" || true
  ls $SYSGL/lib | grep -E -i "egl|osmesa|libGL|avcodec" || true
  ls $SYSGL/share/glvnd/egl_vendor.d 2>/dev/null || true
}
stage_cuda() {
  [ -d $CUDA128/conda-meta ] || /opt/conda/bin/mamba create -y -p $CUDA128 -c conda-forge --override-channels \
     "cuda-version=12.8" cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-cccl cuda-nvrtc-dev cuda-profiler-api cuda-nvtx-dev
  $CUDA128/bin/nvcc --version
}
stage_cpgen() {
  local P=$B/envs/cpgen/bin/python S=$B/src/cpgen
  [ -x $P ] || uv venv --python 3.10 --seed $B/envs/cpgen
  UVP $P 'pip<26' 'setuptools<70' wheel ninja 'setuptools_scm==6.4.2'
  UVP $P --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0 torchvision==0.22.0
  UVP $P numpy==1.26.4 mujoco==3.2.6 warp-lang==1.6.0
  clone https://github.com/ARISE-Initiative/robosuite $S/robosuite f687ae7c2f30a2e6e2dcfc31ed46504e91039417
  sed -i 's/mujoco[=><][^"'"'"']*/mujoco==3.2.6/' $S/robosuite/setup.py
  clone https://github.com/kevin-thankyou-lin/cpgen $S/cpgen 1e7c1fc4a467c7678c8542ca762e332d1757d8d5
  clone https://github.com/kevin-thankyou-lin/cpgen-envs $S/cpgen_envs c4eea73e
  clone https://github.com/NVlabs/mimicgen $S/mimicgen 72bd767c255545f462e7ccfb2731f2e5d4c1d9bb
  [ -d $S/curobo/.git ] || git clone -q -b v0.7.8 --depth 1 https://github.com/NVlabs/curobo $S/curobo
  clone https://github.com/ARISE-Initiative/robosuite-task-zoo $S/robosuite_task_zoo 74eab7f88214c21ca1ae8617c2b2f8d19718a9ed
  UVP $P -e $S/robosuite
  UVP $P 'gym==0.25.2' gymnasium mink tyro lxml trimesh usd-core xmltodict psutil h5py \
     'robomimic @ git+https://github.com/ARISE-Initiative/robomimic@v0.4.0' egl_probe
  PYTORCH3D_NO_EXTENSION=1 MAX_JOBS=16 UVP $P --no-build-isolation 'git+https://github.com/facebookresearch/pytorch3d.git@v0.7.7'
  UVP $P --no-deps -e $S/mimicgen -e $S/cpgen -e $S/cpgen_envs
  # the cuda stage runs in parallel: wait for its nvcc
  for i in $(seq 120); do [ -x $CUDA128/bin/nvcc ] && grep -q "OK cuda" $L/status.txt && break; sleep 30; done
  export CUDA_HOME=$CUDA128 PATH=$CUDA128/bin:$PATH
  export CPATH=$CUDA128/targets/x86_64-linux/include:$CUDA128/include${CPATH:+:$CPATH}
  export LIBRARY_PATH=$CUDA128/targets/x86_64-linux/lib:$CUDA128/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
  export TORCH_CUDA_ARCH_LIST="8.0;9.0;10.0;12.0" MAX_JOBS=16
  UVP $P --no-build-isolation -e $S/curobo
  UVP $P --no-deps -e $S/robosuite_task_zoo
  UVP $P openai wandb
  UVP $P --no-deps -e $R
  UVP $P 'hydra-core>=1.3,<1.4' 'omegaconf>=2.3,<2.4' pyyaml scipy msgpack websockets
  egl_stub $P
  uv pip freeze --python $P > $L/freeze_cpgen.txt; uv pip check --python $P || true
}
stage_openpi() {
  cd $B
  [ -d openpi/.git ] || git clone -q --recurse-submodules https://github.com/Physical-Intelligence/openpi openpi
  cd openpi; git log -1 --format='%H %cd' > $L/openpi_commit.txt
  GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive
  GIT_LFS_SKIP_SMUDGE=1 uv sync
  GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
  uv pip freeze > $L/freeze_openpi.txt
}

stage_cmake() {
  [ -x $B/tools/cmake/bin/cmake ] || { uv venv --python 3.12 $B/tools/cmake && uv pip install --python $B/tools/cmake/bin/python 'cmake<4'; }
  ln -sf $B/tools/cmake/bin/cmake $B/bin/cmake; cmake --version
}
if [ $# -gt 0 ]; then for s in "$@"; do run_stage $s; done; exit 0; fi
run_stage tools
[ -x $B/bin/uv ] || exit 1
run_stage train &
run_stage robosuite &
run_stage sysgl &
run_stage cuda &
run_stage cpgen &
run_stage openpi &
wait
st "ALLDONE"
