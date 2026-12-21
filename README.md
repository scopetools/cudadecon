# cudaDecon

[![DOI](https://zenodo.org/badge/172128164.svg)](https://zenodo.org/badge/latestdoi/172128164)
[![Conda](https://img.shields.io/conda/v/conda-forge/cudadecon)](https://github.com/conda-forge/cudadecon-feedstock)
![Conda Platform](https://img.shields.io/conda/pn/conda-forge/cudadecon)

GPU-accelerated 3D image deconvolution & affine transforms using CUDA.

Python bindings are also available at [pycudadecon](https://github.com/tlambert03/pycudadecon)

## Install

Precompiled binaries available for linux and windows at conda-forge
(see GPU driver requirements [below](#gpu-requirements))

```sh
# install just the executable binary and shared libraries from this repo
conda install -c conda-forge cudadecon

# install binary, libraries, and python bindings
conda install -c conda-forge pycudadecon
```

### GPU requirements

This software requires a CUDA-compatible NVIDIA GPU.

The libraries available on conda-forge have been compiled against different
versions of the CUDA toolkit.  The required CUDA libraries are bundled in the
conda distributions so you don't need to install the CUDA toolkit separately.

If desired, you may specify `cuda-version` as follows:

```sh
conda install -c conda-forge cudadecon cuda-version=<12 or 13>
```

**Older GPUs (Maxwell, Pascal, Volta):** CUDA 13 dropped support for GPUs with
compute capability below 7.5 (e.g. GTX 10xx, Quadro P-series, Tesla V100), so
the CUDA 13 builds won't run on them ("no kernel image is available"). Recent
drivers report CUDA 13 support even on these GPUs, so conda may pick the CUDA 13
build anyway. If you have one of these GPUs, install the CUDA 12 build:

```sh
conda install -c conda-forge cudadecon cuda-version=12
```

You should also ensure that you have the
[minimum required driver version](https://docs.nvidia.com/deploy/cuda-compatibility/index.html#cuda-11-and-later-defaults-to-minor-version-compatibility)
installed for the CUDA version you are using.

## Usage

```sh
# check that GPU is discovered
cudaDecon -Q

# Basic Usage
# 1. create an OTF from a PSF with "radialft"
radialft /path/to/psf.tif /path/to/otf_output.tif --nocleanup --fixorigin 10

# 2. run decon on a folder of tiffs:
# 'filename_pattern' is a string that must appear in the filename to be processed
cudaDecon $OPTIONS /folder/of/images filename_pattern /path/to/otf_output.tif

# see manual for all of the available arguments
cudaDecon --help
```

-----------------------

## Local build instructions

If you simply wish to use this package, it is best to install the precompiled binaries from conda as [described above](#install)

The easiest way to build from source is with [pixi](https://pixi.sh), which
installs the same conda-forge toolchain (compilers, CUDA, boost, libtiff, fftw)
that the [conda-forge feedstock](https://github.com/conda-forge/cudadecon-feedstock)
uses. You don't need a GPU to compile, only to run. On Windows you also need
[Visual Studio 2022](https://visualstudio.microsoft.com/downloads) (or its
Build Tools) with the C++ workload.

```sh
pixi run build             # CUDA 13 (default environment)
pixi run -e cuda12 build   # CUDA 12.9
pixi run build 86          # only compile for one GPU architecture (much faster)

pixi run cudaDecon --help  # the build is installed into the pixi environment
pixi shell                 # or open a shell with it on PATH
```

`pixi run check-exports` (linux) checks that `libcudaDecon` and
`libradialft` still export every C function that the python wrappers use.

### Without pixi

Create a conda environment with the build dependencies, then use cmake directly:

```sh
conda create -n build -c conda-forge cxx-compiler cuda-nvcc cuda-cudart-dev libcufft-dev \
    libboost-devel libtiff fftw "cmake>=3.23" ninja
conda activate build
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The binaries are written to `build/<platform>-<compiler>-release`.
`CMAKE_CUDA_ARCHITECTURES` defaults to `all-major`; pass e.g.
`-DCMAKE_CUDA_ARCHITECTURES=86` to compile for one GPU only.

-----------------------

## Developer Notes

* GPU based resources have a `d_` prefix in their name such as : GPUBuffer &
  d_interpOTF

* transferConstants() is a function to send small data values from host to GPU
  device.

* The link between the function arguments of "transferConstants()" and the
  globals like : __constant__ unsigned const_nzotf; are found in RLgpuImpl.cu
  with calls like : cutilSafeCall(cudaMemcpyToSymbol(const_nzotf, &nzotf,
  sizeof(int)));

* This RL is based upon the built-in Matlab version : deconvlucy.m (see
  <http://ecco2.jpl.nasa.gov/opendap/hyrax/matlab/images/images/deconvlucy.m>)

* Cudadecon.exe `main()` function is in `src/linearDecon.cpp`

* If not enough memory is on the GPU, the program will use host PC's RAM.

* If you are processing on the GPU that drives the display, Windows will
terminate cudaDecon if an iteration takes too long.  Set the windows display
driver timeout to something larger (like 10 seconds instead of default 5
seconds) : see
<http://stackoverflow.com/questions/17186638/modifying-registry-to-increase-gpu-timeout-windows-7>
Running this command from an adminstrator command prompt should set the timeout
to 10 : `reg.exe ADD
"HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\GraphicsDrivers" /v
"TdrDelay" /t REG_DWORD /D "10" /f`

* Better yet, use a second GPU.  The GPU you wish to use for computation only
  should use the TCC driver (must be a Titan or Tesla or other GPU that supports
  TCC).  This card should be initialized after the display GPU, so put the
  compute card in a slot that is > display card.  The TCC driver is selected
  with NVIDIAsmi.exe -L from an administrator cmd window to show the GPUs, then
  NVIDIAsmi.exe -dm 1 -i 0 to set TCC on GPU 0.  Then use `set
  CUDA_VISIBLE_DEVICES` to pick the GPU the deconv code should execute on.
