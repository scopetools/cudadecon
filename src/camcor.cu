// Camera correction for the "residual pixel" artifact of sCMOS (Flash4)
// cameras: each pixel retains a fraction of the previous frame's signal.
// See LLSpy's camera calibration for how the a, b and offset parameters are
// measured.
//
// For every voxel:
//   out = voxel - offset - 0.9 * a * (1 - exp(-b * (previous - offset)))
// where "previous" is the same pixel in the previous plane (z - 1). The first
// plane uses the last plane as its previous plane, as cudaDecon <= 0.6.2 did
// (it read the data through a wrapping texture).

#include <GPUBuffer.h>

#include <stdexcept>
#include <string>

#include "camcor_context.h"

// Throw instead of exit(): this code runs inside libcudaDecon, usually loaded
// by Python, and the C interface turns exceptions into an error return value.
static void camcorCheck(cudaError_t err, const char *what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("camcor: ") + what + ": " +
                             cudaGetErrorString(err));
  }
}

CamcorContext::CamcorContext(unsigned nx, unsigned ny, unsigned nz,
                             const float *h_camparam)
    : nx(nx),
      ny(ny),
      nz(nz),
      camparam(size_t(3) * nx * ny * sizeof(float), 0, false),
      raw(size_t(nx) * ny * nz * sizeof(unsigned short), 0, false),
      result(size_t(nx) * ny * nz * sizeof(unsigned short), 0, false) {
  camcorCheck(cudaMemcpy(camparam.getPtr(), h_camparam, camparam.getSize(),
                         cudaMemcpyHostToDevice),
              "copying camparam to GPU");
}

__global__ void camcor_kernel(unsigned nx, unsigned ny, unsigned nz,
                              const float *__restrict__ camparam,
                              const unsigned short *__restrict__ data,
                              unsigned short *__restrict__ output) {
  unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
  unsigned z = blockIdx.z * blockDim.z + threadIdx.z;

  if (x >= nx || y >= ny || z >= nz) {
    return;
  }

  size_t nxy = size_t(nx) * ny;
  size_t ixy = size_t(y) * nx + x;
  unsigned zprev = (z == 0) ? nz - 1 : z - 1;

  float a = camparam[ixy];
  float b = camparam[nxy + ixy];
  float offset = camparam[2 * nxy + ixy];

  unsigned voxel = data[z * nxy + ixy];
  unsigned previousvoxel = data[zprev * nxy + ixy];

  float val = voxel - offset - 0.9f * a * (1 - expf(-b * (previousvoxel - offset)));
  // clamp to the uint16 range, truncating like a float -> integer cast
  output[z * nxy + ixy] = (unsigned short)fminf(fmaxf(val, 0.f), 65535.f);
}

__host__ void camcor_GPU(CamcorContext *ctx, GPUBuffer &inBuf, GPUBuffer &outBuf) {
  dim3 dimBlock(16, 16, 1);
  dim3 dimGrid((ctx->nx + dimBlock.x - 1) / dimBlock.x,
               (ctx->ny + dimBlock.y - 1) / dimBlock.y,
               (ctx->nz + dimBlock.z - 1) / dimBlock.z);

  camcor_kernel<<<dimGrid, dimBlock>>>(ctx->nx, ctx->ny, ctx->nz,
                                       (const float *)ctx->camparam.getPtr(),
                                       (const unsigned short *)inBuf.getPtr(),
                                       (unsigned short *)outBuf.getPtr());
  camcorCheck(cudaGetLastError(), "launching camcor_kernel");
}
