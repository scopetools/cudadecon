#ifndef CAMCOR_CONTEXT_H
#define CAMCOR_CONTEXT_H

#include <GPUBuffer.h>

// GPU state for the sCMOS "residual pixel" camera correction (camcor).
//
// Created by camcor_interface_init() and reused by every camcor_interface()
// call with the same dimensions. All device memory is owned by the GPUBuffers
// and released when the context is destroyed.
struct CamcorContext {
  unsigned nx, ny, nz;
  GPUBuffer camparam;  // 3 planes of nx*ny floats: a, b, offset
  GPUBuffer raw;       // nx*ny*nz unsigned short input
  GPUBuffer result;    // nx*ny*nz unsigned short output

  // h_camparam: host array of 3 * nx * ny floats (planes a, b, offset).
  CamcorContext(unsigned nx, unsigned ny, unsigned nz, const float *h_camparam);

  CamcorContext(const CamcorContext &) = delete;
  CamcorContext &operator=(const CamcorContext &) = delete;
};

#endif  // CAMCOR_CONTEXT_H
