/*!
 * \file multi_version_buffer_rewriter.h
 * \brief Producer-destination multi-versioning for PPU warp specialization.
 */
#ifndef TVM_TL_PPU_TRANSFORM_MULTI_VERSION_BUFFER_REWRITER_H_
#define TVM_TL_PPU_TRANSFORM_MULTI_VERSION_BUFFER_REWRITER_H_

#include <tvm/tirx/function.h>

namespace tvm {
namespace tl {
namespace ppu {

bool ApplyPPUWSMultiVersionBufferRewriter(tirx::PrimFunc *f);

} // namespace ppu
} // namespace tl
} // namespace tvm

#endif // TVM_TL_PPU_TRANSFORM_MULTI_VERSION_BUFFER_REWRITER_H_
