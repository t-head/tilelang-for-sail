/*!
 * \file host_mapped.cc
 * \brief Runtime queries for explicit mapped host parameters on PPU.
 */

#include <hggc.h>
#include <hggc_runtime_api.h>

#include <tvm/ffi/error.h>
#include <tvm/ffi/reflection/registry.h>

namespace tvm::tl {

// Registration and lifetime belong to the caller, just as on CUDA. Query on
// every eager launch rather than caching addresses that can be unregistered.
TVM_FFI_STATIC_INIT_BLOCK() {
  ffi::reflection::GlobalDef()
      .def("tl.ppu.current_device",
           []() {
             int32_t device_id;
             hggcError_t result = hggcGetDevice(&device_id);
             TVM_FFI_ICHECK_EQ(result, hggcSuccess)
                 << "Cannot determine the current PPU device: "
                 << hggcGetErrorString(result);
             return device_id;
           })
      .def("tl.ppu.get_host_mapped_pointer", [](void *host_ptr) -> void * {
        // Empty buffers have no storage to map.
        if (host_ptr == nullptr) {
          return nullptr;
        }
        unsigned int flags;
        HGresult result = hgMemHostGetFlags(&flags, host_ptr);
        if (result != HGGC_SUCCESS) {
          TVM_FFI_THROW(ValueError)
              << "Host-mapped buffer requires hggc-registered pinned host "
                 "memory; ordinary pageable CPU memory is not supported "
                 "(hgMemHostGetFlags error "
              << result << ")";
        }
        HGdeviceptr device_ptr;
        result = hgMemHostGetDevicePointer(&device_ptr, host_ptr, 0);
        if (result != HGGC_SUCCESS) {
          TVM_FFI_THROW(ValueError)
              << "Host-mapped buffer is not accessible from the current PPU "
                 "context (hgMemHostGetDevicePointer error "
              << result << ")";
        }
        return reinterpret_cast<void *>(device_ptr);
      });
}

} // namespace tvm::tl
