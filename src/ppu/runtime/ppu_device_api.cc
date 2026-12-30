/*
 * PPU Device API — uses native HGGC runtime APIs (hggcMalloc, hggcFree, etc.)
 * Registered as "device_api.ppu" for kDLPPU.
 */
#include <hggc.h>
#include <hggc_runtime_api.h>

#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/device_api.h>
#include <tvm/runtime/logging.h>

#include <sstream>

namespace tvm {
namespace runtime {

#define HGGC_RT_CALL(func)                                                     \
  {                                                                            \
    hggcError_t e = (func);                                                    \
    TVM_FFI_ICHECK(e == hggcSuccess || e == hggcErrorHggcrtUnloading)          \
        << "HGGC: " << hggcGetErrorString(e);                                  \
  }

class PPUDeviceAPI final : public DeviceAPI {
public:
  void SetDevice(Device dev) final {
    HGGC_RT_CALL(hggcSetDevice(dev.device_id));
  }

  void GetAttr(Device dev, DeviceAttrKind kind, ffi::Any *rv) final {
    int value = 0;
    switch (kind) {
    case kExist: {
      int count;
      auto err = hggcGetDeviceCount(&count);
      value = (err == hggcSuccess && dev.device_id < count);
      break;
    }
    case kMaxThreadsPerBlock: {
      HGGC_RT_CALL(hggcDeviceGetAttribute(&value, hggcDevAttrMaxThreadsPerBlock,
                                          dev.device_id));
      break;
    }
    case kMaxSharedMemoryPerBlock: {
      struct hggcDeviceProp prop;
      HGGC_RT_CALL(hggcGetDeviceProperties(&prop, dev.device_id));
      value = static_cast<int>(prop.sharedMemPerBlock);
      break;
    }
    case kComputeVersion: {
      struct hggcDeviceProp prop;
      HGGC_RT_CALL(hggcGetDeviceProperties(&prop, dev.device_id));
      std::ostringstream os;
      os << prop.major << "." << prop.minor;
      *rv = os.str();
      return;
    }
    case kMaxRegistersPerBlock: {
      struct hggcDeviceProp prop;
      HGGC_RT_CALL(hggcGetDeviceProperties(&prop, dev.device_id));
      value = prop.regsPerBlock;
      break;
    }
    default:
      LOG(FATAL) << "Unknown attribute kind " << static_cast<int>(kind);
    }
    *rv = value;
  }

  void *AllocDataSpace(Device dev, size_t nbytes, size_t alignment,
                       DLDataType type_hint) final {
    SetDevice(dev);
    void *ptr = nullptr;
    HGGC_RT_CALL(hggcMalloc(&ptr, nbytes));
    return ptr;
  }

  void FreeDataSpace(Device dev, void *ptr) final {
    HGGC_RT_CALL(hggcFree(ptr));
  }

  void CopyDataFromTo(const void *from, size_t from_offset, void *to,
                      size_t to_offset, size_t size, Device dev_from,
                      Device dev_to, DLDataType type_hint,
                      TVMStreamHandle stream) final {
    int from_dev = static_cast<int>(dev_from.device_type);
    int to_dev = static_cast<int>(dev_to.device_type);

    hggcMemcpyKind kind;
    if (from_dev == kDLCPU && to_dev == kDLCPU) {
      kind = hggcMemcpyHostToHost;
    } else if (from_dev == kDLCPU && to_dev == kDLPPU) {
      kind = hggcMemcpyHostToDevice;
    } else if (from_dev == kDLPPU && to_dev == kDLCPU) {
      kind = hggcMemcpyDeviceToHost;
    } else if (from_dev == kDLPPU && to_dev == kDLPPU) {
      kind = hggcMemcpyDeviceToDevice;
    } else {
      LOG(FATAL) << "Unsupported copy from " << from_dev << " to " << to_dev;
    }

    auto hstream = static_cast<hggcStream_t>(stream);
    const char *from_ptr = static_cast<const char *>(from) + from_offset;
    char *to_ptr = static_cast<char *>(to) + to_offset;

    if (hstream != nullptr) {
      HGGC_RT_CALL(hggcMemcpyAsync(to_ptr, from_ptr, size, kind, hstream));
    } else {
      HGGC_RT_CALL(hggcMemcpy(to_ptr, from_ptr, size, kind));
    }
  }

  // Torch owns streams. Use the raw handles shared with TVM-FFI, including
  // nullptr for the default stream, and inherit DeviceAPI's stream context.
  void StreamSync(Device dev, TVMStreamHandle stream) final {
    SetDevice(dev);
    HGGC_RT_CALL(hggcStreamSynchronize(static_cast<hggcStream_t>(stream)));
  }

  static PPUDeviceAPI *Global() {
    static PPUDeviceAPI *inst = new PPUDeviceAPI();
    return inst;
  }
};

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def_packed("device_api.ppu",
                               [](ffi::PackedArgs args, ffi::Any *rv) {
                                 DeviceAPI *ptr = PPUDeviceAPI::Global();
                                 *rv = static_cast<void *>(ptr);
                               });
}

} // namespace runtime
} // namespace tvm
