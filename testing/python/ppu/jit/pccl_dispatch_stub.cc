#include <hggc.h>
#include <hggc_runtime_api.h>
#include <pccl_device/kernel_dispatch.h>

#include <cstdio>

extern "C" pcclResult_t pcclxKernelSetDispatchConfigByHandle(
    HGfunction func, const pcclxKernelDispatchConfig_t *config) {
  if (!func || !config || config->size != sizeof(*config)) {
    return pcclInvalidArgument;
  }
  std::fprintf(stderr, "PCCL_DISPATCH %d %d %d\n", config->d2dDispPingPongEn,
               config->oneBatchPerCe, config->tbPerCu);
  return pcclSuccess;
}
