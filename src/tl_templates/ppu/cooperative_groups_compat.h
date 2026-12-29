#pragma once

#include "api_builtin.h"
#include "rtc_std.h"

#if !TL_PPU_USE_LEGACY_SDK_API
#include <sail/cooperative_groups.h>
#else
#include <cooperative_groups.h>
namespace sail {
namespace cooperative_groups = ::cooperative_groups;
} // namespace sail
#endif
