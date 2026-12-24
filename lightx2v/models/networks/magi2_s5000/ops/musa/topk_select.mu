// topk_select.cuh on S5000.
#include <tvm/ffi/extra/musa/device_guard.h>

#include "op_utils.hpp"

using DeviceGuard = tvm::ffi::MUSADeviceGuard;
#define CHECK_KERNEL_LAUNCH() MATE_CHECK_MUSA_KERNEL_LAUNCH()

#include "../common/topk_select.cuh"
