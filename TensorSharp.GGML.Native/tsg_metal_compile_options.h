// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once
#import <Metal/Metal.h>

// Keep the exact old setting for older Apple OSes and for kernels whose
// precision contract was validated with this switch rather than mathMode.
static inline void tsg_disable_legacy_metal_fast_math(MTLCompileOptions * options) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    options.fastMathEnabled = NO;
#pragma clang diagnostic pop
}
