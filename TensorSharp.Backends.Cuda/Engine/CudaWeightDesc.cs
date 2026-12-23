// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The resident-weight record the CUDA expert and matmul kernels read.
using System;

namespace TensorSharp.Cuda
{
    /// <summary>A weight resident in a device arena: its address and the shape the matmul
    /// routing needs.</summary>
    internal struct DeviceWeight
    {
        public IntPtr Ptr;
        public int Type;
        public int Ne0;
        public int Ne1;
        public long RowBytes;
        /// <summary>A stacked expert weight whose experts do not all sit in one device block: a device
        /// table of one address per expert (a VRAM slot or pinned host memory the GPU reads over the
        /// bus). Zero means <see cref="Ptr"/> is the whole stack.</summary>
        public IntPtr Table;
    }
}
