// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
namespace TensorSharp.GGML
{
    /// <summary>
    /// TensorSharp's tensor-API kernels for a decode or verify step on ggml_metal (tsg_metal_step.h): a few rows times quantized
    /// weights on the neural accelerators of an M5-class GPU, one pass over the weights for up to 16 rows. The graph builder uses
    /// them by itself; this is for tests and measurements.
    /// </summary>
    public static class GgmlMetalStepKernels
    {
        /// <summary>Products with dense Q8_0 matrices.</summary>
        public const int Dense = 1;

        /// <summary>Whole expert layers: the router, its picks, the routed experts of K-quants and a dense shared expert.</summary>
        public const int Experts = 2;

        /// <summary>Hyper-connection reads and writes whose weights are Q8_0.</summary>
        public const int HyperConnections = 4;

        /// <summary>The parts of a step the kernels take, a mask of the constants above; 0 none, -1 the default (all of them,
        /// or what TS_METAL_STEP_KERNELS says). A graph compiled before a change keeps the nodes it was built with.</summary>
        public static int Parts
        {
            get => GgmlNative.TSGgml_GetMetalStepKernels();
            set => GgmlNative.TSGgml_SetMetalStepKernels(value);
        }

        /// <summary>Whether they run on the initialized backend's GPU, whatever <see cref="Parts"/> says.</summary>
        public static bool Available => GgmlNative.TSGgml_MetalStepKernelsRun() != 0;

        /// <summary>The nodes they encoded since the process started.</summary>
        public static long Nodes => GgmlNative.TSGgml_MetalStepNodes();
    }
}
