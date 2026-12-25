// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// glm-dsa tensor parallelism on the managed per-op path: not available (the native executor runs --tp).
using System;

namespace TensorSharp.Models
{
    public partial class GlmDsaModel
    {
        private void ShardGlmDsaWeightsForTP()
        {
            throw new NotSupportedException(
                "glm-dsa tensor parallelism is not enabled in this build yet; run without --tp.");
        }
    }
}
