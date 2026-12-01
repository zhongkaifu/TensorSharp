// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System.IO;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// The byte size of a model file whose path may be a symbolic link. On macOS and Linux
    /// <see cref="FileInfo.Length"/> describes the link itself, a hundred bytes or so. Models are
    /// often reached through links: a Hugging Face snapshot links its blobs, TensorAgent's cache
    /// links a verified companion, and a models folder can be a folder of links. Through a link a
    /// 66 GB checkpoint looked empty to every decision taken by size. The MoE routing profile's
    /// identity missed the profile recorded for the same files, so a Qwen 3.8 Flash Next load
    /// fell back to window-only expert slots (decode -14 %, a 3K-token prefill 1.5x slower on an
    /// M5 Pro). The memory planners and the shard mapping's range checks were wrong the same way.
    /// </summary>
    public static class ModelFileLength
    {
        /// <summary>The size of the file <paramref name="path"/> finally resolves to. Throws as
        /// <see cref="FileInfo.Length"/> does: <see cref="FileNotFoundException"/> for a missing file
        /// or a dangling link.</summary>
        public static long Of(string path)
        {
            var info = new FileInfo(path);
            if (info.LinkTarget != null && info.ResolveLinkTarget(returnFinalTarget: true) is FileInfo target)
                return target.Length;
            return info.Length;
        }
    }
}
