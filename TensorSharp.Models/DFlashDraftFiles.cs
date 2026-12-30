// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.Models
{
    /// <summary>Recognizes DFlash/DFlash2/DSpine drafter files among <c>--draft-model</c> paths.</summary>
    internal static class DFlashDraftFiles
    {
        /// <summary>
        /// <paramref name="path"/> when it names a DFlash drafter, a GGUF (general.architecture = dflash) or a trainer's safetensors file
        /// (<see cref="DFlashSafetensorsDraft"/>), else null: the same flag also names an MTP-only file for other architectures, so what the
        /// file declares decides, not the extension.
        /// </summary>
        internal static string Resolve(string path)
        {
            if (string.IsNullOrWhiteSpace(path) || !System.IO.File.Exists(path))
                return null;
            if (DFlashSafetensorsDraft.IsSafetensors(path))
                return DFlashSafetensorsDraft.Names(path) ? path : null;
            try
            {
                using var probe = new GgufFile(path);
                string arch = probe.GetString("general.architecture") ?? string.Empty;
                return string.Equals(arch, DFlashConfig.ArchName, StringComparison.Ordinal) ? path : null;
            }
            catch
            {
                // A file we cannot open is not a drafter; the loader says so if the operator really meant it.
                return null;
            }
        }

        /// <summary>The drafter at <paramref name="path"/> as a GGUF (<see cref="DFlashSafetensorsDraft"/> for a safetensors file).</summary>
        internal static GgufFile Open(string path) => DFlashSafetensorsDraft.IsSafetensors(path) ? DFlashSafetensorsDraft.Open(path) : new GgufFile(path);
    }
}
