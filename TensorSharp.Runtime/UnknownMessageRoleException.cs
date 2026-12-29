// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.Runtime
{
    /// <summary>A message has a role that the model's chat format has no place for: an error of the caller's, which the server answers with
    /// HTTP 400 and this message, not a fault of the server's.</summary>
    public sealed class UnknownMessageRoleException(string message) : ArgumentException(message);
}
