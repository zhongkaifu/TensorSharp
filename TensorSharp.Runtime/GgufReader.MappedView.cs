// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.IO;

namespace TensorSharp.Runtime;

public partial class GgufFile
{
    private GgufFile(string path, FileStream stream)
    {
        _path = path;
        _stream = stream;
    }

    /// <summary>Expose tensors in the decoder's canonical layout from physical file ranges.
    /// A format adapter supplies names, metadata and absolute payload offsets.</summary>
    internal static GgufFile OpenMappedView(IReadOnlyDictionary<string, object> metadata,
        IEnumerable<(string Path, GgufTensorInfo Tensor)> tensors)
    {
        GgufFile? model = null;
        var files = new Dictionary<string, GgufFile>(StringComparer.Ordinal);
        try
        {
            foreach (var (path, tensor) in tensors)
            {
                if (!files.TryGetValue(path, out var file))
                {
                    file = new GgufFile(path, File.OpenRead(path));
                    if (model == null) model = file;
                    else model._shards.Add(file);
                    files.Add(path, file);
                }
                file.CheckedTensorByteCount(tensor);
                model!.Tensors.Add(tensor.Name, tensor);
                if (!ReferenceEquals(model, file)) model._tensorOwner.Add(tensor.Name, file);
            }
            if (model == null) throw new InvalidDataException("The model contains no tensor data.");
            foreach (var (key, value) in metadata) model.Metadata.Add(key, value);
            return model;
        }
        catch
        {
            model?.Dispose();
            throw;
        }
    }
}
