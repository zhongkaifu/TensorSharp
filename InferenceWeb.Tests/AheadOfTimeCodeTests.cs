// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// TensorAgent's app on a Mac, an iPhone or an iPad has no compiler at run time. What the build's compiler leaves out runs in an interpreter there,
/// some three hundred times slower in a loop over values, and nothing but the clock shows it. (TensorAgent's tests have this one too, for its library.)
/// </summary>
public class AheadOfTimeCodeTests
{
    /// <summary>An operation named "Estimate" or "Native" gives what the processor it runs on gives, so the compiler that runs ahead of time does
    /// not compile it. (Vectors of 256 and 512 bits are of x64, where a compiler is there at run time.)</summary>
    [Fact]
    public void NoLibraryCallsAnOperationThatIsOnlyCompiledAtRunTime()
    {
        string[] libraries = Directory.EnumerateFiles(AppContext.BaseDirectory, "Tensor*.dll")
            .Where(file => !Path.GetFileNameWithoutExtension(file).EndsWith("Tests", StringComparison.Ordinal)).ToArray();
        foreach (string needed in new[] { "TensorSharp.Core", "TensorSharp.Runtime", "TensorSharp.Models", "TensorSharp.Chat" })
            Assert.Contains(libraries, file => Path.GetFileNameWithoutExtension(file) == needed);

        var found = new List<string>();
        foreach (string library in libraries)
        {
            using var file = new PEReader(File.OpenRead(library));
            MetadataReader metadata = file.GetMetadataReader();
            foreach (MemberReferenceHandle handle in metadata.MemberReferences)
            {
                MemberReference member = metadata.GetMemberReference(handle);
                string name = metadata.GetString(member.Name);
                if (!name.EndsWith("Estimate", StringComparison.Ordinal) && !name.EndsWith("Native", StringComparison.Ordinal)
                    || NameOf(metadata, member.Parent) is not { } type) continue;
                if (type.StartsWith("System.", StringComparison.Ordinal) && !type.Contains(".Vector256", StringComparison.Ordinal)
                    && !type.Contains(".Vector512", StringComparison.Ordinal))
                    found.Add($"{Path.GetFileNameWithoutExtension(library)}: {type}.{name}");
            }
        }
        Assert.True(found.Count == 0, $"{string.Join("; ", found.Distinct())}: see TensorSharp.Runtime's Fused for what to use instead.");
    }

    /// <summary>A type of another library with its namespace: also one within another (AdvSimd.Arm64), and the one behind a generic type of certain
    /// arguments, as an operation of any kind of number has it (INumberBase).</summary>
    private static string? NameOf(MetadataReader metadata, EntityHandle parent)
    {
        if (parent.Kind == HandleKind.TypeSpecification)
        {
            BlobReader signature = metadata.GetBlobReader(metadata.GetTypeSpecification((TypeSpecificationHandle)parent).Signature);
            if (signature.ReadSignatureTypeCode() != SignatureTypeCode.GenericTypeInstance) return null;
            signature.ReadCompressedInteger();   // (a class or a value)
            parent = signature.ReadTypeHandle();
        }
        if (parent.Kind != HandleKind.TypeReference) return null;
        TypeReference type = metadata.GetTypeReference((TypeReferenceHandle)parent);
        string name = metadata.GetString(type.Name);
        return type.ResolutionScope.Kind == HandleKind.TypeReference ? $"{NameOf(metadata, type.ResolutionScope)}.{name}" : $"{metadata.GetString(type.Namespace)}.{name}";
    }
}
