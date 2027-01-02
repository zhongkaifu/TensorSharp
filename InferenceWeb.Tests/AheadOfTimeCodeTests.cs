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
using System.Reflection;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using TensorSharp.Chat;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// TensorAgent's app on a Mac, an iPhone or an iPad has no compiler at run time. What the build's compiler leaves out runs in an interpreter there,
/// some three hundred times slower in a loop over values, and nothing but the clock shows it.
/// </summary>
public class AheadOfTimeCodeTests
{
    /// <summary>An operation named "Estimate" or "Native" gives what the processor it runs on gives, so the compiler that runs ahead of time does
    /// not compile it. (Vectors of 256 and 512 bits are of x64, where a compiler is there at run time.)</summary>
    [Fact]
    public void NoLibraryCallsAnOperationThatIsOnlyCompiledAtRunTime()
    {
        var libraries = new Dictionary<string, Assembly>(StringComparer.Ordinal);
        void Add(Assembly library)
        {
            if (!libraries.TryAdd(library.GetName().Name!, library)) return;
            foreach (AssemblyName name in library.GetReferencedAssemblies())
                if (name.Name!.StartsWith("TensorSharp", StringComparison.Ordinal)) Add(Assembly.Load(name));
        }
        Add(typeof(ChatGenerationPipeline).Assembly);
        Assert.True(libraries.ContainsKey("TensorSharp.Runtime") && libraries.ContainsKey("TensorSharp.Models") && libraries.ContainsKey("TensorSharp.Core"),
            string.Join(", ", libraries.Keys));

        var found = new List<string>();
        foreach ((string library, Assembly assembly) in libraries)
        {
            using var file = new PEReader(File.OpenRead(assembly.Location));
            MetadataReader metadata = file.GetMetadataReader();
            foreach (MemberReferenceHandle handle in metadata.MemberReferences)
            {
                MemberReference member = metadata.GetMemberReference(handle);
                string name = metadata.GetString(member.Name);
                if (!name.EndsWith("Estimate", StringComparison.Ordinal) && !name.EndsWith("Native", StringComparison.Ordinal)
                    || member.Parent.Kind != HandleKind.TypeReference) continue;
                TypeReference type = metadata.GetTypeReference((TypeReferenceHandle)member.Parent);
                string of = metadata.GetString(type.Name);
                if (metadata.GetString(type.Namespace).StartsWith("System", StringComparison.Ordinal) && of is not ("Vector256" or "Vector512"))
                    found.Add($"{library}: {of}.{name}");
            }
        }
        Assert.True(found.Count == 0, $"{string.Join("; ", found.Distinct())}: see TensorSharp.Runtime's Fused for what to use instead.");
    }
}
