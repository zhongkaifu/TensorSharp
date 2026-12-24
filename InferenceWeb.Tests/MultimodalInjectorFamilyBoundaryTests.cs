// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Reflection;
using System.Reflection.Emit;
using System.Text;
using System.Text.RegularExpressions;

using TensorSharp.Models.Architecture;
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

/// <summary>
/// The multimodal injector knows no family (design D09).
///
/// <para><see cref="ModelMultimodalInjector"/> keeps the machinery every architecture shares - the embedding caches, the
/// per-request spans and M-RoPE tables, prefix clamping, trimming, slicing, queueing, the request lifecycle - and each
/// family's prompt format lives with the family, as its <see cref="IMultimodalPromptExpander"/>, which reaches that
/// machinery only through <see cref="IMultimodalPromptContext"/>. It used to own a <c>Process&lt;Family&gt;History</c>
/// method and a <c>GetOrCreate&lt;Family&gt;...Embedding</c> helper per family, so every new multimodal model edited the
/// central class. These tests keep a family from being wired into it again: by what the compiled class names (its
/// fields, signatures, nested types and every method body, closures included), and by what its source names.</para>
/// </summary>
public class MultimodalInjectorFamilyBoundaryTests
{
    private const BindingFlags Everything = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public
                                            | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

    private static readonly Type Injector = typeof(ModelMultimodalInjector);

    /// <summary>The assemblies families live in (and the shared runtime they share with the hosts); the core tensor
    /// library and the BCL hold none.</summary>
    private static readonly Assembly[] Governed = { typeof(ModelBase).Assembly, typeof(ChatMessage).Assembly };

    /// <summary>
    /// Every type from <see cref="Governed"/> the injector may name: the model it is built for, the capability seam it
    /// calls through, the context it hands to an expander, and the runtime's chat, media-identity and start-up timeline
    /// types. A family type is none of these, whatever its namespace (most families share <c>TensorSharp.Models</c> with
    /// the injector).
    /// </summary>
    private static readonly HashSet<Type> GenericSeam = new()
    {
        typeof(ModelBase),
        typeof(ModelUnloadedException),
        typeof(MediaRoomRequest),      // the device room every family's encoders ask the model for
        typeof(DeviceMemoryFailure),
        typeof(IVisionCapableModel),
        typeof(IAudioCapableModel),
        typeof(IAudioEncoderLoader),
        typeof(IMRoPEPositionSink),
        typeof(TensorSharp.Models.Audio.ISpeechOutputLoader),
        typeof(IMultimodalPromptExpander),
        typeof(IMultimodalPromptContext),
        typeof(IMediaEmbedding),
        typeof(EncodedMedia),
        typeof(MediaCacheKind),
        typeof(MediaPairSource),
        typeof(MediaPrompt),
        typeof(IMultimodalInjector),
        typeof(ChatMessage),
        typeof(PromptMediaSpan),
        typeof(MediaContentId),
        typeof(StartupTimeline),
    };

    [Fact]
    public void TheInjector_NamesOnlyTheGenericSeam()
    {
        var offending = new SortedDictionary<string, SortedSet<string>>(StringComparer.Ordinal);
        foreach (var (type, site) in ReferencedTypes())
        {
            Type outer = Outermost(type);
            if (!Governed.Contains(outer.Assembly) || outer == Injector || GenericSeam.Contains(outer)
                || outer.Name.StartsWith('<'))   // <PrivateImplementationDetails> and the like
                continue;
            if (!offending.TryGetValue(outer.FullName!, out var sites))
                offending[outer.FullName!] = sites = new SortedSet<string>(StringComparer.Ordinal);
            sites.Add(site);
        }

        Assert.True(offending.Count == 0,
            "ModelMultimodalInjector names types outside the generic multimodal seam:\n" +
            string.Join("\n", offending.Select(o => $"  {o.Key}  (in {string.Join(", ", o.Value.Take(4))})")) +
            "\nA family's prompt expansion belongs in the family's IMultimodalPromptExpander, against " +
            "IMultimodalPromptContext. If the type is genuinely shared machinery, add it to GenericSeam here.");
    }

    [Fact]
    public void TheGenericSeam_HoldsNoFamilyType()
    {
        HashSet<string> family = FamilyTypeNames();
        Assert.NotEmpty(family);
        Assert.Contains("Gemma4VisionTower", family);   // the scan sees the family folders at all
        Assert.Contains("QwenVLVisionTower", family);
        Assert.DoesNotContain("ModelMultimodalInjector", family);

        foreach (Type type in GenericSeam)
        {
            Assert.False(family.Contains(type.Name), $"{type.FullName} is declared in a family folder.");
            Assert.False(type != typeof(ModelBase) && typeof(ModelBase).IsAssignableFrom(type), $"{type.FullName} is a model.");
            Assert.False(typeof(IMultimodalPromptExpander).IsAssignableFrom(type) && type.IsClass,
                $"{type.FullName} is a family's prompt expansion.");
        }
    }

    [Fact]
    public void TheInjectorSource_NamesNoTypeDeclaredInAFamilyFolder()
    {
        string root = LoraHostFixtures.RepoRoot();
        string models = Path.Combine(root, "TensorSharp.Models");
        var declaring = SourceFiles(models)
            .Where(f => Regex.IsMatch(Lex(File.ReadAllText(f)).Code, @"\bclass\s+ModelMultimodalInjector\b"))
            .Select(f => Path.GetRelativePath(root, f).Replace('\\', '/'))
            .ToList();
        // One file: a family partial (the class used to have ModelMultimodalInjector.Lfm3.cs) is how a family gets in.
        Assert.Equal(new[] { "TensorSharp.Models/ModelMultimodalInjector.cs" }, declaring);

        HashSet<string> family = FamilyTypeNames();
        string code = Lex(File.ReadAllText(Path.Combine(root, declaring[0]))).Code;
        var named = Regex.Matches(code, @"\b[A-Za-z_][A-Za-z0-9_]*\b")
            .Select(m => m.Value)
            .Where(family.Contains)
            .Distinct()
            .OrderBy(n => n, StringComparer.Ordinal)
            .ToList();
        Assert.True(named.Count == 0,
            $"ModelMultimodalInjector.cs names types declared under TensorSharp.Models/Models/: {string.Join(", ", named)}. " +
            "Move that code into the family's IMultimodalPromptExpander.");
    }

    [Fact]
    public void TheExpanderSeam_TakesTheContextNotTheInjector()
    {
        MethodInfo expand = typeof(IMultimodalPromptExpander).GetMethod(nameof(IMultimodalPromptExpander.ExpandMultimodalPrompt))!;
        Assert.Equal(typeof(IMultimodalPromptContext), expand.GetParameters()[0].ParameterType);

        // Public, and self-contained: a model outside TensorSharp.Models can implement an expansion from what the seam
        // itself exposes, with no internal type (the injector least of all) in any signature.
        foreach (Type seam in new[] { typeof(IMultimodalPromptExpander), typeof(IMultimodalPromptContext),
                     typeof(IMediaEmbedding), typeof(EncodedMedia), typeof(MediaCacheKind), typeof(MediaPairSource) })
        {
            Assert.True(seam.IsPublic, $"{seam.Name} is not public.");
            foreach (MemberInfo member in seam.GetMembers(BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public))
                foreach (Type type in SignatureTypes(member).SelectMany(Expand))
                    Assert.True(type.IsGenericParameter || Outermost(type).IsPublic,
                        $"{seam.Name}.{member.Name} exposes the non-public type {type.FullName}.");
        }

        // Every family expands through the seam: no expander's implementation names the injector.
        var expanders = typeof(ModelBase).Assembly.GetTypes()
            .Where(t => t.IsClass && !t.IsAbstract && typeof(IMultimodalPromptExpander).IsAssignableFrom(t))
            .ToList();
        Assert.NotEmpty(expanders);
        foreach (Type model in expanders)
        {
            InterfaceMapping map = model.GetInterfaceMap(typeof(IMultimodalPromptExpander));
            foreach (MethodInfo target in map.TargetMethods)
                Assert.DoesNotContain(Injector, BodyTypes(target).Select(r => Outermost(r.Type)));
        }
    }

    // ------------------------------------------------------------------ what the compiled class names

    /// <summary>Every type the injector or one of its nested types (compiler-generated closures included) names: base
    /// types, interfaces, fields, properties, events, method and constructor signatures, and in every method body its
    /// locals, catch clauses and each type, field and method operand (with that member's own signature).</summary>
    private static IEnumerable<(Type Type, string Site)> ReferencedTypes()
    {
        foreach (Type type in WithNested(Injector))
        {
            string at = type.Name;
            foreach (Type t in new[] { type.BaseType }.Concat(type.GetInterfaces()).Where(b => b != null).SelectMany(Expand))
                yield return (t, at + " : base");
            foreach (MemberInfo member in type.GetMembers(Everything))
            {
                if (member is Type)
                    continue;   // walked by WithNested
                foreach (Type t in SignatureTypes(member).SelectMany(Expand))
                    yield return (t, at + "." + member.Name);
                if (member is MethodBase method)
                    foreach (var (t, operand) in BodyTypes(method))
                        yield return (t, at + "." + member.Name + " -> " + operand);
            }
        }
    }

    private static IEnumerable<Type> WithNested(Type type)
    {
        yield return type;
        foreach (Type nested in type.GetNestedTypes(Everything))
            foreach (Type inner in WithNested(nested))
                yield return inner;
    }

    private static IEnumerable<Type> SignatureTypes(MemberInfo member) => member switch
    {
        FieldInfo f => new[] { f.FieldType },
        PropertyInfo p => p.GetIndexParameters().Select(i => i.ParameterType).Append(p.PropertyType),
        EventInfo e => new[] { e.EventHandlerType! },
        MethodInfo m => m.GetParameters().Select(i => i.ParameterType).Append(m.ReturnType)
            .Concat(m.IsGenericMethod ? m.GetGenericArguments() : Type.EmptyTypes),
        ConstructorInfo c => c.GetParameters().Select(i => i.ParameterType),
        Type t => new[] { t },
        _ => Array.Empty<Type>(),
    };

    /// <summary>The types one method body names, each with the operand or local it came from.</summary>
    private static IEnumerable<(Type Type, string Operand)> BodyTypes(MethodBase method)
    {
        MethodBody body = method.GetMethodBody();
        if (body == null)
            yield break;
        foreach (LocalVariableInfo local in body.LocalVariables)
            foreach (Type t in Expand(local.LocalType))
                yield return (t, "local");
        foreach (ExceptionHandlingClause clause in body.ExceptionHandlingClauses)
            if (clause.Flags == ExceptionHandlingClauseOptions.Clause)
                foreach (Type t in Expand(clause.CatchType))
                    yield return (t, "catch");

        Type[] typeArgs = method.DeclaringType is { IsGenericType: true } d ? d.GetGenericArguments() : null;
        Type[] methodArgs = method.IsGenericMethod ? method.GetGenericArguments() : null;
        foreach (int token in MemberTokens(body.GetILAsByteArray()!))
        {
            MemberInfo member = method.Module.ResolveMember(token, typeArgs, methodArgs)!;
            IEnumerable<Type> types = member is Type type
                ? new[] { type }
                : SignatureTypes(member).Append(member.DeclaringType!);
            foreach (Type t in types.SelectMany(Expand))
                yield return (t, member.DeclaringType?.Name + "." + member.Name);
        }
    }

    private static readonly OpCode[] OneByteOps = new OpCode[0x100];
    private static readonly OpCode[] TwoByteOps = new OpCode[0x100];

    static MultimodalInjectorFamilyBoundaryTests()
    {
        foreach (FieldInfo field in typeof(OpCodes).GetFields(BindingFlags.Public | BindingFlags.Static))
        {
            var op = (OpCode)field.GetValue(null)!;
            ushort value = unchecked((ushort)op.Value);
            if (op.Size == 1) OneByteOps[value] = op;
            else TwoByteOps[value & 0xff] = op;
        }
    }

    /// <summary>The metadata tokens of an IL stream's type, field and method operands.</summary>
    private static IEnumerable<int> MemberTokens(byte[] il)
    {
        int i = 0;
        while (i < il.Length)
        {
            byte code = il[i++];
            OpCode op = code == 0xFE ? TwoByteOps[il[i++]] : OneByteOps[code];
            switch (op.OperandType)
            {
                case OperandType.InlineNone:
                    break;
                case OperandType.ShortInlineBrTarget:
                case OperandType.ShortInlineI:
                case OperandType.ShortInlineVar:
                    i += 1;
                    break;
                case OperandType.InlineVar:
                    i += 2;
                    break;
                case OperandType.InlineI8:
                case OperandType.InlineR:
                    i += 8;
                    break;
                case OperandType.InlineSwitch:
                    i += 4 + 4 * BitConverter.ToInt32(il, i);
                    break;
                case OperandType.InlineField:
                case OperandType.InlineMethod:
                case OperandType.InlineType:
                case OperandType.InlineTok:
                    yield return BitConverter.ToInt32(il, i);
                    i += 4;
                    break;
                default:   // InlineBrTarget, InlineI, ShortInlineR, InlineString, InlineSig
                    i += 4;
                    break;
            }
        }
    }

    /// <summary>A type with its element and generic-argument types, generic types as their definitions.</summary>
    private static IEnumerable<Type> Expand(Type type)
    {
        if (type == null || type.IsGenericParameter)
            yield break;
        if (type.HasElementType)
        {
            foreach (Type t in Expand(type.GetElementType()!))
                yield return t;
            yield break;
        }
        if (type.IsGenericType && !type.IsGenericTypeDefinition)
        {
            yield return type.GetGenericTypeDefinition();
            foreach (Type t in type.GetGenericArguments().SelectMany(Expand))
                yield return t;
            yield break;
        }
        yield return type;
    }

    private static Type Outermost(Type type)
    {
        while (type.DeclaringType != null)
            type = type.DeclaringType;
        return type;
    }

    // ------------------------------------------------------------------ what the source names

    /// <summary>
    /// The top-level types declared under <c>TensorSharp.Models/Models/</c> (the family folders), by name. A nested type
    /// can only be named through its outer type, so the outer names are enough; a name also declared outside the family
    /// folders is shared vocabulary, not a family's, and is left out.
    /// </summary>
    private static HashSet<string> FamilyTypeNames()
    {
        string models = Path.Combine(LoraHostFixtures.RepoRoot(), "TensorSharp.Models");
        string familyRoot = Path.Combine(models, "Models") + Path.DirectorySeparatorChar;
        var inFamilies = new HashSet<string>(StringComparer.Ordinal);
        var elsewhere = new HashSet<string>(StringComparer.Ordinal);
        foreach (string file in SourceFiles(models))
        {
            var names = file.StartsWith(familyRoot, StringComparison.Ordinal) ? inFamilies : elsewhere;
            foreach (Match m in Regex.Matches(Lex(File.ReadAllText(file)).CodeWithoutStrings,
                         @"\b(?:class|struct|interface|enum|record(?:\s+(?:class|struct))?)\s+([A-Za-z_][A-Za-z0-9_]*)"))
                names.Add(m.Groups[1].Value);
        }

        var topLevel = typeof(ModelBase).Assembly.GetTypes()
            .Where(t => t.DeclaringType == null)
            .Select(t => t.Name.Split('`')[0])
            .ToHashSet(StringComparer.Ordinal);
        inFamilies.IntersectWith(topLevel);
        inFamilies.ExceptWith(elsewhere);
        return inFamilies;
    }

    private static IEnumerable<string> SourceFiles(string directory)
        => Directory.EnumerateFiles(directory, "*.cs", SearchOption.AllDirectories)
            .Where(f => !f.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.Ordinal)
                        && !f.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
            .OrderBy(f => f, StringComparer.Ordinal);

    /// <summary>C# source without its comments (<c>Code</c>), and without its string and character literals too
    /// (<c>CodeWithoutStrings</c>): regular, verbatim, interpolated and raw strings.</summary>
    private static (string Code, string CodeWithoutStrings) Lex(string source)
    {
        var code = new StringBuilder(source.Length);
        var bare = new StringBuilder(source.Length);
        int i = 0;
        while (i < source.Length)
        {
            char c = source[i];
            if (c == '/' && i + 1 < source.Length && source[i + 1] == '/')
            {
                while (i < source.Length && source[i] != '\n') i++;
                continue;
            }
            if (c == '/' && i + 1 < source.Length && source[i + 1] == '*')
            {
                int end = source.IndexOf("*/", i + 2, StringComparison.Ordinal);
                i = end < 0 ? source.Length : end + 2;
                code.Append(' ');
                bare.Append(' ');
                continue;
            }
            if (c == '\'')
            {
                int start = i++;
                while (i < source.Length && source[i] != '\'')
                    i += source[i] == '\\' ? 2 : 1;
                i++;
                code.Append(source, start, Math.Min(i, source.Length) - start);
                bare.Append(' ');
                continue;
            }
            int prefix = 0;
            bool verbatim = false;
            while (i + prefix < source.Length && source[i + prefix] is '$' or '@')
            {
                verbatim |= source[i + prefix] == '@';
                prefix++;
            }
            if (i + prefix < source.Length && source[i + prefix] == '"'
                && (prefix > 0 || c == '"'))
            {
                int start = i;
                int q = i + prefix;
                int quotes = 0;
                while (q + quotes < source.Length && source[q + quotes] == '"') quotes++;
                if (quotes >= 3)
                {
                    // raw string: ends at the next run of as many quotes
                    string fence = new string('"', quotes);
                    int end = source.IndexOf(fence, q + quotes, StringComparison.Ordinal);
                    i = end < 0 ? source.Length : end + quotes;
                }
                else
                {
                    i = q + 1;
                    while (i < source.Length)
                    {
                        if (!verbatim && source[i] == '\\') { i += 2; continue; }
                        if (source[i] == '"')
                        {
                            if (verbatim && i + 1 < source.Length && source[i + 1] == '"') { i += 2; continue; }
                            i++;
                            break;
                        }
                        i++;
                    }
                }
                code.Append(source, start, Math.Min(i, source.Length) - start);
                bare.Append("\"\"");
                continue;
            }
            code.Append(c);
            bare.Append(c);
            i++;
        }
        return (code.ToString(), bare.ToString());
    }
}
