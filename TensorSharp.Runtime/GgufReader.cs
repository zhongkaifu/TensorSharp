// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;

namespace TensorSharp.Runtime
{
    public enum GgufValueType : uint
    {
        Uint8 = 0, Int8 = 1, Uint16 = 2, Int16 = 3,
        Uint32 = 4, Int32 = 5, Float32 = 6, Bool = 7,
        String = 8, Array = 9, Uint64 = 10, Int64 = 11, Float64 = 12
    }

    public enum GgmlTensorType : uint
    {
        F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3,
        Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
        Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
        IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19,
        IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
        I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28,
        IQ1_M = 29, BF16 = 30,
        TQ1_0 = 34, TQ2_0 = 35,
        MXFP4 = 39,
        NVFP4 = 40,
        Q1_0 = 41,
        Q2_0 = 42,
        // One E4M3 byte a value (ggml's GGML_TYPE_F8_E4M3). A block-scaled FP8 weight X keeps its scales beside it in
        // X.scale (Magnitude's GGUFs: an I8 grid of UE8M0 exponents or an F32 grid, one per tile); the loader widens the
        // products exactly (ModelBase.WeightLoading.cs).
        F8_E4M3 = 43,
        // PrismML Bonsai2 on-disk formats; transcoded by TensorSharp, never
        // passed to upstream ggml as ggml_type values.
        PQ2_0 = 142, PTQ1_0 = 143,
    }

    public class GgufTensorInfo
    {
        public string Name { get; set; } = string.Empty;
        public ulong[] Shape { get; set; } = Array.Empty<ulong>();
        public GgmlTensorType Type { get; set; }
        public ulong Offset { get; set; }

        public long NumElements
        {
            get
            {
                long n = 1;
                foreach (var d in Shape) n *= (long)d;
                return n;
            }
        }
    }

    public partial class GgufFile : IDisposable
    {
        public uint Version { get; private set; }
        public Dictionary<string, object> Metadata { get; } = new();
        public Dictionary<string, GgufTensorInfo> Tensors { get; } = new();
        public long DataOffset { get; private set; }

        /// <summary>Unaligned end of the KV + tensor table; a shard with no
        /// tensor data of its own may legitimately end here, before the
        /// alignment padding that <see cref="DataOffset"/> assumes.</summary>
        private long _tableEnd;

        private FileStream _stream;
        private string _path;
        private MemoryMappedFile? _mappedFile;
        private MemoryMappedViewAccessor? _mappedView;
        private unsafe byte* _mappedBase;
        private bool _mappedPointerAcquired;
        private unsafe byte* _lockedBase;
        private ulong _lockedLength;

        /// <summary>
        /// Sibling shards of a split GGUF (<c>NAME-00001-of-000NN.gguf</c>), in split
        /// order and excluding this one. Empty for a single-file model.
        /// </summary>
        private readonly List<GgufFile> _shards = new();

        /// <summary>
        /// Owning shard of every tensor that lives in a sibling file. Tensors absent
        /// from this map are stored in this file, so the single-file read path is
        /// unchanged (the map stays empty).
        /// </summary>
        private readonly Dictionary<string, GgufFile> _tensorOwner = new(StringComparer.Ordinal);

        /// <summary>
        /// The most dimensions a tensor may declare. ggml's GGML_MAX_DIMS is 4, but this reader
        /// also serves files ggml cannot open: Wan's DiT keeps its conv3d patch embedding as one
        /// 5-D tensor [kw, kh, kd, ic, oc]. The bound only has to keep a corrupt count from
        /// sizing the shape array.
        /// </summary>
        private const int MaxDims = 8;

        public GgufFile(string path) : this(path, isShard: false) { }

        /// <summary>
        /// Opens one GGUF and reads THIS file only, leaving its sibling shards
        /// alone.
        ///
        /// <para>llama.cpp's gguf-split stamps split.count into every shard while
        /// keeping the whole metadata block -- including a 130k-token vocabulary --
        /// in shard 1, so opening any shard normally pulls in all of them. A caller
        /// that is enumerating the shards itself would then open N files N times:
        /// N^2 file handles and N redundant vocabulary parses, which on a 7-shard
        /// checkpoint measured ~240 ms and ~215 MB of allocation for nothing, and
        /// left every tensor attributed to the last shard opened.</para>
        /// </summary>
        public static GgufFile OpenWithoutSiblingShards(string path) => new GgufFile(path, isShard: true);

        private GgufFile(string path, bool isShard)
        {
            _path = path;
            _stream = File.OpenRead(path);
            try
            {
                Parse();
                if (!isShard)
                    OpenSiblingShards();
            }
            catch
            {
                // in case of exceptions, the constructor doesn't complete and Dispose won't be called, so we need to clean up here
                // We need to call Dispose() and not just close the stream, since the shards may have been opened and need to be disposed as well.
                Dispose();
                // rethrow the original exception to preserve the stack trace
                throw;
            }
        }

        /// <summary>Every file this model is stored in, starting with the metadata-bearing
        /// first shard. A physical-only open returns just the requested file.</summary>
        public IReadOnlyList<string> FilePaths
        {
            get
            {
                var paths = new List<string>(_shards.Count + 1) { _path };
                foreach (var s in _shards)
                    paths.Add(s._path);
                return paths;
            }
        }

        /// <summary>True when the model is stored across more than one GGUF file.</summary>
        public bool IsSplit => _shards.Count > 0;

        /// <summary>The read-only mappings behind this model's tensor pointers: one per
        /// file (this one, then its shards), each mapped from file offset 0, so a
        /// tensor pointer minus its <c>Base</c> is its file offset. Files not mapped
        /// yet are mapped now. Native readers use this to fetch tensor bytes with
        /// explicit reads instead of page faults.</summary>
        public unsafe IReadOnlyList<(IntPtr Base, long Length, string Path)> MappedRegions()
        {
            var regions = new List<(IntPtr, long, string)>(_shards.Count + 1);
            EnsureMappedView();
            regions.Add(((IntPtr)_mappedBase, _stream.Length, _path));
            foreach (var shard in _shards)
            {
                shard.EnsureMappedView();
                regions.Add(((IntPtr)shard._mappedBase, shard._stream.Length, shard._path));
            }
            return regions;
        }

        /// <summary>
        /// Open the remaining files of a split GGUF and merge their tensor tables into
        /// this one, so callers see a single flat <see cref="Tensors"/> table and read
        /// through the same API however the checkpoint was sharded.
        ///
        /// <para>Split checkpoints (llama.cpp's <c>gguf-split</c> layout, which every
        /// very large release ships in — GLM-5.2 is six files) put all metadata in the
        /// first shard, which may contain zero tensors; the weights live in the siblings.
        /// Opening any shard must resolve that first file for the model metadata as well
        /// as combine the tensor tables.</para>
        ///
        /// <para>A missing sibling is a hard error: a partially loaded model would
        /// otherwise fail much later as a missing-tensor exception inside a model
        /// constructor, which reads as an unsupported architecture rather than as an
        /// incomplete download. So are files that do not belong together: a publisher
        /// replaces the files of a model under the names they had, and a download that
        /// stopped before that goes on with the new ones. <c>split.tensors.count</c>
        /// tells, which every file of a set carries.</para>
        /// </summary>
        private void OpenSiblingShards()
        {
            int splitCount = (int)GetUint32("split.count", 0);
            if (splitCount <= 1)
                return;

            // gguf-split names shards "<prefix>-%05d-of-%05d.gguf". Derive the prefix
            // from this file's own name rather than from metadata, so a renamed set
            // still resolves as long as the shards were renamed together.
            string dir = Path.GetDirectoryName(Path.GetFullPath(_path)) ?? ".";
            string name = Path.GetFileName(_path);
            var m = System.Text.RegularExpressions.Regex.Match(
                name, @"^(?<prefix>.*)-(?<no>\d{5})-of-(?<count>\d{5})\.gguf$",
                System.Text.RegularExpressions.RegexOptions.IgnoreCase);
            if (!m.Success)
                return;

            string prefix = m.Groups["prefix"].Value;
            int selfNo = int.Parse(m.Groups["no"].Value);
            int namedCount = int.Parse(m.Groups["count"].Value);
            if (namedCount != splitCount || selfNo < 1 || selfNo > splitCount)
                throw new InvalidDataException(
                    $"{_path} has an inconsistent split filename: shard {selfNo} of {namedCount}, " +
                    $"but split.count is {splitCount}.");

            string RequireShardPath(int number)
            {
                string path = Path.Combine(dir, $"{prefix}-{number:D5}-of-{splitCount:D5}.gguf");
                if (!File.Exists(path))
                    throw new FileNotFoundException(
                        $"{_path} is shard {selfNo} of {splitCount}, but {Path.GetFileName(path)} is missing. " +
                        "Every shard of a split GGUF must sit in the same directory.", path);
                return path;
            }

            if (selfNo != 1)
            {
                // Later shards commonly contain only split.* metadata. Make shard 1
                // the primary physical file, rather than copying its metadata onto a
                // stream whose tensor offsets/alignment still belong to another shard.
                // The selected shard is reopened once below as an ordinary sibling.
                string firstPath = RequireShardPath(1);
                _stream.Dispose();
                _path = firstPath;
                _stream = File.OpenRead(firstPath);
                Metadata.Clear();
                Tensors.Clear();
                Parse();
                if (GetUint32("split.count", 0) != splitCount)
                    throw new InvalidDataException($"{firstPath} declares a different split.count from the selected shard.");
                selfNo = 1;
            }

            long held = Tensors.Count;
            for (int i = 2; i <= splitCount; i++)
            {
                string shardPath = RequireShardPath(i);
                var shard = new GgufFile(shardPath, isShard: true);
                _shards.Add(shard);
                held += shard.Tensors.Count;
                foreach (var kv in shard.Tensors)
                {
                    Tensors[kv.Key] = kv.Value;
                    _tensorOwner[kv.Key] = shard;
                }
            }
            uint declared = GetUint32("split.tensors.count", 0);
            if (declared != 0 && held != declared)
                throw new InvalidDataException(
                    $"The {splitCount} files of {Path.Combine(dir, prefix)} hold {held} tensors, not the {declared} that the model has: " +
                    "they come from different uploads of it. Delete all of them and download the model again.");
        }

        /// <summary>The file a tensor's bytes live in: a sibling shard, or this file.</summary>
        private GgufFile OwnerOf(GgufTensorInfo tensorInfo) =>
            tensorInfo != null && _tensorOwner.TryGetValue(tensorInfo.Name, out var owner) ? owner : this;

        /// <summary>
        /// Pins the GGUF mmap region in physical RAM via mlock(2). This
        /// prevents the kernel from evicting model-weight pages between
        /// inference passes (which would otherwise force the next forward
        /// to page-fault every weight back from SSD/swap). Best-effort:
        /// silently no-ops on failure (e.g. when the process memlock
        /// rlimit is too low, or the kernel rejects the wire request).
        /// Idempotent — safe to call multiple times.
        /// </summary>
        public unsafe bool TryLockMappedRegion()
        {
            if (_lockedBase != null)
                return true;
            foreach (var shard in _shards)
                shard.TryLockMappedRegion();
            EnsureMappedView();
            if (_mappedBase == null)
                return false;
            try
            {
                long capacity = _mappedView!.Capacity;
                if (capacity <= 0)
                    return false;
                ulong len = (ulong)capacity;

                // First try a single mlock for the whole region. macOS XNU
                // sometimes returns EAGAIN when asked to wire many GB at
                // once even though the global limit allows it — split into
                // chunks and try again. 256 MB chunks are large enough to
                // amortise syscall overhead and small enough to avoid the
                // single-call rejection.
                int rc = mlock(_mappedBase, (nuint)len);
                if (rc == 0)
                {
                    _lockedBase = _mappedBase;
                    _lockedLength = len;
                    return true;
                }
                LastLockError = Marshal.GetLastWin32Error();

                const ulong chunk = 256UL * 1024 * 1024;
                ulong locked = 0;
                while (locked < len)
                {
                    ulong remaining = len - locked;
                    ulong step = remaining < chunk ? remaining : chunk;
                    int rcChunk = mlock(_mappedBase + locked, (nuint)step);
                    if (rcChunk != 0)
                    {
                        LastLockError = Marshal.GetLastWin32Error();
                        if (locked > 0)
                            _ = munlock(_mappedBase, (nuint)locked);
                        return false;
                    }
                    locked += step;
                }

                _lockedBase = _mappedBase;
                _lockedLength = len;
                LastLockError = 0;
                return true;
            }
            catch (DllNotFoundException) { return false; }
            catch (EntryPointNotFoundException) { return false; }
        }

        public int LastLockError { get; private set; }

        private readonly List<(IntPtr Address, nuint Length)> _lockedRanges = new();

        /// <summary>
        /// Pins only these byte ranges of the mapped file (page-aligned and merged), not
        /// the whole region. Once most tensors have been copied into device buffers and
        /// their pages released, locking the whole file would fault those pages back in
        /// and wire every copied byte a second time; the tensors still read straight
        /// from the mapping are the only ones that need to stay resident.
        /// Best-effort like <see cref="TryLockMappedRegion"/>: returns false if any range
        /// could not be locked (the others stay locked), and unlocks them all on dispose.
        /// </summary>
        public unsafe bool TryLockRanges(IEnumerable<(IntPtr Address, long Length)> ranges)
        {
            long page = Environment.SystemPageSize;
            var aligned = new List<(long Start, long End)>();
            foreach (var (address, length) in ranges)
            {
                if (address == IntPtr.Zero || length <= 0)
                    continue;
                long start = (long)address & ~(page - 1);
                long end = ((long)address + length + page - 1) & ~(page - 1);
                aligned.Add((start, end));
            }
            aligned.Sort((a, b) => a.Start.CompareTo(b.Start));

            var merged = new List<(long Start, long End)>();
            foreach (var range in aligned)
            {
                if (merged.Count > 0 && range.Start <= merged[^1].End)
                    merged[^1] = (merged[^1].Start, Math.Max(merged[^1].End, range.End));
                else
                    merged.Add(range);
            }

            bool all = merged.Count > 0;
            try
            {
                foreach (var (start, end) in merged)
                {
                    nuint length = (nuint)(end - start);
                    if (mlock((void*)start, length) == 0)
                        _lockedRanges.Add(((IntPtr)start, length));
                    else
                    {
                        LastLockError = Marshal.GetLastWin32Error();
                        all = false;
                    }
                }
            }
            catch (DllNotFoundException) { return false; }
            catch (EntryPointNotFoundException) { return false; }
            if (all)
                LastLockError = 0;
            return all;
        }

        /// <summary>Bytes currently pinned by <see cref="TryLockRanges"/>.</summary>
        public long LockedRangeBytes
        {
            get
            {
                long total = 0;
                foreach (var (_, length) in _lockedRanges)
                    total += (long)length;
                return total;
            }
        }

        [LibraryImport("libc", EntryPoint = "mlock", SetLastError = true)]
        private static unsafe partial int mlock(void* addr, nuint len);

        [LibraryImport("libc", EntryPoint = "munlock", SetLastError = true)]
        private static unsafe partial int munlock(void* addr, nuint len);

        private void Parse()
        {
            // Through one large buffer, not a stream call a value: a 262,144-token vocabulary is 1.3 million of them, and a load
            // opens the header more than once (HeaderReader).
            var reader = new HeaderReader(_stream);

            uint magic = reader.ReadUInt32();
            if (magic != 0x46554747) // "GGUF" in little-endian
                throw new InvalidDataException($"Not a GGUF file (magic: 0x{magic:X8})");

            Version = reader.ReadUInt32();
            if (Version < 2)
                throw new NotSupportedException($"GGUF version {Version} not supported");

            ulong tensorCount = reader.ReadUInt64();
            ulong kvCount = reader.ReadUInt64();

            for (ulong i = 0; i < kvCount; i++)
            {
                string key = ReadString(reader);
                var valType = (GgufValueType)reader.ReadUInt32();
                object value = ReadValue(reader, valType);
                Metadata[key] = value;
            }

            for (ulong i = 0; i < tensorCount; i++)
            {
                var info = new GgufTensorInfo();
                info.Name = ReadString(reader);
                // Checked before the shape is sized from the count: a corrupt n_dims would
                // otherwise allocate an array of its own choosing (an OutOfMemoryException,
                // which reads as the host's fault rather than the file's).
                uint dims = reader.ReadUInt32();
                if (dims > MaxDims)
                    throw new InvalidDataException($"GGUF tensor '{info.Name}' has {dims} dimensions; at most {MaxDims} are supported");
                info.Shape = new ulong[dims];
                long elements = 1;
                for (uint d = 0; d < dims; d++)
                {
                    ulong ne = reader.ReadUInt64();
                    if (ne > long.MaxValue || (ne > 0 && elements > long.MaxValue / (long)ne))
                        throw new InvalidDataException($"GGUF tensor '{info.Name}' has more elements than an int64 can count");
                    elements *= (long)ne;
                    info.Shape[d] = ne;
                }
                info.Type = (GgmlTensorType)reader.ReadUInt32();
                info.Offset = reader.ReadUInt64();
                Tensors[info.Name] = info;
            }
            DropPaddedDimensions();

            long pos = reader.Position;
            // The reader ran ahead of what it handed out: the stream is left where the table ends, as a reader a value did.
            _stream.Position = pos;
            int alignment = 32;
            if (Metadata.TryGetValue("general.alignment", out var a))
                alignment = Convert.ToInt32(a);
            // ggml's check: the padding below divides by it.
            if (alignment <= 0 || (alignment & (alignment - 1)) != 0)
                throw new InvalidDataException($"GGUF general.alignment {alignment} is not a power of 2");
            _tableEnd = pos;
            DataOffset = pos + (alignment - pos % alignment) % alignment;
        }

        /// <summary>
        /// Since version 1.3.0 ggml writes four dimensions for every tensor (a matrix as [2048, 256, 1, 1]), where it left out the ones
        /// at the end before; llama.cpp's quantizer and splitter write through it. In such a file they say nothing about a tensor, so they are
        /// dropped: a model's tensors have the shapes its architecture is written for whichever version quantized it. In any other
        /// file a 1 at the end was written on purpose and stays (gguf-py keeps a tensor's own shape: Wan's modulation tables are [dim, 6, 1]).
        /// </summary>
        private void DropPaddedDimensions()
        {
            const int written = 4;   // GGML_MAX_DIMS
            foreach (GgufTensorInfo info in Tensors.Values)
                if (info.Shape.Length != written) return;
            foreach (GgufTensorInfo info in Tensors.Values)
            {
                int used = written;
                while (used > 1 && info.Shape[used - 1] == 1) used--;
                if (used < written) info.Shape = info.Shape[..used];
            }
        }

        /// <summary>
        /// Byte length this file must have for every tensor in its table to be
        /// present: where the last tensor's data ends. Tensors whose footprint
        /// this reader cannot size (an unknown quantization type) are skipped
        /// rather than throwing, so this stays usable as a sanity check on a
        /// file the caller may only want metadata from.
        /// </summary>
        public long GetRequiredLength(out string? lastTensorName)
        {
            // Split GGUFs often front-load a metadata-only first shard: every
            // tensor in its table lives in a sibling file, so the file ends
            // right after the table and the alignment padding DataOffset
            // assumes never exists. Only demand bytes past the table when a
            // tensor actually claims them.
            long required = _tableEnd;
            lastTensorName = null;
            foreach (var t in Tensors.Values)
            {
                // Merged-in shard tensors are sized against their own file.
                if (_tensorOwner.ContainsKey(t.Name))
                    continue;

                long bytes;
                try { bytes = GetTensorByteCount(t); }
                catch (NotSupportedException) { continue; }
                catch (IndexOutOfRangeException) { continue; }

                long end = DataOffset + (long)t.Offset + bytes;
                if (end > required)
                {
                    required = end;
                    lastTensorName = t.Name;
                }
            }
            return required;
        }

        /// <summary>
        /// Throws when the file is shorter than its tensor table says it should
        /// be. A truncated GGUF (an interrupted download or copy) otherwise
        /// fails as a short read deep inside weight loading, after the loader
        /// has already committed its buffers - which reads as a loader bug
        /// rather than a bad file. Call this before allocating anything.
        /// </summary>
        public void ThrowIfTruncated()
        {
            foreach (var shard in _shards)
                shard.ThrowIfTruncated();

            long required = GetRequiredLength(out string? lastTensorName);
            long actual = _stream.Length;
            if (actual < required)
            {
                double missingGiB = (required - actual) / (1024.0 * 1024.0 * 1024.0);
                throw new IOException(
                    $"{_path} is incomplete: the file is {actual} bytes but its {Tensors.Count} tensors need " +
                    $"{required} ({missingGiB:F2} GiB missing; {lastTensorName ?? "?"} is the last one). " +
                    "Re-download this file.");
            }

            // A file LONGER than its tensor table is not truncated, so it loads and
            // runs — but the surplus has to have come from somewhere, and in practice
            // it means two writers appended to the same partial download. That
            // corrupts the interior silently: the model reports sensible shapes, runs
            // at full speed, and emits garbage. Alignment padding is tens of bytes,
            // so anything past a mebibyte is worth saying out loud.
            const long SlackBytes = 1L << 20;
            if (actual - required > SlackBytes)
            {
                double extraGiB = (actual - required) / (1024.0 * 1024.0 * 1024.0);
                Console.Error.WriteLine(
                    $"warning: {_path} is {extraGiB:F2} GiB LARGER than its {Tensors.Count} tensors " +
                    $"need ({actual} bytes on disk, {required} accounted for). A GGUF should end where " +
                    "its tensor data ends; surplus usually means an interrupted download was resumed " +
                    "by a second writer, which corrupts the interior without shortening the file. " +
                    "Verify the size against the publisher and re-download if it differs.");
            }
        }

        public string? GetString(string key, string? defaultValue = null)
        {
            if (!Metadata.TryGetValue(key, out var v)) return defaultValue;
            return v as string ?? defaultValue;
        }

        public uint GetUint32(string key, uint defaultValue = 0)
        {
            if (!Metadata.TryGetValue(key, out var v)) return defaultValue;
            if (v is int[] ia && ia.Length > 0) return (uint)ia[0];
            if (v is uint[] ua && ua.Length > 0) return ua[0];
            return Convert.ToUInt32(v);
        }

        public float GetFloat32(string key, float defaultValue = 0f)
        {
            if (!Metadata.TryGetValue(key, out var v)) return defaultValue;
            if (v is float[] fa && fa.Length > 0) return fa[0];
            return Convert.ToSingle(v);
        }

        public bool GetBool(string key, bool defaultValue = false)
        {
            if (!Metadata.TryGetValue(key, out var v)) return defaultValue;
            return Convert.ToBoolean(v);
        }

        public string[]? GetStringArray(string key)
        {
            if (!Metadata.TryGetValue(key, out var v)) return null;
            if (v is string[] sa) return sa;
            return null;
        }

        public float[]? GetFloatArray(string key)
        {
            if (!Metadata.TryGetValue(key, out var v)) return null;
            if (v is float[] fa) return fa;
            return null;
        }

        public int[]? GetInt32Array(string key)
        {
            if (!Metadata.TryGetValue(key, out var v)) return null;
            if (v is int[] ia) return ia;
            if (v is uint[] ua)
            {
                var result = new int[ua.Length];
                for (int i = 0; i < ua.Length; i++) result[i] = (int)ua[i];
                return result;
            }
            return null;
        }

        public bool[]? GetBoolArray(string key)
        {
            if (!Metadata.TryGetValue(key, out var v)) return null;
            if (v is bool[] ba) return ba;
            return null;
        }

        /// <summary>
        /// A UINT64 metadata array. Used by the qwen4exp PLE n-gram hash, whose
        /// multipliers and per-head vocabulary sizes are 64-bit by construction -
        /// the hash multiplies token ids by ~2^44 constants and takes the result
        /// modulo a ~20 M row count, so nothing narrower carries it.
        /// </summary>
        public ulong[]? GetUint64Array(string key)
        {
            if (!Metadata.TryGetValue(key, out var v)) return null;
            if (v is ulong[] ua) return ua;
            if (v is uint[] u32)
            {
                var result = new ulong[u32.Length];
                for (int i = 0; i < u32.Length; i++) result[i] = u32[i];
                return result;
            }
            if (v is long[] i64)
            {
                var result = new ulong[i64.Length];
                for (int i = 0; i < i64.Length; i++) result[i] = (ulong)i64[i];
                return result;
            }
            return null;
        }

        public uint[]? GetUint32Array(string key)
        {
            if (!Metadata.TryGetValue(key, out var v)) return null;
            if (v is uint[] ua) return ua;
            if (v is int[] ia)
            {
                var result = new uint[ia.Length];
                for (int i = 0; i < ia.Length; i++) result[i] = (uint)ia[i];
                return result;
            }
            return null;
        }

        public byte[] ReadTensorData(GgufTensorInfo tensorInfo)
        {
            var owner = OwnerOf(tensorInfo);
            if (!ReferenceEquals(owner, this))
                return owner.ReadTensorData(tensorInfo);

            long byteCount = CheckedTensorByteCount(tensorInfo);
            byte[] data = new byte[byteCount];
            _stream.Seek(DataOffset + (long)tensorInfo.Offset, SeekOrigin.Begin);
            _stream.ReadExactly(data, 0, data.Length);
            return data;
        }

        /// <summary>
        /// The tensor's byte count, once its whole extent is known to lie in this file. The
        /// buffer is sized from the header, so a corrupt one (an inflated ne0, an offset past
        /// the end) would otherwise allocate whatever it declares - an OutOfMemoryException,
        /// which reads as the host's fault - before the short read could report the file.
        /// </summary>
        private long CheckedTensorByteCount(GgufTensorInfo tensorInfo)
        {
            long length = _stream.Length;
            try
            {
                long rows = 1;
                for (int i = 1; i < tensorInfo.Shape.Length; i++)
                    rows = checked(rows * (long)tensorInfo.Shape[i]);
                // The row's bytes are checked too: an ne0 whose byte count wraps to the few bytes
                // the file holds would pass, and the caller then sizes its values from ne0.
                long rowBytes = checked((long)tensorInfo.Shape[0] / GetBlockSize(tensorInfo.Type) * GetTypeSize(tensorInfo.Type));
                long byteCount = checked(rowBytes * rows);
                if (tensorInfo.Offset <= (ulong)length && checked(DataOffset + (long)tensorInfo.Offset + byteCount) <= length)
                    return byteCount;
            }
            catch (OverflowException) { }
            throw new InvalidDataException(
                $"GGUF tensor '{tensorInfo.Name}' ({tensorInfo.Type}, ne [{string.Join(", ", tensorInfo.Shape)}] at data offset " +
                $"{tensorInfo.Offset}) does not fit in the file's {length} bytes");
        }

        /// <summary>
        /// Read F32 tensor data directly into a float array in chunks (for tensors > 2GB raw bytes).
        /// </summary>
        public unsafe void ReadTensorDataToFloat32(GgufTensorInfo tensorInfo, float[] dest, long numElements)
        {
            var owner = OwnerOf(tensorInfo);
            if (!ReferenceEquals(owner, this))
            {
                owner.ReadTensorDataToFloat32(tensorInfo, dest, numElements);
                return;
            }

            long totalBytes = numElements * 4;
            _stream.Seek(DataOffset + (long)tensorInfo.Offset, SeekOrigin.Begin);
            const int chunkBytes = 16 * 1024 * 1024;
            byte[] buffer = new byte[chunkBytes];
            long bytesRead = 0;

            fixed (float* destBase = dest)
            {
                while (bytesRead < totalBytes)
                {
                    int toRead = (int)Math.Min(totalBytes - bytesRead, chunkBytes);
                    _stream.ReadExactly(buffer, 0, toRead);
                    fixed (byte* srcPtr = buffer)
                    {
                        Buffer.MemoryCopy(srcPtr, (byte*)destBase + bytesRead,
                            totalBytes - bytesRead, toRead);
                    }
                    bytesRead += toRead;
                }
            }
        }

        /// <summary>
        /// Read F32 tensor data directly into native memory pointed to by dest (for tensors > 2G elements).
        /// </summary>
        public unsafe void ReadTensorDataToFloat32Native(GgufTensorInfo tensorInfo, IntPtr dest, long numElements)
        {
            var owner = OwnerOf(tensorInfo);
            if (!ReferenceEquals(owner, this))
            {
                owner.ReadTensorDataToFloat32Native(tensorInfo, dest, numElements);
                return;
            }

            // Straight into the caller's native memory. This used to allocate a
            // flat 16 MB managed buffer per call and copy through it -- for a model
            // carrying ~300 small F32 tensors (norms, biases) that is ~4.5 GiB of
            // large-object allocation and one redundant copy of every byte, on the
            // load critical path.
            ReadExactlyInto(DataOffset + (long)tensorInfo.Offset, (byte*)dest, numElements * 4);
        }

        /// <summary>Reads <paramref name="byteCount"/> bytes at
        /// <paramref name="offset"/> straight into native memory.</summary>
        private unsafe void ReadExactlyInto(long offset, byte* dest, long byteCount)
        {
            _stream.Seek(offset, SeekOrigin.Begin);
            long done = 0;
            while (done < byteCount)
            {
                // int-sized spans, so a >2 GiB tensor still reads in one pass per
                // chunk rather than needing a staging buffer.
                int want = (int)Math.Min(byteCount - done, int.MaxValue);
                _stream.ReadExactly(new Span<byte>(dest + done, want));
                done += want;
            }
        }

        /// <summary>
        /// Read tensor data directly into pre-allocated native memory (for tensors > 2GB).
        /// </summary>
        public unsafe void ReadTensorDataToNative(GgufTensorInfo tensorInfo, IntPtr dest, long byteCount)
        {
            var owner = OwnerOf(tensorInfo);
            if (!ReferenceEquals(owner, this))
            {
                owner.ReadTensorDataToNative(tensorInfo, dest, byteCount);
                return;
            }

            ReadExactlyInto(DataOffset + (long)tensorInfo.Offset, (byte*)dest.ToPointer(), byteCount);
        }

        public unsafe bool TryGetTensorDataPointer(GgufTensorInfo tensorInfo, out IntPtr dataPtr)
        {
            var owner = OwnerOf(tensorInfo);
            if (!ReferenceEquals(owner, this))
                return owner.TryGetTensorDataPointer(tensorInfo, out dataPtr);

            dataPtr = IntPtr.Zero;
            if (tensorInfo == null)
                return false;

            EnsureMappedView();
            if (_mappedBase == null)
                return false;

            dataPtr = (IntPtr)(_mappedBase + DataOffset + (long)tensorInfo.Offset);
            return true;
        }

        /// <summary>Positional read from the same physical file handle that backs
        /// this reader's mapping. May return fewer bytes at EOF. The reader owns
        /// the handle; callers must finish reads before disposing the reader.</summary>
        public int ReadMappedBytes(long fileOffset, Span<byte> destination)
        {
            ObjectDisposedException.ThrowIf(_stream == null, this);
            if (fileOffset < 0 || fileOffset > long.MaxValue - destination.Length)
                throw new ArgumentOutOfRangeException(nameof(fileOffset));
            EnsureMappedView();
            return RandomAccess.Read(_stream.SafeFileHandle, destination, fileOffset);
        }

        public long GetTensorByteCount(GgufTensorInfo tensorInfo)
        {
            long ne0 = (long)tensorInfo.Shape[0];
            long rows = 1;
            for (int i = 1; i < tensorInfo.Shape.Length; i++)
                rows *= (long)tensorInfo.Shape[i];

            long rowBytes = GetRowBytes(tensorInfo.Type, ne0);
            return rowBytes * rows;
        }

        private static long GetRowBytes(GgmlTensorType type, long ne0)
        {
            long blockSize = GetBlockSize(type);
            long typeSize = GetTypeSize(type);
            return (ne0 / blockSize) * typeSize;
        }

        public static long GetBlockSize(GgmlTensorType type)
        {
            switch (type)
            {
                case GgmlTensorType.F32:
                case GgmlTensorType.F16:
                case GgmlTensorType.BF16:
                case GgmlTensorType.I8:
                case GgmlTensorType.I16:
                case GgmlTensorType.I32:
                case GgmlTensorType.I64:
                case GgmlTensorType.F64:
                case GgmlTensorType.F8_E4M3:
                    return 1;
                case GgmlTensorType.Q4_0:
                case GgmlTensorType.Q4_1:
                case GgmlTensorType.Q5_0:
                case GgmlTensorType.Q5_1:
                case GgmlTensorType.Q8_0:
                case GgmlTensorType.Q8_1:
                case GgmlTensorType.IQ4_NL:
                case GgmlTensorType.MXFP4:
                    return 32;
                case GgmlTensorType.NVFP4:
                case GgmlTensorType.Q2_0:
                    return 64;
                case GgmlTensorType.Q1_0:
                case GgmlTensorType.PQ2_0:
                case GgmlTensorType.PTQ1_0:
                    return 128;
                default:
                    return 256;
            }
        }

        public static long GetTypeSize(GgmlTensorType type)
        {
            switch (type)
            {
                case GgmlTensorType.F32: return 4;
                case GgmlTensorType.F16: return 2;
                case GgmlTensorType.BF16: return 2;
                case GgmlTensorType.Q4_0: return 2 + 32 / 2;
                case GgmlTensorType.Q4_1: return 2 + 2 + 32 / 2;
                case GgmlTensorType.Q5_0: return 2 + 4 + 32 / 2;
                case GgmlTensorType.Q5_1: return 2 + 2 + 4 + 32 / 2;
                case GgmlTensorType.Q8_0: return 2 + 32;
                case GgmlTensorType.Q8_1: return 2 + 2 + 32;
                case GgmlTensorType.Q2_K: return 256 / 16 + 256 / 4 + 2 + 2;
                case GgmlTensorType.Q3_K: return 256 / 8 + 256 / 4 + 12 + 2;
                case GgmlTensorType.Q4_K: return 2 + 2 + 12 + 256 / 2;
                case GgmlTensorType.Q5_K: return 2 + 2 + 12 + 256 / 8 + 256 / 2;
                case GgmlTensorType.Q6_K: return 256 / 2 + 256 / 4 + 256 / 16 + 2;
                case GgmlTensorType.Q8_K: return 4 + 256 + 2 * 256 / 16;
                case GgmlTensorType.IQ2_XXS: return 2 + 256 / 8 * 2;           // 66
                case GgmlTensorType.IQ2_XS: return 2 + 256 / 8 * 2 + 256 / 32; // 74
                case GgmlTensorType.IQ3_XXS: return 2 + 3 * (256 / 8);         // 98
                case GgmlTensorType.IQ1_S: return 2 + 256 / 8 + 256 / 16;      // 50
                case GgmlTensorType.IQ4_NL: return 2 + 32 / 2;                 // 18
                case GgmlTensorType.IQ3_S: return 2 + 13 * (256 / 32) + 256 / 64; // 110
                case GgmlTensorType.IQ2_S: return 2 + 256 / 4 + 256 / 16;      // 82
                case GgmlTensorType.IQ4_XS: return 2 + 2 + 256 / 64 + 256 / 2; // 136
                case GgmlTensorType.IQ1_M: return 256 / 8 + 256 / 16 + 256 / 32; // 56
                case GgmlTensorType.TQ1_0: return 2 + 256 / 64 + (256 - 4 * 256 / 64) / 5; // 54
                case GgmlTensorType.TQ2_0: return 2 + 256 / 4;                 // 66
                case GgmlTensorType.MXFP4: return 1 + 32 / 2;                  // 17
                case GgmlTensorType.NVFP4: return 4 + 64 / 2;               // 36
                case GgmlTensorType.Q1_0: return 2 + 128 / 8;               // 18
                case GgmlTensorType.Q2_0: return 2 + 64 / 4;                // 18
                case GgmlTensorType.PQ2_0: return 2 + 128 / 4;              // 34
                case GgmlTensorType.PTQ1_0: return 2 + 26;                  // 28
                case GgmlTensorType.I8: return 1;
                case GgmlTensorType.F8_E4M3: return 1;
                case GgmlTensorType.I16: return 2;
                case GgmlTensorType.I32: return 4;
                case GgmlTensorType.I64: return 8;
                case GgmlTensorType.F64: return 8;
                default:
                    throw new NotSupportedException($"Unknown GGML tensor type: {type}");
            }
        }

        /// <summary>
        /// One string from the header. Reads into a reusable buffer rather than a
        /// fresh byte[] per string: a header carries one string per vocabulary
        /// entry, per merge and per tensor, so on a 150k-token vocabulary the
        /// throwaway arrays alone were tens of MB of garbage per parse, and a load
        /// parses the header more than once.
        /// </summary>
        private byte[] _stringScratch = new byte[256];

        private static int ReadStringLength(HeaderReader reader)
        {
            ulong len = reader.ReadUInt64();
            if (len > int.MaxValue)
                throw new InvalidDataException($"GGUF string length {len} is out of range");
            return (int)len;
        }

        private const int StringsPerPiece = 16384, StringPieceBytes = 1 << 20;

        /// <summary>
        /// A long string array: this thread goes through its bytes once and hands them on, a piece of up to
        /// <see cref="StringsPerPiece"/> strings at a time, to workers that make the strings. Gemma 4's vocabulary and merges are
        /// 777K strings: finding them takes a tenth of the time making them does.
        /// </summary>
        private static string[] ReadStringsInPieces(HeaderReader reader, int count)
        {
            var values = new string[count];
            var pieces = new List<System.Threading.Tasks.Task>();
            for (int next = 0; next < count;)
            {
                int first = next, at = 0;
                var ends = new int[Math.Min(StringsPerPiece, count - first)];
                byte[] bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(StringPieceBytes / 4);
                for (; next < count && next - first < ends.Length && at < StringPieceBytes; next++)
                {
                    int length = ReadStringLength(reader);
                    if (bytes.Length - at < length)
                    {
                        if (length > reader.Length - reader.Position)
                            throw new InvalidDataException($"GGUF string length {length} runs past the end of the file");
                        byte[] larger = System.Buffers.ArrayPool<byte>.Shared.Rent((int)Math.Clamp(2L * bytes.Length, (long)at + length, Array.MaxLength));
                        Buffer.BlockCopy(bytes, 0, larger, 0, at);
                        System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
                        bytes = larger;
                    }
                    reader.ReadExactly(bytes.AsSpan(at, length));
                    ends[next - first] = at += length;
                }
                int made = next - first;
                byte[] filled = bytes;
                pieces.Add(System.Threading.Tasks.Task.Run(() =>
                {
                    for (int i = 0, from = 0; i < made; from = ends[i++])
                        values[first + i] = Encoding.UTF8.GetString(filled, from, ends[i] - from);
                    System.Buffers.ArrayPool<byte>.Shared.Return(filled);
                }));
            }
            System.Threading.Tasks.Task.WaitAll(pieces.ToArray());
            return values;
        }

        private string ReadString(HeaderReader reader)
        {
            int n = ReadStringLength(reader), len = n;
            if (n == 0)
                return string.Empty;
            if (_stringScratch.Length < n)
            {
                // Only a string longer than any before it grows the buffer, so only then is
                // its length checked against the file before it sizes the allocation.
                if (n > reader.Length - reader.Position)
                    throw new InvalidDataException($"GGUF string length {len} runs past the end of the file");
                _stringScratch = new byte[Math.Max(n, _stringScratch.Length * 2)];
            }
            reader.ReadExactly(_stringScratch.AsSpan(0, n));
            return Encoding.UTF8.GetString(_stringScratch, 0, n);
        }

        /// <summary>
        /// The header's values out of one buffer of the stream's bytes, read little-endian as GGUF stores them. A
        /// <see cref="BinaryReader"/> over the file's stream paid a stream call a value: Gemma 4's header (262,144 tokens with
        /// their scores and types, 6 MB) took 130-180 ms to parse on an EPYC 7443, and a start parses it three times (the
        /// checks before the load, the factory's probe, the model's own). Reads past the end of the file throw
        /// <see cref="EndOfStreamException"/>, as the stream's did.
        /// </summary>
        private sealed class HeaderReader
        {
            private readonly Stream _stream;
            private readonly byte[] _buffer = new byte[1 << 20];
            private long _bufferStart;
            private int _at, _end;

            public HeaderReader(Stream stream)
            {
                _stream = stream;
                Length = stream.Length;
                _bufferStart = stream.Position;
            }

            /// <summary>The file's length.</summary>
            public long Length { get; }

            /// <summary>Where the next value is read from.</summary>
            public long Position => _bufferStart + _at;

            /// <summary>At least <paramref name="count"/> bytes (at most a buffer) ready at <see cref="_at"/>.</summary>
            private void Need(int count)
            {
                if (_end - _at >= count) return;
                int kept = _end - _at;
                if (kept > 0) Buffer.BlockCopy(_buffer, _at, _buffer, 0, kept);
                _bufferStart += _at;
                _at = 0;
                _end = kept;
                while (_end < count)
                {
                    int read = _stream.Read(_buffer, _end, _buffer.Length - _end);
                    if (read <= 0) throw new EndOfStreamException();
                    _end += read;
                }
            }

            private ReadOnlySpan<byte> Take(int count)
            {
                Need(count);
                var span = new ReadOnlySpan<byte>(_buffer, _at, count);
                _at += count;
                return span;
            }

            public byte ReadByte() => Take(1)[0];
            public sbyte ReadSByte() => (sbyte)Take(1)[0];
            public ushort ReadUInt16() => BinaryPrimitives.ReadUInt16LittleEndian(Take(2));
            public short ReadInt16() => BinaryPrimitives.ReadInt16LittleEndian(Take(2));
            public uint ReadUInt32() => BinaryPrimitives.ReadUInt32LittleEndian(Take(4));
            public int ReadInt32() => BinaryPrimitives.ReadInt32LittleEndian(Take(4));
            public ulong ReadUInt64() => BinaryPrimitives.ReadUInt64LittleEndian(Take(8));
            public long ReadInt64() => BinaryPrimitives.ReadInt64LittleEndian(Take(8));
            public float ReadSingle() => BinaryPrimitives.ReadSingleLittleEndian(Take(4));
            public double ReadDouble() => BinaryPrimitives.ReadDoubleLittleEndian(Take(8));

            /// <summary>Continue at <paramref name="position"/> (at or past <see cref="Position"/>, inside the file).</summary>
            public void Seek(long position)
            {
                if (position < Position || position > Length)
                    throw new EndOfStreamException();
                long ahead = position - Position;
                if (ahead <= _end - _at)
                {
                    _at += (int)ahead;
                    return;
                }
                _stream.Position = position;
                _bufferStart = position;
                _at = _end = 0;
            }

            /// <summary>The next <paramref name="destination"/>.Length bytes: what the buffer holds, then the stream's.</summary>
            public void ReadExactly(Span<byte> destination)
            {
                while (!destination.IsEmpty)
                {
                    if (_at == _end)
                    {
                        // Nothing buffered: a read at least a buffer long goes straight to its destination.
                        if (destination.Length >= _buffer.Length)
                        {
                            int read = _stream.Read(destination);
                            if (read <= 0) throw new EndOfStreamException();
                            _bufferStart += _at + read;
                            _at = _end = 0;
                            destination = destination.Slice(read);
                            continue;
                        }
                        Need(1);
                    }
                    int count = Math.Min(destination.Length, _end - _at);
                    new ReadOnlySpan<byte>(_buffer, _at, count).CopyTo(destination);
                    _at += count;
                    destination = destination.Slice(count);
                }
            }
        }

        // ---------------------------------------------------------------- string arrays shared by a load's opens

        /// <summary>String arrays from this many values are kept for the next open of the same file.</summary>
        private const ulong SharedStringArrayMinimum = 4096;

        /// <summary>How long a kept array waits for the next open of its file.</summary>
        private static readonly TimeSpan SharedStringArrayLife = TimeSpan.FromSeconds(30);

        private static readonly Dictionary<(string Path, long Length, long WriteTicks, long Start), (string[] Values, long End, long KeptAt)> s_sharedStringArrays = new();

        /// <summary>The file as the shared arrays know it: its full path, length and last write (a file that changed is
        /// another file).</summary>
        private (string Path, long Length, long WriteTicks, long Start) SharedArrayKey(long start)
        {
            _identity ??= (Path.GetFullPath(_path), _stream.Length, File.GetLastWriteTimeUtc(_path).Ticks);
            return (_identity.Value.Path, _identity.Value.Length, _identity.Value.WriteTicks, start);
        }

        private (string Path, long Length, long WriteTicks)? _identity;

        /// <summary>
        /// A large string array (a vocabulary, its merges) that another open of this same file read within the last half
        /// minute: a copy of it (callers own what they are given) and where the array ends in the file. A model's start opens
        /// its file three times (the checks before the load, the factory's probe, the model's own), and Gemma 4's header holds
        /// 262,144 tokens and 514,653 merges: 777K strings made, and two or three collections, at every open (55-60 ms on an
        /// M5 Pro, 130-180 ms on an EPYC 7443), where a copy of the array is a millisecond.
        /// </summary>
        private bool TryTakeSharedStringArray(long start, ulong count, out string[]? values, out long end)
        {
            values = null;
            end = 0;
            long now = Environment.TickCount64;
            lock (s_sharedStringArrays)
            {
                if (!s_sharedStringArrays.TryGetValue(SharedArrayKey(start), out var kept)
                    || now - kept.KeptAt > (long)SharedStringArrayLife.TotalMilliseconds || (ulong)kept.Values.LongLength != count)
                    return false;
                values = (string[])kept.Values.Clone();
                end = kept.End;
                return true;
            }
        }

        private void KeepSharedStringArray(long start, long end, string[] values)
        {
            long now = Environment.TickCount64;
            lock (s_sharedStringArrays)
            {
                // What waited too long goes (the next open of that file reads its strings again), and a few files' arrays at
                // most wait at a time.
                List<(string, long, long, long)>? stale = null;
                foreach (var entry in s_sharedStringArrays)
                    if (now - entry.Value.KeptAt > (long)SharedStringArrayLife.TotalMilliseconds)
                        (stale ??= new()).Add(entry.Key);
                if (stale != null)
                    foreach (var key in stale) s_sharedStringArrays.Remove(key);
                if (s_sharedStringArrays.Count >= 8) s_sharedStringArrays.Clear();
                s_sharedStringArrays[SharedArrayKey(start)] = ((string[])values.Clone(), end, now);
                // Nothing may hold them for good: gone after their life even when no file is opened again.
                if (s_sharedStringArrayPurge == null)
                    s_sharedStringArrayPurge = new System.Threading.Timer(static _ => PurgeSharedStringArrays(), null,
                        SharedStringArrayLife + TimeSpan.FromSeconds(1), System.Threading.Timeout.InfiniteTimeSpan);
                else
                    s_sharedStringArrayPurge.Change(SharedStringArrayLife + TimeSpan.FromSeconds(1), System.Threading.Timeout.InfiniteTimeSpan);
            }
        }

        private static System.Threading.Timer? s_sharedStringArrayPurge;

        private static void PurgeSharedStringArrays()
        {
            long now = Environment.TickCount64;
            lock (s_sharedStringArrays)
            {
                List<(string, long, long, long)>? stale = null;
                foreach (var entry in s_sharedStringArrays)
                    if (now - entry.Value.KeptAt > (long)SharedStringArrayLife.TotalMilliseconds)
                        (stale ??= new()).Add(entry.Key);
                if (stale != null)
                    foreach (var key in stale) s_sharedStringArrays.Remove(key);
                if (s_sharedStringArrays.Count > 0)
                    s_sharedStringArrayPurge?.Change(SharedStringArrayLife, System.Threading.Timeout.InfiniteTimeSpan);
            }
        }

        /// <summary>Tests: the arrays waiting for another open of their file.</summary>
        internal static int SharedStringArraysForTests
        {
            get { lock (s_sharedStringArrays) return s_sharedStringArrays.Count; }
        }

        /// <summary>Tests: forget the waiting arrays (the next open of any file reads its strings).</summary>
        internal static void ForgetSharedStringArraysForTests()
        {
            lock (s_sharedStringArrays) s_sharedStringArrays.Clear();
        }

        private object ReadValue(HeaderReader reader, GgufValueType type)
        {
            switch (type)
            {
                case GgufValueType.Uint8: return reader.ReadByte();
                case GgufValueType.Int8: return reader.ReadSByte();
                case GgufValueType.Uint16: return reader.ReadUInt16();
                case GgufValueType.Int16: return reader.ReadInt16();
                case GgufValueType.Uint32: return reader.ReadUInt32();
                case GgufValueType.Int32: return reader.ReadInt32();
                case GgufValueType.Float32: return reader.ReadSingle();
                case GgufValueType.Bool: return reader.ReadByte() != 0;
                case GgufValueType.String: return ReadString(reader);
                case GgufValueType.Uint64: return reader.ReadUInt64();
                case GgufValueType.Int64: return reader.ReadInt64();
                case GgufValueType.Float64: return reader.ReadDouble();
                case GgufValueType.Array: return ReadArray(reader);
                default:
                    throw new NotSupportedException($"Unknown GGUF value type: {type}");
            }
        }

        private object ReadArray(HeaderReader reader)
        {
            var elemType = (GgufValueType)reader.ReadUInt32();
            ulong count = reader.ReadUInt64();
            // Every element takes at least this many bytes of the file (a string, its length),
            // so a count the rest of the file cannot hold is refused before the array is sized
            // from it.
            long elementBytes = elemType switch
            {
                GgufValueType.Uint8 or GgufValueType.Int8 or GgufValueType.Bool => 1,
                GgufValueType.Uint16 or GgufValueType.Int16 => 2,
                GgufValueType.Uint32 or GgufValueType.Int32 or GgufValueType.Float32 => 4,
                _ => 8,
            };
            if (count > (ulong)((reader.Length - reader.Position) / elementBytes))
                throw new InvalidDataException($"GGUF array of {count} {elemType} values runs past the end of the file");

            switch (elemType)
            {
                case GgufValueType.Uint32:
                {
                    var arr = new uint[count];
                    if (BitConverter.IsLittleEndian) reader.ReadExactly(MemoryMarshal.AsBytes(arr.AsSpan()));
                    else for (ulong i = 0; i < count; i++) arr[i] = reader.ReadUInt32();
                    return arr;
                }
                case GgufValueType.Int32:
                {
                    var arr = new int[count];
                    if (BitConverter.IsLittleEndian) reader.ReadExactly(MemoryMarshal.AsBytes(arr.AsSpan()));
                    else for (ulong i = 0; i < count; i++) arr[i] = reader.ReadInt32();
                    return arr;
                }
                case GgufValueType.Float32:
                {
                    var arr = new float[count];
                    if (BitConverter.IsLittleEndian) reader.ReadExactly(MemoryMarshal.AsBytes(arr.AsSpan()));
                    else for (ulong i = 0; i < count; i++) arr[i] = reader.ReadSingle();
                    return arr;
                }
                case GgufValueType.String:
                {
                    // A vocabulary or its merges, already read from this file a moment ago (the load's other opens of it):
                    // a copy of that array, the reader moved past the strings.
                    long arrayStart = reader.Position;
                    if (count >= SharedStringArrayMinimum && TryTakeSharedStringArray(arrayStart, count, out string[]? shared, out long arrayEnd))
                    {
                        reader.Seek(arrayEnd);
                        return shared!;
                    }
                    string[] arr;
                    if (count > StringsPerPiece) arr = ReadStringsInPieces(reader, checked((int)count));
                    else
                    {
                        arr = new string[count];
                        for (ulong i = 0; i < count; i++) arr[i] = ReadString(reader);
                    }
                    if (count >= SharedStringArrayMinimum) KeepSharedStringArray(arrayStart, reader.Position, arr);
                    return arr;
                }
                case GgufValueType.Uint8:
                {
                    var arr = new byte[count];
                    if (BitConverter.IsLittleEndian) reader.ReadExactly(MemoryMarshal.AsBytes(arr.AsSpan()));
                    else for (ulong i = 0; i < count; i++) arr[i] = reader.ReadByte();
                    return arr;
                }
                case GgufValueType.Int8:
                {
                    var arr = new sbyte[count];
                    if (BitConverter.IsLittleEndian) reader.ReadExactly(MemoryMarshal.AsBytes(arr.AsSpan()));
                    else for (ulong i = 0; i < count; i++) arr[i] = reader.ReadSByte();
                    return arr;
                }
                case GgufValueType.Uint16:
                {
                    var arr = new ushort[count];
                    if (BitConverter.IsLittleEndian) reader.ReadExactly(MemoryMarshal.AsBytes(arr.AsSpan()));
                    else for (ulong i = 0; i < count; i++) arr[i] = reader.ReadUInt16();
                    return arr;
                }
                case GgufValueType.Int16:
                {
                    var arr = new short[count];
                    if (BitConverter.IsLittleEndian) reader.ReadExactly(MemoryMarshal.AsBytes(arr.AsSpan()));
                    else for (ulong i = 0; i < count; i++) arr[i] = reader.ReadInt16();
                    return arr;
                }
                case GgufValueType.Uint64:
                {
                    var arr = new ulong[count];
                    if (BitConverter.IsLittleEndian) reader.ReadExactly(MemoryMarshal.AsBytes(arr.AsSpan()));
                    else for (ulong i = 0; i < count; i++) arr[i] = reader.ReadUInt64();
                    return arr;
                }
                case GgufValueType.Int64:
                {
                    var arr = new long[count];
                    if (BitConverter.IsLittleEndian) reader.ReadExactly(MemoryMarshal.AsBytes(arr.AsSpan()));
                    else for (ulong i = 0; i < count; i++) arr[i] = reader.ReadInt64();
                    return arr;
                }
                case GgufValueType.Float64:
                {
                    var arr = new double[count];
                    if (BitConverter.IsLittleEndian) reader.ReadExactly(MemoryMarshal.AsBytes(arr.AsSpan()));
                    else for (ulong i = 0; i < count; i++) arr[i] = reader.ReadDouble();
                    return arr;
                }
                case GgufValueType.Bool:
                {
                    var arr = new bool[count];
                    for (ulong i = 0; i < count; i++) arr[i] = reader.ReadByte() != 0;
                    return arr;
                }
                default:
                    throw new NotSupportedException($"Unknown array element type: {elemType}");
            }
        }

        /// <summary>What <see cref="Dispose"/> does once nothing holds the file (<see cref="Hold"/>).</summary>
        private unsafe void Close()
        {
            foreach (var shard in _shards)
                shard.Dispose();
            _shards.Clear();
            _tensorOwner.Clear();

            if (_lockedBase != null)
            {
                try { _ = munlock(_lockedBase, (nuint)_lockedLength); } catch { }
                _lockedBase = null;
                _lockedLength = 0;
            }
            foreach (var (address, length) in _lockedRanges)
            {
                try { _ = munlock((void*)address, length); } catch { }
            }
            _lockedRanges.Clear();
            if (_mappedPointerAcquired && _mappedView != null)
            {
                _mappedView.SafeMemoryMappedViewHandle.ReleasePointer();
                _mappedPointerAcquired = false;
                _mappedBase = null;
            }

            _mappedView?.Dispose();
            _mappedView = null;
            _mappedFile?.Dispose();
            _mappedFile = null;
            DisposeReadHandles();
            _stream?.Dispose();
            _stream = null!;
        }

        private unsafe void EnsureMappedView()
        {
            if (_mappedBase != null)
                return;

            if (_mappedFile == null)
            {
                // Keep parsing, mapped pointers and positional uploads on the
                // same opened inode, including if its path is replaced later.
                _mappedFile = MemoryMappedFile.CreateFromFile(_stream, null, 0, MemoryMappedFileAccess.Read,
                    HandleInheritability.None, leaveOpen: true);
            }
            _mappedView ??= _mappedFile.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);

            byte* viewPtr = null;
            _mappedView.SafeMemoryMappedViewHandle.AcquirePointer(ref viewPtr);
            viewPtr += _mappedView.PointerOffset;
            _mappedBase = viewPtr;
            _mappedPointerAcquired = true;
            lock (_mappingsMade) _mappingsMade.Add(((IntPtr)viewPtr, _stream.Length));
        }

        // Every view this file mapped, kept after it is unmapped: device copies keyed by its addresses may outlive it.
        private readonly List<(IntPtr Base, long Length)> _mappingsMade = new();

        /// <summary>The address ranges this file and its shards have mapped (still mapped or not), without mapping
        /// anything: the host memory whose GGML device copies its owner releases with its own.</summary>
        public IReadOnlyList<(IntPtr Base, long Length)> MappingsMade()
        {
            var made = new List<(IntPtr, long)>();
            lock (_mappingsMade) made.AddRange(_mappingsMade);
            foreach (var shard in _shards)
                lock (shard._mappingsMade) made.AddRange(shard._mappingsMade);
            return made;
        }
    }
}
