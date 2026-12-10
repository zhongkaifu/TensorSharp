// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.GGML
{
    /// <summary>
    /// A whole-layer stage's output a GGML plan left on its device (<see cref="TensorSharp.Graph.IGraphStageOutputs"/>): only a
    /// name for it (the plan's graph and output) that <see cref="GgmlGraphExecutor.HandOff"/> copies to the next stage's device.
    /// It has no host values: a host read of it is a bug.
    /// </summary>
    internal sealed class GgmlKeptOutputStorage : Storage
    {
        public GgmlKeptOutputStorage(IAllocator allocator, GgmlGraph graph, int output, long elementCount)
            : base(allocator, DType.Float32, elementCount)
        {
            Graph = graph;
            Output = output;
        }

        public GgmlGraph Graph { get; }

        public int Output { get; }

        protected override void Destroy() { }

        private static NotSupportedException OnDevice()
            => new("a GGML stage output kept on its device has no host values (it is handed to the next stage's device)");

        public override string LocationDescription() => "GGML kept output";
        public override IntPtr PtrAtElement(long index) => throw OnDevice();
        public override int[] GetElementsAsInt(long index, int length) => throw OnDevice();
        public override void SetElementsAsInt(long index, int[] value) => throw OnDevice();
        public override float GetElementAsFloat(long index) => throw OnDevice();
        public override float[] GetElementsAsFloat(long index, int length) => throw OnDevice();
        public override void SetElementAsFloat(long index, float value) => throw OnDevice();
        public override void SetElementsAsFloat(long index, float[] value) => throw OnDevice();
        public override void SetElementsAsHalf(long index, half[] value) => throw OnDevice();
        public override void CopyToStorage(long storageIndex, IntPtr src, long byteCount) => throw OnDevice();
        public override void CopyFromStorage(IntPtr dst, long storageIndex, long byteCount) => throw OnDevice();
    }

    /// <summary>
    /// Rows handed to a stage's device (<see cref="GgmlGraphExecutor.HandOff"/>): a host tensor whose bytes stand for the device
    /// copy. A graph input naming these bytes copies the device rows into the input on the device (the native registry); a host
    /// read first brings the rows down (and the bytes then stand for themselves).
    /// </summary>
    public sealed class GgmlHandedRowsStorage : GgmlStorage
    {
        private IntPtr _rows;

        public GgmlHandedRowsStorage(GgmlAllocator allocator, long elementCount, IntPtr rows)
            : base(allocator, allocator.Context, DType.Float32, elementCount)
        {
            _rows = rows;
            if (GgmlNative.TSGgml_DeviceRowsRegister(rows, PtrAtElement(0)) == 0)
            {
                GgmlNative.TSGgml_DeviceRowsFree(rows);
                _rows = IntPtr.Zero;
                throw new InvalidOperationException("ggml device rows could not be registered");
            }
        }

        /// <summary>Whether the rows are still only on the device (no host read brought them down).</summary>
        public bool OnDevice => _rows != IntPtr.Zero;

        public override void EnsureHostReadable()
        {
            Release(download: true);
            base.EnsureHostReadable();
        }

        protected override void Destroy()
        {
            Release(download: false);
            base.Destroy();
        }

        private void Release(bool download)
        {
            IntPtr rows = _rows;
            if (rows == IntPtr.Zero) return;
            _rows = IntPtr.Zero;
            GgmlNative.TSGgml_DeviceRowsUnregister(PtrAtElement(0));
            try
            {
                if (download && GgmlNative.TSGgml_DeviceRowsDownload(rows, PtrAtElement(0), ByteLength) == 0)
                    throw new InvalidOperationException("ggml handed rows could not be read back: " + GgmlBasicOps.LastNativeError());
            }
            finally
            {
                GgmlNative.TSGgml_DeviceRowsFree(rows);
            }
        }
    }
}
