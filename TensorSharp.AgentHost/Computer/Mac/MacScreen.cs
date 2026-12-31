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
using System.Runtime.InteropServices;
using System.Threading;

namespace TensorSharp.AgentHost.Computer.Mac
{
    /// <summary>Pictures of the screen, by ScreenCaptureKit where it can picture a part of it (macOS 15.2), by Core Graphics before.</summary>
    internal static unsafe class MacScreen
    {
        private const string CG = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", ObjC = "/usr/lib/libobjc.A.dylib";

        // The most pixels a picture is read with: enough to scale it down well.
        private const double MaxPixels = 4_000_000;

        [DllImport(ObjC)] private static extern IntPtr objc_getClass(string name);
        [DllImport(ObjC)] private static extern IntPtr sel_registerName(string name);
        [DllImport(ObjC)] private static extern IntPtr objc_autoreleasePoolPush();
        [DllImport(ObjC)] private static extern void objc_autoreleasePoolPop(IntPtr pool);
        [DllImport(ObjC)] private static extern IntPtr class_getClassMethod(IntPtr type, IntPtr selector);
        [DllImport(ObjC, EntryPoint = "objc_msgSend")] private static extern void Send(IntPtr target, IntPtr selector, CGRect area, Block* completion);
        [DllImport(CG)] private static extern nuint CGImageGetWidth(IntPtr image);
        [DllImport(CG)] private static extern nuint CGImageGetHeight(IntPtr image);
        [DllImport(CG)] private static extern IntPtr CGColorSpaceCreateDeviceRGB();
        [DllImport(CG)] private static extern IntPtr CGBitmapContextCreate(byte* data, nuint width, nuint height, nuint bits, nuint bytesPerRow, IntPtr colors, uint format);
        [DllImport(CG)] private static extern void CGContextSetInterpolationQuality(IntPtr context, int quality);
        [DllImport(CG)] private static extern void CGContextDrawImage(IntPtr context, CGRect area, IntPtr image);

        /// <summary>All displays together.</summary>
        public static ScreenRect Whole
        {
            get
            {
                const int Most = 16;
                uint* displays = stackalloc uint[Most];
                uint count = 0;
                MacNative.CGGetActiveDisplayList(Most, displays, &count);
                ScreenRect all = default;
                for (int i = 0; i < count; i++)
                {
                    ScreenRect one = MacNative.CGDisplayBounds(displays[i]).Rounded;
                    int x = Math.Min(all.X, one.X), y = Math.Min(all.Y, one.Y);
                    all = new ScreenRect(x, y, Math.Max(all.Right, one.Right) - x, Math.Max(all.Bottom, one.Bottom) - y);
                }
                return all;
            }
        }

        /// <summary>What the screen shows of an area given in points.</summary>
        public static Picture Capture(ScreenRect area, CancellationToken cancellationToken)
        {
            var rectangle = new CGRect(area.X, area.Y, area.Width, area.Height);
            IntPtr image = FromScreenCaptureKit(rectangle, cancellationToken);
            const uint OnScreenOnly = 1, AllWindows = 0, BestResolution = 1 << 3;
            if (image == IntPtr.Zero && MacNative.CGWindowListCreateImage != null)
                image = MacNative.CGWindowListCreateImage(rectangle, OnScreenOnly, AllWindows, BestResolution);
            if (image == IntPtr.Zero)
                throw new ComputerException("macOS gave no picture of the screen.");
            try
            {
                return Pixels(image);
            }
            finally
            {
                MacNative.CFRelease(image);
            }
        }

        /// <summary>The pixels of an image, scaled down when there are very many.</summary>
        internal static Picture Pixels(IntPtr image)
        {
            double pixels = (double)CGImageGetWidth(image) * CGImageGetHeight(image), scale = Math.Min(1, Math.Sqrt(MaxPixels / Math.Max(1, pixels)));
            int width = Math.Max(1, (int)(CGImageGetWidth(image) * scale)), height = Math.Max(1, (int)(CGImageGetHeight(image) * scale));
            const uint RedGreenBlueUnused = 5;
            const int High = 3;
            var data = new byte[width * height * 4];
            IntPtr colors = CGColorSpaceCreateDeviceRGB();
            fixed (byte* to = data)
            {
                IntPtr context = CGBitmapContextCreate(to, (nuint)width, (nuint)height, 8, (nuint)width * 4, colors, RedGreenBlueUnused);
                CGContextSetInterpolationQuality(context, High);
                CGContextDrawImage(context, new CGRect(0, 0, width, height), image);
                MacNative.CFRelease(context);
            }
            MacNative.CFRelease(colors);
            var rgb = new byte[width * height * 3];
            for (int from = 0, at = 0; from < data.Length; from += 4)
            {
                rgb[at++] = data[from];
                rgb[at++] = data[from + 1];
                rgb[at++] = data[from + 2];
            }
            return new Picture(width, height, rgb);
        }

        // ------------------------------------------------------------------ ScreenCaptureKit

        // An Objective-C block, which is what the framework hands its result to, as the compiler lays one out.
        [StructLayout(LayoutKind.Sequential)]
        internal struct Block
        {
            public IntPtr Isa;
            public int Flags, Reserved;
            public delegate* unmanaged<Block*, IntPtr, IntPtr, void> Invoke;
            public BlockDescriptor* Descriptor;
            public IntPtr Answer;
        }

        [StructLayout(LayoutKind.Sequential)]
        internal struct BlockDescriptor
        {
            public nuint Reserved, Size;
            public byte* Signature;
        }

        private sealed class Answer
        {
            public readonly ManualResetEventSlim Done = new();
            public IntPtr Image;
        }

        // The framework lets go of a block some time after it has called it, so each is freed after the next one's answer.
        private static IntPtr _answered;

        /// <summary>A block that calls <paramref name="invoke"/>, made as a global one, which is never copied.</summary>
        internal static Block* CreateBlock(delegate* unmanaged<Block*, IntPtr, IntPtr, void> invoke, ReadOnlySpan<byte> signature, IntPtr answer)
        {
            const int IsGlobal = 1 << 28, HasSignature = 1 << 30;
            var block = (Block*)NativeMemory.AllocZeroed((nuint)(sizeof(Block) + sizeof(BlockDescriptor) + signature.Length + 1));
            var descriptor = (BlockDescriptor*)(block + 1);
            descriptor->Size = (nuint)sizeof(Block);
            descriptor->Signature = (byte*)(descriptor + 1);
            signature.CopyTo(new Span<byte>(descriptor->Signature, signature.Length));
            block->Isa = NativeLibrary.GetExport(NativeLibrary.Load("/usr/lib/libSystem.B.dylib"), "_NSConcreteGlobalBlock");
            block->Flags = IsGlobal | HasSignature;
            block->Invoke = invoke;
            block->Descriptor = descriptor;
            block->Answer = answer;
            return block;
        }

        // Zero when this system's framework cannot picture an area, or gives none.
        private static IntPtr FromScreenCaptureKit(CGRect area, CancellationToken cancellationToken)
        {
            if (!NativeLibrary.TryLoad("/System/Library/Frameworks/ScreenCaptureKit.framework/ScreenCaptureKit", out _)
                || objc_getClass("SCScreenshotManager") is var manager && manager == IntPtr.Zero
                || sel_registerName("captureImageInRect:completionHandler:") is var capture && class_getClassMethod(manager, capture) == IntPtr.Zero)
                return IntPtr.Zero;
            MacNative.CGMainDisplayID();  // connects this process to the window server, which the framework expects
            var answer = new Answer();
            var handle = GCHandle.Alloc(answer);
            Block* block = CreateBlock(&Received, "v24@?0^{CGImage=}8@\"NSError\"16"u8, GCHandle.ToIntPtr(handle));
            IntPtr pool = objc_autoreleasePoolPush();
            try
            {
                Send(manager, capture, area, block);
            }
            finally
            {
                objc_autoreleasePoolPop(pool);
            }
            if (!answer.Done.Wait(TimeSpan.FromSeconds(10), cancellationToken))
                throw new ComputerException("macOS gave no picture of the screen within 10 seconds. Try once more, or do without it.");
            handle.Free();
            NativeMemory.Free((void*)Interlocked.Exchange(ref _answered, (IntPtr)block));
            return answer.Image;
        }

        [UnmanagedCallersOnly]
        private static void Received(Block* block, IntPtr image, IntPtr error)
        {
            var answer = (Answer)GCHandle.FromIntPtr(block->Answer).Target!;
            answer.Image = image == IntPtr.Zero ? image : MacNative.CFRetain(image);
            answer.Done.Set();
        }
    }
}
