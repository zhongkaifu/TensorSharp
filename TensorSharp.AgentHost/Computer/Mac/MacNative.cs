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
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;

namespace TensorSharp.AgentHost.Computer.Mac
{
    /// <summary>A place on the screen in points, from the upper left corner of the main display.</summary>
    internal readonly record struct CGPoint(double X, double Y);

    internal readonly record struct CGSize(double Width, double Height);

    internal readonly record struct CGRect(double X, double Y, double Width, double Height)
    {
        public ScreenRect Rounded => new((int)Math.Round(X), (int)Math.Round(Y), (int)Math.Round(Width), (int)Math.Round(Height));
    }

    internal readonly record struct CFRange(nint Location, nint Length);

    /// <summary>
    /// The functions of macOS the desktop uses. Those a phone does not have are looked up by name when the class is
    /// first used, not imported: the app's build for iOS would look for them there.
    /// </summary>
    internal static unsafe class MacNative
    {
        private const string CF = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation";

        // Core Graphics is a part of it.
        private static readonly IntPtr Services = NativeLibrary.Load("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices");

        private static IntPtr Find(string name) => NativeLibrary.GetExport(Services, name);

        private static IntPtr FindIfThere(string name) => NativeLibrary.TryGetExport(Services, name, out IntPtr address) ? address : IntPtr.Zero;

        // ------------------------------------------------------------------ accessibility

        public static readonly delegate* unmanaged<byte> AXIsProcessTrusted = (delegate* unmanaged<byte>)Find("AXIsProcessTrusted");
        public static readonly delegate* unmanaged<IntPtr, byte> AXIsProcessTrustedWithOptions = (delegate* unmanaged<IntPtr, byte>)Find("AXIsProcessTrustedWithOptions");
        public static readonly delegate* unmanaged<int, IntPtr> AXUIElementCreateApplication = (delegate* unmanaged<int, IntPtr>)Find("AXUIElementCreateApplication");
        public static readonly delegate* unmanaged<IntPtr> AXUIElementCreateSystemWide = (delegate* unmanaged<IntPtr>)Find("AXUIElementCreateSystemWide");
        public static readonly delegate* unmanaged<IntPtr, float, int> AXUIElementSetMessagingTimeout = (delegate* unmanaged<IntPtr, float, int>)Find("AXUIElementSetMessagingTimeout");
        public static readonly delegate* unmanaged<IntPtr, int*, int> AXUIElementGetPid = (delegate* unmanaged<IntPtr, int*, int>)Find("AXUIElementGetPid");
        public static readonly delegate* unmanaged<IntPtr, IntPtr, IntPtr*, int> AXUIElementCopyAttributeValue =
            (delegate* unmanaged<IntPtr, IntPtr, IntPtr*, int>)Find("AXUIElementCopyAttributeValue");
        public static readonly delegate* unmanaged<IntPtr, IntPtr, uint, IntPtr*, int> AXUIElementCopyMultipleAttributeValues =
            (delegate* unmanaged<IntPtr, IntPtr, uint, IntPtr*, int>)Find("AXUIElementCopyMultipleAttributeValues");
        public static readonly delegate* unmanaged<IntPtr, IntPtr, nint, nint, IntPtr*, int> AXUIElementCopyAttributeValues =
            (delegate* unmanaged<IntPtr, IntPtr, nint, nint, IntPtr*, int>)Find("AXUIElementCopyAttributeValues");
        public static readonly delegate* unmanaged<IntPtr, IntPtr, nint*, int> AXUIElementGetAttributeValueCount =
            (delegate* unmanaged<IntPtr, IntPtr, nint*, int>)Find("AXUIElementGetAttributeValueCount");
        public static readonly delegate* unmanaged<IntPtr, IntPtr, IntPtr, IntPtr*, int> AXUIElementCopyParameterizedAttributeValue =
            (delegate* unmanaged<IntPtr, IntPtr, IntPtr, IntPtr*, int>)Find("AXUIElementCopyParameterizedAttributeValue");
        public static readonly delegate* unmanaged<IntPtr, IntPtr, byte*, int> AXUIElementIsAttributeSettable =
            (delegate* unmanaged<IntPtr, IntPtr, byte*, int>)Find("AXUIElementIsAttributeSettable");
        public static readonly delegate* unmanaged<IntPtr, IntPtr, IntPtr, int> AXUIElementSetAttributeValue =
            (delegate* unmanaged<IntPtr, IntPtr, IntPtr, int>)Find("AXUIElementSetAttributeValue");
        public static readonly delegate* unmanaged<IntPtr, IntPtr, int> AXUIElementPerformAction = (delegate* unmanaged<IntPtr, IntPtr, int>)Find("AXUIElementPerformAction");
        public static readonly delegate* unmanaged<IntPtr, float, float, IntPtr*, int> AXUIElementCopyElementAtPosition =
            (delegate* unmanaged<IntPtr, float, float, IntPtr*, int>)Find("AXUIElementCopyElementAtPosition");
        private static readonly delegate* unmanaged<int, void*, IntPtr> AXValueCreate = (delegate* unmanaged<int, void*, IntPtr>)Find("AXValueCreate");
        private static readonly delegate* unmanaged<IntPtr, int> AXValueGetType = (delegate* unmanaged<IntPtr, int>)Find("AXValueGetType");
        private static readonly delegate* unmanaged<IntPtr, int, void*, byte> AXValueGetValue = (delegate* unmanaged<IntPtr, int, void*, byte>)Find("AXValueGetValue");

        /// <summary>The number of an element's window in the list of windows. Not in Apple's headers, but what every window manager for the Mac uses; null when there is none.</summary>
        public static readonly delegate* unmanaged<IntPtr, uint*, int> AXUIElementGetWindow = (delegate* unmanaged<IntPtr, uint*, int>)FindIfThere("_AXUIElementGetWindow");

        // Since macOS 27.3 a program may be allowed to use some programs and not others.
        public static readonly IntPtr TargetOption = Constant("kAXTrustedCheckOptionTargetBundleIdentifier"), AllTargets = Constant("kAXTrustedCheckTargetAllApplications"),
            PromptOption = Constant("kAXTrustedCheckOptionPrompt");

        private static IntPtr Constant(string name) => FindIfThere(name) is var address && address != IntPtr.Zero ? *(IntPtr*)address : IntPtr.Zero;

        // ------------------------------------------------------------------ windows, events and pictures

        public static readonly delegate* unmanaged<uint, uint, IntPtr> CGWindowListCopyWindowInfo = (delegate* unmanaged<uint, uint, IntPtr>)Find("CGWindowListCopyWindowInfo");
        public static readonly delegate* unmanaged<CGRect, uint, uint, uint, IntPtr> CGWindowListCreateImage =
            (delegate* unmanaged<CGRect, uint, uint, uint, IntPtr>)FindIfThere("CGWindowListCreateImage");
        public static readonly delegate* unmanaged<IntPtr> CGSessionCopyCurrentDictionary = (delegate* unmanaged<IntPtr>)Find("CGSessionCopyCurrentDictionary");
        public static readonly delegate* unmanaged<uint> CGMainDisplayID = (delegate* unmanaged<uint>)Find("CGMainDisplayID");
        public static readonly delegate* unmanaged<uint, uint*, uint*, int> CGGetActiveDisplayList = (delegate* unmanaged<uint, uint*, uint*, int>)Find("CGGetActiveDisplayList");
        public static readonly delegate* unmanaged<uint, CGRect> CGDisplayBounds = (delegate* unmanaged<uint, CGRect>)Find("CGDisplayBounds");
        public static readonly delegate* unmanaged<byte> CGPreflightScreenCaptureAccess = (delegate* unmanaged<byte>)Find("CGPreflightScreenCaptureAccess");
        public static readonly delegate* unmanaged<byte> CGRequestScreenCaptureAccess = (delegate* unmanaged<byte>)Find("CGRequestScreenCaptureAccess");
        public static readonly delegate* unmanaged<int, IntPtr> CGEventSourceCreate = (delegate* unmanaged<int, IntPtr>)Find("CGEventSourceCreate");
        public static readonly delegate* unmanaged<IntPtr, ushort, byte, IntPtr> CGEventCreateKeyboardEvent =
            (delegate* unmanaged<IntPtr, ushort, byte, IntPtr>)Find("CGEventCreateKeyboardEvent");
        public static readonly delegate* unmanaged<IntPtr, uint, CGPoint, uint, IntPtr> CGEventCreateMouseEvent =
            (delegate* unmanaged<IntPtr, uint, CGPoint, uint, IntPtr>)Find("CGEventCreateMouseEvent");
        public static readonly delegate* unmanaged<IntPtr, uint, uint, int, int, int, IntPtr> CGEventCreateScrollWheelEvent2 =
            (delegate* unmanaged<IntPtr, uint, uint, int, int, int, IntPtr>)Find("CGEventCreateScrollWheelEvent2");
        public static readonly delegate* unmanaged<IntPtr, nint, char*, void> CGEventKeyboardSetUnicodeString =
            (delegate* unmanaged<IntPtr, nint, char*, void>)Find("CGEventKeyboardSetUnicodeString");
        public static readonly delegate* unmanaged<IntPtr, ulong> CGEventGetFlags = (delegate* unmanaged<IntPtr, ulong>)Find("CGEventGetFlags");
        public static readonly delegate* unmanaged<IntPtr, ulong, void> CGEventSetFlags = (delegate* unmanaged<IntPtr, ulong, void>)Find("CGEventSetFlags");
        public static readonly delegate* unmanaged<IntPtr, uint, long, void> CGEventSetIntegerValueField =
            (delegate* unmanaged<IntPtr, uint, long, void>)Find("CGEventSetIntegerValueField");
        public static readonly delegate* unmanaged<uint, IntPtr, void> CGEventPost = (delegate* unmanaged<uint, IntPtr, void>)Find("CGEventPost");

        // The front process without AppKit, whose own answer follows an event loop this process may not run.
        private static readonly delegate* unmanaged<ulong*, int> GetFrontProcess = (delegate* unmanaged<ulong*, int>)FindIfThere("GetFrontProcess");
        private static readonly delegate* unmanaged<ulong*, int*, int> GetProcessPID = (delegate* unmanaged<ulong*, int*, int>)FindIfThere("GetProcessPID");

        /// <summary>The process whose menu bar shows and whose windows get the keyboard; 0 when unknown.</summary>
        public static int FrontProcess()
        {
            ulong serial = 0;
            int pid = 0;
            return GetFrontProcess != null && GetProcessPID != null && GetFrontProcess(&serial) == 0 && GetProcessPID(&serial, &pid) == 0 ? pid : 0;
        }

        // ------------------------------------------------------------------ values

        [DllImport(CF)] public static extern void CFRelease(IntPtr value);
        [DllImport(CF)] public static extern IntPtr CFRetain(IntPtr value);
        [DllImport(CF)] public static extern nuint CFHash(IntPtr value);
        [DllImport(CF)] public static extern byte CFEqual(IntPtr one, IntPtr other);
        [DllImport(CF)] private static extern nuint CFGetTypeID(IntPtr value);
        [DllImport(CF)] private static extern IntPtr CFCopyTypeIDDescription(nuint type);
        [DllImport(CF)] private static extern IntPtr CFStringCreateWithCharacters(IntPtr allocator, char* characters, nint length);
        [DllImport(CF)] private static extern nint CFStringGetLength(IntPtr text);
        [DllImport(CF)] private static extern void CFStringGetCharacters(IntPtr text, CFRange range, char* characters);
        [DllImport(CF)] private static extern IntPtr CFAttributedStringGetString(IntPtr text);
        [DllImport(CF)] private static extern byte CFBooleanGetValue(IntPtr value);
        [DllImport(CF)] private static extern byte CFNumberGetValue(IntPtr value, nint type, void* number);
        [DllImport(CF)] private static extern double CFDateGetAbsoluteTime(IntPtr date);
        [DllImport(CF)] private static extern IntPtr CFURLGetString(IntPtr url);
        [DllImport(CF)] private static extern nint CFArrayGetCount(IntPtr array);
        [DllImport(CF)] private static extern IntPtr CFArrayGetValueAtIndex(IntPtr array, nint index);
        [DllImport(CF)] private static extern IntPtr CFArrayCreate(IntPtr allocator, IntPtr* values, nint count, IntPtr callbacks);
        [DllImport(CF)] private static extern IntPtr CFDictionaryCreate(IntPtr allocator, IntPtr* keys, IntPtr* values, nint count, IntPtr keyCallbacks, IntPtr valueCallbacks);
        [DllImport(CF)] private static extern nint CFDictionaryGetCount(IntPtr dictionary);
        [DllImport(CF)] private static extern void CFDictionaryGetKeysAndValues(IntPtr dictionary, IntPtr* keys, IntPtr* values);

        private static readonly IntPtr Foundation = NativeLibrary.Load(CF);

        private static readonly IntPtr ArrayCallbacks = NativeLibrary.GetExport(Foundation, "kCFTypeArrayCallBacks"),
            KeyCallbacks = NativeLibrary.GetExport(Foundation, "kCFTypeDictionaryKeyCallBacks"), ValueCallbacks = NativeLibrary.GetExport(Foundation, "kCFTypeDictionaryValueCallBacks");

        public static readonly IntPtr True = *(IntPtr*)NativeLibrary.GetExport(Foundation, "kCFBooleanTrue"), False = *(IntPtr*)NativeLibrary.GetExport(Foundation, "kCFBooleanFalse");

        private const nint NumberIsDouble = 13;

        private static readonly Dictionary<nuint, string> Types = new();

        // The kinds of values are numbered when their libraries load; their names say what they are.
        private static string TypeOf(IntPtr value)
        {
            nuint type = CFGetTypeID(value);
            lock (Types)
            {
                if (!Types.TryGetValue(type, out string? name))
                {
                    IntPtr description = CFCopyTypeIDDescription(type);
                    Types[type] = name = Text(description);
                    CFRelease(description);
                }
                return name;
            }
        }

        private static string Text(IntPtr text)
        {
            nint length = CFStringGetLength(text);
            return length == 0 ? "" : string.Create((int)length, text, static (characters, from) =>
            {
                fixed (char* to = characters)
                    CFStringGetCharacters(from, new CFRange(0, characters.Length), to);
            });
        }

        /// <summary>A string for a native call. The caller releases it.</summary>
        public static IntPtr CreateString(string text)
        {
            fixed (char* characters = text)
                return CFStringCreateWithCharacters(IntPtr.Zero, characters, text.Length);
        }

        /// <summary>An array of native values, which it retains. The caller releases it.</summary>
        public static IntPtr CreateArray(ReadOnlySpan<IntPtr> values)
        {
            fixed (IntPtr* items = values)
                return CFArrayCreate(IntPtr.Zero, items, values.Length, ArrayCallbacks);
        }

        /// <summary>A dictionary of one entry. The caller releases it.</summary>
        public static IntPtr CreateDictionary(IntPtr key, IntPtr value) => CFDictionaryCreate(IntPtr.Zero, &key, &value, 1, KeyCallbacks, ValueCallbacks);

        /// <summary>A value of .NET's for a native call. The caller releases it.</summary>
        public static IntPtr Create(object value)
        {
            switch (value)
            {
                case string text:
                    return CreateString(text);
                case bool flag:
                    return CFRetain(flag ? True : False);
                case CGPoint point:
                    return AXValueCreate(1, &point);
                case CFRange range:
                    return AXValueCreate(4, &range);
                default:
                    throw new ArgumentException(value.GetType().Name, nameof(value));
            }
        }

        /// <summary>
        /// A native value as string, bool, double, <see cref="DateTime"/>, <see cref="CGPoint"/>, <see cref="CGSize"/>,
        /// <see cref="CGRect"/>, <see cref="CFRange"/>, <see cref="AxElement"/>, or an array or a dictionary of them; null for any
        /// other. The caller keeps the native one.
        /// </summary>
        public static object? Read(IntPtr value)
        {
            if (value == IntPtr.Zero)
                return null;
            switch (TypeOf(value))
            {
                case "CFString":
                    return Text(value);
                case "CFAttributedString":
                    return Text(CFAttributedStringGetString(value));
                case "CFBoolean":
                    return CFBooleanGetValue(value) != 0;
                case "CFNumber":
                    double number;
                    CFNumberGetValue(value, NumberIsDouble, &number);
                    return number;
                case "CFDate":
                    return new DateTime(2001, 1, 1, 0, 0, 0, DateTimeKind.Utc).AddSeconds(CFDateGetAbsoluteTime(value)).ToLocalTime();
                case "CFURL":
                    return Text(CFURLGetString(value));
                case "CFArray":
                    var items = new object?[CFArrayGetCount(value)];
                    for (int i = 0; i < items.Length; i++)
                        items[i] = Read(CFArrayGetValueAtIndex(value, i));
                    return items;
                case "CFDictionary":
                    int count = (int)CFDictionaryGetCount(value);
                    IntPtr[] keys = new IntPtr[count], values = new IntPtr[count];
                    fixed (IntPtr* k = keys, v = values)
                        CFDictionaryGetKeysAndValues(value, k, v);
                    return keys.Zip(values).Where(pair => Read(pair.First) is string).ToDictionary(pair => (string)Read(pair.First)!, pair => Read(pair.Second));
                case "AXUIElement":
                    return new MacElement(CFRetain(value));
                case "AXValue":
                    return ReadAccessibilityValue(value);
                default:
                    return null;
            }
        }

        private static object? ReadAccessibilityValue(IntPtr value)
        {
            int type = AXValueGetType(value);
            var numbers = default(CGRect);  // the largest of them
            if (type is < 1 or > 4 || AXValueGetValue(value, type, &numbers) == 0)
                return null;  // an error in the place of a value
            return type switch
            {
                1 => *(CGPoint*)&numbers, 2 => *(CGSize*)&numbers, 3 => numbers, _ => *(CFRange*)&numbers,
            };
        }

        /// <summary>As <see cref="Read"/>, and release the native value.</summary>
        public static object? Take(IntPtr value)
        {
            if (value == IntPtr.Zero)
                return null;
            try
            {
                return Read(value);
            }
            finally
            {
                CFRelease(value);
            }
        }
    }
}
