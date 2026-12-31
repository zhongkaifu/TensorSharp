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
using System.Collections.Concurrent;
using System.Linq;

namespace TensorSharp.AgentHost.Computer.Mac
{
    /// <summary>macOS does not let this process use the program: its user decides that for each program, or for all of them.</summary>
    internal sealed class AxRefusedException : Exception;

    /// <summary>
    /// An element of a program's user interface as macOS's accessibility interface gives it. What its attributes hold
    /// comes as <see cref="MacNative.Read"/> says; null stands for none, and for all that is asked of an element that is
    /// gone. Every method throws <see cref="TimeoutException"/> when the program does not answer, and
    /// <see cref="AxRefusedException"/>.
    /// </summary>
    internal abstract class AxElement
    {
        /// <summary>The process it belongs to.</summary>
        public abstract int Pid { get; }

        public abstract object?[] Get(params string[] attributes);

        public object? Get(string attribute) => Get([attribute])[0];

        /// <summary>A part of an attribute that holds elements.</summary>
        public abstract AxElement[] List(string attribute, int from, int count);

        /// <summary>How many elements an attribute holds.</summary>
        public abstract int Count(string attribute);

        /// <summary>A part of a text element's text.</summary>
        public abstract string? Text(int from, int length);

        public abstract bool CanSet(string attribute);

        public abstract bool Set(string attribute, object value);

        public abstract bool Perform(string action);
    }

    internal sealed unsafe class MacElement : AxElement
    {
        // For an action the program may be at for as long as a dialog or a menu it opened is there.
        private const float ActionSeconds = 0.7f;

        private static readonly ConcurrentDictionary<string, IntPtr> Names = new(StringComparer.Ordinal);

        private readonly IntPtr _element;

        /// <param name="element">The native element, which this object releases.</param>
        public MacElement(IntPtr element) => _element = element;

        ~MacElement() => MacNative.CFRelease(_element);

        public static MacElement Application(int pid) => new(MacNative.AXUIElementCreateApplication(pid));

        /// <summary>What is at a point of the screen; null when nothing says so.</summary>
        /// <param name="within">Only in this application.</param>
        public static MacElement? At(double x, double y, MacElement? within = null)
        {
            within ??= new MacElement(MacNative.AXUIElementCreateSystemWide());
            IntPtr found;
            bool ok = Check(MacNative.AXUIElementCopyElementAtPosition(within._element, (float)x, (float)y, &found));
            GC.KeepAlive(within);
            return ok && found != IntPtr.Zero ? new MacElement(found) : null;
        }

        /// <summary>What has the keyboard, in whichever program; null when nothing says so.</summary>
        public static MacElement? WithKeyboard()
        {
            var system = new MacElement(MacNative.AXUIElementCreateSystemWide());
            IntPtr found;
            bool ok = Check(MacNative.AXUIElementCopyAttributeValue(system._element, Name("AXFocusedUIElement"), &found));
            GC.KeepAlive(system);
            return ok && found != IntPtr.Zero ? new MacElement(found) : null;
        }

        /// <summary>How long a program may take for an answer; for all elements when <paramref name="of"/> is null.</summary>
        public static void SetPatience(double seconds, MacElement? of = null)
        {
            of ??= new MacElement(MacNative.AXUIElementCreateSystemWide());
            MacNative.AXUIElementSetMessagingTimeout(of._element, (float)seconds);
            GC.KeepAlive(of);
        }

        private static bool Check(int error) => error switch
        {
            0 => true,
            -25204 => throw new TimeoutException(),
            -25211 => throw new AxRefusedException(),
            _ => false,  // no such attribute, no value, an element that is gone
        };

        private static IntPtr Name(string name) => Names.GetOrAdd(name, MacNative.CreateString);

        public override int Pid
        {
            get
            {
                int pid = 0;
                MacNative.AXUIElementGetPid(_element, &pid);
                GC.KeepAlive(this);
                return pid;
            }
        }

        /// <summary>The number of the window it is, in the list of the screen's windows; null when it has none.</summary>
        public uint? WindowNumber
        {
            get
            {
                uint number = 0;
                bool ok = MacNative.AXUIElementGetWindow != null && MacNative.AXUIElementGetWindow(_element, &number) == 0;
                GC.KeepAlive(this);
                return ok && number != 0 ? number : null;
            }
        }

        public override object?[] Get(params string[] attributes)
        {
            IntPtr names = MacNative.CreateArray(attributes.Select(Name).ToArray()), values = IntPtr.Zero;
            try
            {
                return Check(MacNative.AXUIElementCopyMultipleAttributeValues(_element, names, 0, &values)) && MacNative.Take(values) is object?[] found
                    && found.Length == attributes.Length ? found : new object?[attributes.Length];
            }
            finally
            {
                MacNative.CFRelease(names);
                GC.KeepAlive(this);
            }
        }

        public override AxElement[] List(string attribute, int from, int count)
        {
            IntPtr values = IntPtr.Zero;
            bool ok = Check(MacNative.AXUIElementCopyAttributeValues(_element, Name(attribute), from, count, &values));
            GC.KeepAlive(this);
            return ok && MacNative.Take(values) is object?[] found ? found.OfType<AxElement>().ToArray() : [];
        }

        public override int Count(string attribute)
        {
            nint count = 0;
            bool ok = Check(MacNative.AXUIElementGetAttributeValueCount(_element, Name(attribute), &count));
            GC.KeepAlive(this);
            return ok ? (int)count : 0;
        }

        public override string? Text(int from, int length)
        {
            IntPtr range = MacNative.Create(new CFRange(from, length)), text = IntPtr.Zero;
            try
            {
                return Check(MacNative.AXUIElementCopyParameterizedAttributeValue(_element, Name("AXStringForRange"), range, &text)) ? MacNative.Take(text) as string : null;
            }
            finally
            {
                MacNative.CFRelease(range);
                GC.KeepAlive(this);
            }
        }

        public override bool CanSet(string attribute)
        {
            byte can = 0;
            bool ok = Check(MacNative.AXUIElementIsAttributeSettable(_element, Name(attribute), &can));
            GC.KeepAlive(this);
            return ok && can != 0;
        }

        public override bool Set(string attribute, object value)
        {
            IntPtr native = value is MacElement element ? MacNative.CFRetain(element._element) : MacNative.Create(value);
            try
            {
                return Check(MacNative.AXUIElementSetAttributeValue(_element, Name(attribute), native));
            }
            finally
            {
                MacNative.CFRelease(native);
                GC.KeepAlive(this);
                GC.KeepAlive(value);
            }
        }

        public override bool Perform(string action)
        {
            SetPatience(ActionSeconds, this);
            try
            {
                return Check(MacNative.AXUIElementPerformAction(_element, Name(action)));
            }
            catch (TimeoutException)
            {
                return true;  // it is at it: a menu or a dialog the action opened is there
            }
            finally
            {
                SetPatience(0, this);  // as all others again
            }
        }

        public override bool Equals(object? obj)
        {
            bool same = obj is MacElement other && MacNative.CFEqual(_element, other._element) != 0;
            GC.KeepAlive(this);
            GC.KeepAlive(obj);
            return same;
        }

        public override int GetHashCode()
        {
            int hash = MacNative.CFHash(_element).GetHashCode();
            GC.KeepAlive(this);
            return hash;
        }
    }
}
