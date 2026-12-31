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
using System.Globalization;
using System.Linq;

namespace TensorSharp.AgentHost.Computer
{
    /// <summary>
    /// The names (<c>e12</c>) the snapshots give elements. An element keeps its name for as long as its window
    /// shows it, a name is never used again, and one server's names are unique over all programs, so a call that
    /// comes late, or from another chat, can only mean the element it saw.
    /// </summary>
    internal sealed class ElementRefs
    {
        /// <summary>What a name stands for: an element, or a whole window (<paramref name="Element"/> null).</summary>
        internal sealed record Target(DesktopApp App, DesktopWindow Window, UiElement? Element);

        private readonly Dictionary<object, int> _numbers = new();
        private readonly Dictionary<int, Target> _targets = new();
        private int _last;

        public string Of(DesktopApp app, DesktopWindow window, UiElement? element = null)
        {
            object handle = element?.Handle ?? window.Handle;
            if (!_numbers.TryGetValue(handle, out int number))
                _numbers[handle] = number = ++_last;
            _targets[number] = new Target(app, window, element);
            return "e" + number.ToString(CultureInfo.InvariantCulture);
        }

        /// <summary>Forget the elements of <paramref name="window"/> that are not among <paramref name="shown"/>, a complete reading of it.</summary>
        public void Keep(DesktopWindow window, IReadOnlySet<object> shown)
        {
            foreach ((int number, Target target) in _targets.ToArray())
                if (target.Element is { } element && target.Window.Handle.Equals(window.Handle) && !shown.Contains(element.Handle))
                    Forget(number, element.Handle);
        }

        /// <summary>Forget the windows that are gone, and what was in them.</summary>
        public void KeepWindows(IReadOnlySet<object> open)
        {
            foreach ((int number, Target target) in _targets.ToArray())
                if (!open.Contains(target.Window.Handle))
                    Forget(number, target.Element?.Handle ?? target.Window.Handle);
        }

        private void Forget(int number, object handle)
        {
            _targets.Remove(number);
            _numbers.Remove(handle);
        }

        /// <exception cref="ComputerException">No snapshot gave the name, or its element is gone; the message says which and what to do.</exception>
        public Target Resolve(string reference)
        {
            string digits = reference.Trim().TrimStart('[').TrimEnd(']');
            digits = digits.StartsWith("ref=", StringComparison.OrdinalIgnoreCase) ? digits[4..] : digits;
            if (!int.TryParse(digits.TrimStart('e', 'E'), NumberStyles.None, CultureInfo.InvariantCulture, out int number)
                || number < 1 || number > _last)
                throw new ComputerException($"No snapshot shows an element '{reference}'. A ref looks like e12: take a snapshot and use one from it.");
            return _targets.TryGetValue(number, out Target? target) ? target : throw Gone(reference);
        }

        public static ComputerException Gone(string reference) => new(
            $"The element {reference} is no longer there: its window changed since that snapshot. Take a new snapshot and use a ref from it.");
    }
}
