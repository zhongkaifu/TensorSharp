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

namespace TensorSharp.AgentHost.Computer
{
    /// <summary>
    /// The password fields the windows have shown. One stays a password field for as long as it exists, also when its
    /// window has been told to show what is in it.
    /// </summary>
    internal sealed class PasswordFields
    {
        private const int Max = 1000;

        // The field's window, the document in it that the field is part of, and where it was when the window was last read; no
        // place when it did not show then. The one that has not shown for the longest time comes first.
        private readonly OrderedDictionary<object, (object Window, object? Page, ScreenRect Place)> _known = new();

        /// <summary>A reading of the whole <paramref name="window"/> that tells nothing of what is in its password fields.</summary>
        public UiElement Veil(DesktopWindow window, UiElement root)
        {
            var shown = new List<(UiElement Element, object? Page)>();
            Collect(root, null, shown);
            var places = _known.Where(one => one.Value.Window.Equals(window.Handle)).ToDictionary();
            foreach ((UiElement element, _) in shown)
                places.Remove(element.Handle);
            foreach ((UiElement element, object? page) in shown)
                if (element.Is(ElementState.Password) || _known.ContainsKey(element.Handle)
                    // Some windows put another field in its place to show it.
                    || (element.Is(ElementState.Editable) && !element.Is(ElementState.MultiLine)
                        && places.Values.Any(gone => Equals(gone.Page, page) && Near(gone.Place, element.Bounds))))
                {
                    _known.Remove(element.Handle);
                    _known[element.Handle] = (window.Handle, page, element.Bounds);
                    if (_known.Count > Max)
                        _known.RemoveAt(0);
                }
            foreach ((object gone, var last) in places)
                if (_known.ContainsKey(gone))
                    _known[gone] = last with { Place = default };
            return Veil(root);
        }

        /// <summary>One element, and what is in it, the same way.</summary>
        public UiElement Veil(UiElement element)
        {
            if (_known.ContainsKey(element.Handle))
                return new UiElement
                {
                    Handle = element.Handle, Role = element.Role, Name = element.Name, Bounds = element.Bounds,
                    State = (element.State | ElementState.Password) & ~(ElementState.Editable | ElementState.MultiLine),
                };
            UiElement[] children = element.Children.Select(Veil).ToArray();
            return children.Where((child, i) => !ReferenceEquals(child, element.Children[i])).Any() ? element with { Children = children } : element;
        }

        private static void Collect(UiElement element, object? page, List<(UiElement, object?)> into)
        {
            into.Add((element, page));
            foreach (UiElement child in element.Children)
                Collect(child, element.Role == "document" ? element.Handle : page, into);
        }

        private static bool Near(ScreenRect one, ScreenRect other) => Math.Abs(one.X - other.X) <= 2 && Math.Abs(one.Y - other.Y) <= 2
            && Math.Abs(one.Width - other.Width) <= 2 && Math.Abs(one.Height - other.Height) <= 2;
    }
}
