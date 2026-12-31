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
using System.Diagnostics;
using System.Threading;

namespace TensorSharp.AgentHost.Computer.Mac
{
    /// <summary>
    /// Operates elements by what they offer themselves, which needs neither the pointer nor the window in front, and
    /// for text no input method that would take the letters for its own.
    /// </summary>
    internal static class AxActions
    {
        // Programs made with web technology change a field some time after they have been told to, and busy ones long after.
        private static readonly TimeSpan Patience = TimeSpan.FromMilliseconds(400), TextPatience = TimeSpan.FromSeconds(3);

        // A text up to this long is compared before and after; of a longer one, the length.
        private const int WholeText = 20_000;

        /// <summary>Do what a click on the element does. False when it offers no such action.</summary>
        public static bool Press(AxElement element) => element.Perform("AXPress")
            || (element.Get("AXRole") is "AXPopUpButton" or "AXMenuButton" && element.Perform("AXShowMenu"));

        /// <summary>Give the element the keyboard focus. False when it does not take it.</summary>
        public static bool Focus(AxElement element, CancellationToken cancellationToken) =>
            element.CanSet("AXFocused") && element.Set("AXFocused", true) && Until(() => element.Get("AXFocused") is true, Patience, cancellationToken);

        /// <summary>Put <paramref name="text"/> at the cursor, in place of the selection, or in place of everything.</summary>
        public static Insertion Insert(AxElement element, string text, bool replace, CancellationToken cancellationToken)
        {
            if (element.Get("AXSubrole") is "AXSecureTextField")
                return Insertion.Refused;
            object before = Content(element);
            if (replace && before.Equals(text))
                return Insertion.Done;
            // As if it were typed: the program notices, and it can be undone. Chromium takes the whole text of a field only.
            bool accepted = (element.CanSet("AXSelectedText") && (!replace || before is "" || element.Set("AXSelectedTextRange", new CFRange(0, Length(element, before))))
                    && element.Set("AXSelectedText", text))
                || (replace && element.CanSet("AXValue") && element.Set("AXValue", text));
            // One that has accepted it may show it late or never, and in another way it would be there twice.
            return !accepted ? Insertion.Refused : Until(() => !Content(element).Equals(before), TextPatience, cancellationToken) ? Insertion.Done : Insertion.Unconfirmed;
        }

        private static object Content(AxElement element) => element.Get("AXNumberOfCharacters") is double and > WholeText and var length ? length
            : element.Get("AXValue") as string ?? "";

        private static int Length(AxElement element, object content) => content is string text ? text.Length : (int)(double)content;

        private static bool Until(Func<bool> condition, TimeSpan patience, CancellationToken cancellationToken)
        {
            for (var clock = Stopwatch.StartNew(); ;)
            {
                if (condition())
                    return true;
                if (clock.Elapsed > patience)
                    return false;
                if (cancellationToken.WaitHandle.WaitOne(15))
                    throw new OperationCanceledException(cancellationToken);
            }
        }
    }
}
