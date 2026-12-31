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
using System.Text;

namespace TensorSharp.AgentHost.Computer
{
    [Flags]
    internal enum KeyModifiers
    {
        None = 0,
        Control = 1,
        Shift = 2,
        Alt = 4,

        /// <summary>The Command key of a Mac, the Super (Windows) key elsewhere.</summary>
        Command = 8,
    }

    /// <summary>The keys that are not characters. F1 to F20 are consecutive.</summary>
    internal enum NamedKey
    {
        None, Enter, Tab, Escape, Backspace, Delete, Space, ArrowLeft, ArrowRight, ArrowUp, ArrowDown, Home, End, PageUp, PageDown,
        Insert, F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12, F13, F14, F15, F16, F17, F18, F19, F20,
    }

    /// <summary>One key with the modifiers held for it: a named key, or the key of a character.</summary>
    internal readonly record struct KeyStroke(KeyModifiers Modifiers, NamedKey Key, Rune Character = default)
    {
        private static readonly Dictionary<string, KeyModifiers> ModifierNames = new(StringComparer.OrdinalIgnoreCase)
        {
            ["ctrl"] = KeyModifiers.Control, ["control"] = KeyModifiers.Control,
            ["shift"] = KeyModifiers.Shift,
            ["alt"] = KeyModifiers.Alt, ["option"] = KeyModifiers.Alt, ["opt"] = KeyModifiers.Alt,
            ["cmd"] = KeyModifiers.Command, ["command"] = KeyModifiers.Command, ["meta"] = KeyModifiers.Command,
            ["super"] = KeyModifiers.Command, ["win"] = KeyModifiers.Command,
            // Playwright's name for whichever of the two the platform's shortcuts use.
            ["controlormeta"] = KeyModifiers.None,
        };

        /// <summary>Whether it puts text where the focus is: a character, or what the clipboard holds.</summary>
        public bool Writes => Key == NamedKey.Insert || ((Modifiers & (KeyModifiers.Control | KeyModifiers.Command)) == 0
            ? Key is NamedKey.None or NamedKey.Space
            : Character.Value is 'v' or 'V');

        /// <summary>Whether it sends or runs what is there: Enter, and what a terminal takes for it.</summary>
        public bool Confirms => Key == NamedKey.Enter || (Modifiers == KeyModifiers.Control && Character.Value is 'm' or 'j' or 'o');

        /// <summary>Whether it does no more to the field with the focus than to leave it, or to send what the user has filled in.</summary>
        public bool Leaves => Key is NamedKey.Enter or NamedKey.Tab or NamedKey.Escape;

        private static readonly Dictionary<string, NamedKey> KeyNames = Names();

        private static Dictionary<string, NamedKey> Names()
        {
            var names = Enum.GetValues<NamedKey>().Where(key => key != NamedKey.None)
                .ToDictionary(key => key.ToString(), StringComparer.OrdinalIgnoreCase);
            names["return"] = NamedKey.Enter;
            names["esc"] = NamedKey.Escape;
            names["del"] = NamedKey.Delete;
            names["left"] = NamedKey.ArrowLeft;
            names["right"] = NamedKey.ArrowRight;
            names["up"] = NamedKey.ArrowUp;
            names["down"] = NamedKey.ArrowDown;
            names["page_up"] = names["pgup"] = NamedKey.PageUp;
            names["page_down"] = names["pgdn"] = NamedKey.PageDown;
            names[" "] = NamedKey.Space;
            return names;
        }

        /// <summary>
        /// Read a key as Playwright spells it: <c>Enter</c>, <c>a</c>, <c>ctrl+s</c>, <c>Control+Shift+T</c>,
        /// <c>ctrl++</c>. <paramref name="shortcut"/> is the modifier of the platform's shortcuts: where it is not
        /// Command, a Command that is not on the keyboard is read as it, so that <c>cmd+s</c> saves there too.
        /// </summary>
        /// <exception cref="ComputerException">It names no key; the message lists the ones there are.</exception>
        public static KeyStroke Parse(string text, KeyModifiers shortcut)
        {
            string rest = text;
            KeyModifiers modifiers = KeyModifiers.None;
            for (int plus = rest.IndexOf('+'); plus > 0 && plus < rest.Length - 1; plus = rest.IndexOf('+'))
            {
                string name = rest[..plus].Trim();
                if (!ModifierNames.TryGetValue(name, out KeyModifiers modifier))
                    break;
                bool shortcutKey = modifier == KeyModifiers.None
                    || (shortcut != KeyModifiers.Command && (name.StartsWith("cmd", StringComparison.OrdinalIgnoreCase)
                        || name.StartsWith("command", StringComparison.OrdinalIgnoreCase)));
                modifiers |= shortcutKey ? shortcut : modifier;
                rest = rest[(plus + 1)..];
            }
            if (rest.Length > 1)
                rest = rest.Trim();
            if (KeyNames.TryGetValue(rest, out NamedKey key))
                return new KeyStroke(modifiers, key);
            Rune[] runes = rest.EnumerateRunes().ToArray();
            if (runes.Length == 1 && !Rune.IsControl(runes[0]))
                // "ctrl+S" means ctrl+s: a shortcut with Shift names it. And shift+a is A.
                return new KeyStroke(modifiers, NamedKey.None, (modifiers & ~KeyModifiers.Shift) != 0 ? Rune.ToLowerInvariant(runes[0])
                    : modifiers != KeyModifiers.None ? Rune.ToUpperInvariant(runes[0]) : runes[0]);
            if (ModifierNames.ContainsKey(rest))
                throw new ComputerException($"'{text}' is only a modifier. Name the key that goes with it, as in \"{rest.ToLowerInvariant()}+a\".");
            throw new ComputerException(
                $"'{(text.Length > 40 ? text[..40] + "..." : text)}' is not a key. Use one character, or Enter, Tab, Escape, Backspace, Delete, Space, "
                + "ArrowUp, ArrowDown, ArrowLeft, ArrowRight, Home, End, PageUp, PageDown, Insert or F1 to F20, with ctrl, shift, alt or cmd "
                + "in front as in \"ctrl+s\". To write text, use type.");
        }

        /// <summary>The modifiers one by one, in the order they are pressed.</summary>
        public IEnumerable<KeyModifiers> EachModifier()
        {
            KeyModifiers held = Modifiers;
            return new[] { KeyModifiers.Command, KeyModifiers.Control, KeyModifiers.Alt, KeyModifiers.Shift }.Where(one => (held & one) != 0);
        }

        public override string ToString() =>
            string.Concat(EachModifier().Select(one => one switch
            {
                KeyModifiers.Command => "cmd+", KeyModifiers.Control => "ctrl+", KeyModifiers.Alt => "alt+", _ => "shift+",
            })) + (Key == NamedKey.None ? Character.ToString() : Key.ToString());
    }
}
