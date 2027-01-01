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
using System.Text;
using System.Threading;
using TensorSharp.AgentHost.CodeExec;

namespace TensorSharp.AgentHost.Computer.Mac
{
    /// <summary>
    /// The pointer and the keyboard, as events that enter the system where the hardware's do. They have a state of
    /// their own, so a key the user holds at the same time is not a part of them.
    /// </summary>
    internal sealed unsafe class MacEvents
    {
        private const uint LeftDown = 1, LeftUp = 2, RightDown = 3, RightUp = 4, Moved = 5, LeftDragged = 6, RightDragged = 7, OtherDown = 25, OtherUp = 26,
            OtherDragged = 27;
        private const uint ClickCount = 1;  // a field of a mouse event
        private const ushort SpaceKey = 49;

        // The UTF-16 units one key can write; the system cuts longer texts off.
        internal const int MostPerKey = 20;

        // Points a step of the wheel moves a window's content by, about three lines.
        private const int WheelStep = 60;

        private static readonly Dictionary<NamedKey, ushort> NamedKeys = new()
        {
            [NamedKey.Enter] = 36, [NamedKey.Tab] = 48, [NamedKey.Space] = SpaceKey, [NamedKey.Backspace] = 51, [NamedKey.Escape] = 53, [NamedKey.Insert] = 114,
            [NamedKey.Home] = 115, [NamedKey.PageUp] = 116, [NamedKey.Delete] = 117, [NamedKey.End] = 119, [NamedKey.PageDown] = 121, [NamedKey.ArrowLeft] = 123,
            [NamedKey.ArrowRight] = 124, [NamedKey.ArrowDown] = 125, [NamedKey.ArrowUp] = 126,
        };

        private static readonly ushort[] FunctionKeys = [122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111, 105, 107, 113, 106, 64, 79, 80, 90];

        // Each modifier's key, and what an event says when it is held: the modifier, and that it is the left one.
        private static readonly Dictionary<KeyModifiers, (ushort Code, ulong Flags)> Modifiers = new()
        {
            [KeyModifiers.Command] = (55, 0x100008), [KeyModifiers.Shift] = (56, 0x20002), [KeyModifiers.Alt] = (58, 0x80020), [KeyModifiers.Control] = (59, 0x40001),
        };

        private const int CharacterKeys = 51;

        // What each of these keys writes alone, with Shift, with Command and with both; a space where that is no character.
        private static readonly string AskForLayers = $$"""
            ObjC.import("AppKit");
            [0, 0x20000, 0x100000, 0x120000].map(held => Array.from({ length: {{CharacterKeys}} }, (_, code) => {
                const key = $.CGEventCreateKeyboardEvent(null, code, true);
                $.CGEventSetFlags(key, held);
                const text = $.NSEvent.eventWithCGEvent(key).characters.js;
                return text.length == 1 && text > " " ? text : " ";
            }).join("")).join("\n")
            """;

        // That a key is one beside the letters, as the arrows, Delete and F1 are, or one of the number pad.
        private const ulong KindOfKey = 0xE00000;

        private readonly IntPtr _source = MacNative.CGEventSourceCreate(-1), _unused = MacNative.CGEventSourceCreate(-1);
        private readonly Dictionary<KeyStroke, (ushort Code, bool Shift)?> _found = new();
        private KeyModifiers _held;
        private PointerButton? _down;
        private CGPoint _pointer;

        // ------------------------------------------------------------------ pointer

        public void Move(int x, int y)
        {
            _pointer = new CGPoint(x, y);
            Mouse(_down switch { null => Moved, PointerButton.Left => LeftDragged, PointerButton.Right => RightDragged, _ => OtherDragged }, _down ?? PointerButton.Left, 0);
        }

        public void Button(PointerButton button, bool down, int clicks)
        {
            _down = down ? button : null;
            Mouse(button switch
            {
                PointerButton.Left => down ? LeftDown : LeftUp, PointerButton.Right => down ? RightDown : RightUp, _ => down ? OtherDown : OtherUp,
            }, button, clicks);
        }

        private void Mouse(uint type, PointerButton button, int clicks)
        {
            IntPtr mouse = MacNative.CGEventCreateMouseEvent(_source, type, _pointer, button switch { PointerButton.Left => 0u, PointerButton.Right => 1u, _ => 2u });
            MacNative.CGEventSetIntegerValueField(mouse, ClickCount, clicks);
            Post(mouse, HeldFlags);
        }

        public void Wheel(int stepsRight, int stepsDown)
        {
            const uint Pixels = 0;
            for (int step = 0; step < Math.Max(Math.Abs(stepsRight), Math.Abs(stepsDown)); step++)
            {
                Post(MacNative.CGEventCreateScrollWheelEvent2(_source, Pixels, 2, -Math.Sign(stepsDown) * WheelStep, -Math.Sign(stepsRight) * WheelStep, 0), HeldFlags);
                Thread.Sleep(10);  // Chromium makes one step of those that come together, and cuts a large one short
            }
        }

        // ------------------------------------------------------------------ keyboard

        /// <summary>Find the key of a stroke that is to be pressed. That takes a moment, so who has the keyboard is looked at after it.</summary>
        public void Find(KeyStroke stroke)
        {
            if (stroke.Character == default)
                return;
            string[]? layers = Layers();
            _found[stroke] = layers == null ? null : Locate(stroke, layers);
            // A character by itself can be written with any key; a shortcut with another key is another shortcut.
            if (_found[stroke] == null && !IsText(stroke))
                throw new ComputerException((layers == null ? "The layout of the keyboard could not be read" : $"The keyboard has no key for {stroke.Character}")
                    + $", so {stroke} was not pressed. Use the menus or the buttons of the program.");
        }

        private static bool IsText(KeyStroke stroke) => (stroke.Modifiers & ~KeyModifiers.Shift) == 0;

        /// <summary>Press or release a modifier, a named key, or the key that <see cref="Find"/> found.</summary>
        public void Key(KeyStroke stroke, bool down)
        {
            if (stroke.Key == NamedKey.None && Modifiers.TryGetValue(stroke.Modifiers, out var modifier) && stroke.Character == default)
            {
                _held = down ? _held | stroke.Modifiers : _held & ~stroke.Modifiers;
                Post(Stroke(modifier.Code, down), HeldFlags);
                return;
            }
            if (stroke.Key != NamedKey.None)
            {
                ushort code = CodeOf(stroke.Key);
                Post(Stroke(code, down), HeldFlags | KindOf(code));
                return;
            }
            (ushort Code, bool Shift)? found = _found.GetValueOrDefault(stroke);
            if (!down)
                _found.Remove(stroke);
            IntPtr key = Stroke(found?.Code ?? SpaceKey, down);
            // It writes that character whatever the key, unless a Shift that is held is to make another of it.
            if (IsText(stroke) && !(stroke.Modifiers == KeyModifiers.Shift && found is { Shift: false }))
                SetText(key, stroke.Character.ToString());
            Post(key, HeldFlags | (found is { Shift: true } ? Modifiers[KeyModifiers.Shift].Flags : 0));
        }

        /// <summary>
        /// Type one of <see cref="Characters"/>. The space bar writes it: where only the key is looked at, that does the least
        /// harm. An input method would begin a syllable with the key of a letter.
        /// </summary>
        public void Type(string character)
        {
            foreach (bool down in new[] { true, false })
            {
                IntPtr key = Stroke(SpaceKey, down);
                SetText(key, character);
                Post(key, 0);
            }
        }

        /// <summary>A text as what a key writes each, for programs that expect no more of one: a character with all that belongs to it.</summary>
        internal static IEnumerable<string> Characters(string text)
        {
            for (TextElementEnumerator each = StringInfo.GetTextElementEnumerator(text); each.MoveNext();)
            {
                string character = each.GetTextElement();
                if (character.Length <= MostPerKey)
                    yield return character;
                else
                    foreach (Rune part in character.EnumerateRunes())
                        yield return part.ToString();
            }
        }

        private static ushort CodeOf(NamedKey key) => key >= NamedKey.F1 ? FunctionKeys[key - NamedKey.F1] : NamedKeys[key];

        /// <summary>The key of a stroke's character, and whether Shift belongs to it; null when there is none.</summary>
        /// <param name="layers">What the keys write in the layout in use, by their codes: alone, with Shift, with Command, with both.</param>
        internal static (ushort Code, bool Shift)? Locate(KeyStroke stroke, string[] layers)
        {
            if (!stroke.Character.IsBmp)
                return null;
            // Layouts of other scripts are Latin ones with Command, and then with Shift too. Of the rest many say that Command and
            // Shift write what one of them does: there Shift alone comes first.
            bool another = !layers[0].Where(char.IsLetter).SequenceEqual(layers[2].Where(char.IsLetter));
            foreach (int layer in (stroke.Modifiers & KeyModifiers.Command) == 0 ? [0, 1, 2, 3] : another ? [2, 3, 1] : new[] { 2, 1, 3 })
                if (layers[layer].IndexOf((char)stroke.Character.Value) is >= 0 and var code)
                    return ((ushort)code, layer is 1 or 3);
            return null;
        }

        /// <summary>
        /// The layers of the layout in use; null when they cannot be known. The functions that know them answer only the main
        /// thread, and a server runs nothing there: so a program of the system's is asked, which takes a tenth of a second.
        /// </summary>
        internal static string[]? Layers()
        {
            var said = new List<string>();
            var request = new SpawnRequest
            {
                FileName = "/usr/bin/osascript",
                Arguments = ["-l", "JavaScript", "-e", AskForLayers],
                Environment = new Dictionary<string, string>(),
                OnStdoutLine = said.Add,
            };
            if (!SpawnedProcess.TryStart(request, out SpawnedProcess? process, out _))
                return null;
            using (process)
                return process!.WaitForExit(3000) && process.WaitForDrain(500) && said.Count == 4 && said.All(layer => layer.Length == CharacterKeys) ? said.ToArray() : null;
        }

        private IntPtr Stroke(ushort code, bool down) => MacNative.CGEventCreateKeyboardEvent(_source, code, down ? (byte)1 : (byte)0);

        /// <summary>
        /// What a key says of its kind. A source that an arrow key was posted from says the same of all that is made from it later, and then Command+S
        /// is Fn+Command+S, which no program knows: so a source is asked that nothing is posted from.
        /// </summary>
        internal ulong KindOf(ushort code)
        {
            IntPtr key = MacNative.CGEventCreateKeyboardEvent(_unused, code, 1);
            ulong kind = MacNative.CGEventGetFlags(key) & KindOfKey;
            MacNative.CFRelease(key);
            return kind;
        }

        private static void SetText(IntPtr key, string text)
        {
            fixed (char* characters = text)
                MacNative.CGEventKeyboardSetUnicodeString(key, text.Length, characters);
        }

        private ulong HeldFlags => Modifiers.Where(pair => (_held & pair.Key) != 0).Aggregate(0UL, (flags, pair) => flags | pair.Value.Flags);

        // Every event of the keyboard and the pointer goes through here, and is released.
        private static void Post(IntPtr made, ulong flags)
        {
            const ulong FromTheSource = 0x1E207F | KindOfKey;  // what an event says by itself of the modifiers, which side's they are, and the last key
            const uint WhereHardwareEnters = 0;
            MacNative.CGEventSetFlags(made, (MacNative.CGEventGetFlags(made) & ~FromTheSource) | flags);
            MacNative.CGEventPost(WhereHardwareEnters, made);
            MacNative.CFRelease(made);
        }
    }
}
