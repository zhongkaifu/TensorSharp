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
using System.Threading;

namespace TensorSharp.AgentHost.Computer.Linux
{
    /// <summary>
    /// Presses keys of an X server's keyboard through the XTEST extension, whatever its layout. A character no key
    /// of it has is given to a key without a meaning for as long as it takes to type it, which is how any Unicode
    /// text can be typed.
    /// </summary>
    internal sealed class X11Keyboard(X11Connection x, byte xtest)
    {
        private const byte KeyPress = 2, KeyRelease = 3;
        private const uint ShiftKey = 0xFFE1;
        private const ushort CoreKeyboard = 0x100;
        private const byte CapsLock = 2;

        /// <summary>The characters a lent key gets: one alone and one with Shift, because every change of the keyboard is work for every program.</summary>
        private const int PerLentKey = 2;

        // How long a busy program is waited for.
        private static readonly TimeSpan Patience = TimeSpan.FromSeconds(5);

        private static readonly Dictionary<NamedKey, uint> Symbols = new()
        {
            [NamedKey.Enter] = 0xFF0D, [NamedKey.Tab] = 0xFF09, [NamedKey.Escape] = 0xFF1B, [NamedKey.Backspace] = 0xFF08, [NamedKey.Delete] = 0xFFFF,
            [NamedKey.Space] = 0x20, [NamedKey.ArrowLeft] = 0xFF51, [NamedKey.ArrowUp] = 0xFF52, [NamedKey.ArrowRight] = 0xFF53,
            [NamedKey.ArrowDown] = 0xFF54, [NamedKey.Home] = 0xFF50, [NamedKey.End] = 0xFF57, [NamedKey.PageUp] = 0xFF55,
            [NamedKey.PageDown] = 0xFF56, [NamedKey.Insert] = 0xFF63,
        };

        private uint[] _symbols = [];
        private int _perKey;
        private byte? _xkb;
        private bool _xkbAsked;

        // The keys a stroke that is down holds, the ones given a character for it and what they were, and the locks it set aside.
        private readonly Dictionary<KeyStroke, byte[]> _down = new();
        private readonly Dictionary<byte, byte[]> _lent = new();
        private (byte Locks, byte Group)? _setAside;

        // The keys of the text that is being typed. That they are up again is certain only once the server has answered.
        private readonly HashSet<byte> _typed = new();

        /// <summary>Whether a key that was pressed is still down.</summary>
        public bool IsDown => _down.Count > 0;

        /// <summary>Whether the keyboard is not yet as it was: a key is down or lent, or a lock set aside.</summary>
        public bool Holds => IsDown || _typed.Count > 0 || _lent.Count > 0 || _setAside != null;

        /// <summary>Whether a text took so many changes of the keyboard that window managers may still be busy with them.</summary>
        public bool ManyChanges { get; set; }

        /// <summary>The keysym of a character: Latin-1 as it is, any other by its Unicode number.</summary>
        private static uint Symbol(Rune character) => character.Value switch
        {
            (>= 0x20 and < 0x7F) or (>= 0xA0 and <= 0xFF) => (uint)character.Value,
            _ => 0x01000000u | (uint)character.Value,
        };

        private static uint Symbol(KeyStroke stroke) => stroke switch
        {
            { Key: >= NamedKey.F1 } => 0xFFBEu + (uint)(stroke.Key - NamedKey.F1),
            { Key: not NamedKey.None } => Symbols[stroke.Key],
            { Character.Value: not 0 } => Symbol(stroke.Character),
            { Modifiers: KeyModifiers.Control } => 0xFFE3,
            { Modifiers: KeyModifiers.Alt } => 0xFFE9,
            { Modifiers: KeyModifiers.Command } => 0xFFEB,
            _ => ShiftKey,
        };

        public void Press(KeyStroke stroke, CancellationToken cancellationToken)
        {
            Load(cancellationToken);
            uint symbol = Symbol(stroke);
            (byte key, bool shift, byte group) = Find(symbol, groups: 2) ?? (Lend([symbol], cancellationToken)[symbol].Key, false, (byte)0);
            // A layout for another script is active, or Caps Lock would make it a capital.
            if (stroke.Character.Value != 0)
                SetLocksAside(group, cancellationToken);
            byte[] keys = shift && (stroke.Modifiers & KeyModifiers.Shift) == 0 ? [Find(ShiftKey, 1)!.Value.Key, key] : [key];
            _down[stroke] = keys;
            foreach (byte one in keys)
                Fake(KeyPress, one);
            x.Sync(cancellationToken);
        }

        /// <param name="window">Where the key went: a key that was lent for it is taken back when that window has read it.</param>
        public void Release(KeyStroke stroke, uint window)
        {
            if (!_down.TryGetValue(stroke, out byte[]? keys))
                return;
            foreach (byte one in keys.Reverse())
                Fake(KeyRelease, one);
            x.Sync(CancellationToken.None);
            _down.Remove(stroke);
            if (_lent.Count > 0)
                x.Ping(window, TimeSpan.FromMilliseconds(500), CancellationToken.None);
            TakeBack();
        }

        /// <summary>Release and give back what <paramref name="lost"/> no longer could, because its connection broke.</summary>
        public void LetGoFor(X11Keyboard lost)
        {
            foreach (byte key in lost._down.Values.SelectMany(keys => keys).Concat(lost._typed))
                Fake(KeyRelease, key);
            foreach ((byte key, byte[] before) in lost._lent)
                _lent[key] = before;
            _setAside = lost._setAside;
            TakeBack();
        }

        /// <summary>Type <paramref name="text"/> into the window that has the focus, <paramref name="window"/>.</summary>
        /// <param name="goOn">Asked before every few characters, while nothing can change on the display: throws when the rest is not to be typed.</param>
        public void Type(string text, uint window, Action goOn, CancellationToken cancellationToken)
        {
            Load(cancellationToken);
            byte shift = Find(ShiftKey, 1)?.Key ?? 0;
            uint[] symbols = text.EnumerateRunes().Select(Symbol).ToArray();
            int rounds = 0, bursts = 0;
            // What is on its way can neither be stopped nor kept from a window that comes to the front.
            void Taken()
            {
                if (!x.Ping(window, Patience, cancellationToken))
                    throw new TimeoutException("the program does not keep up with the typing");
            }
            SetLocksAside(0, cancellationToken);
            try
            {
                for (int from = 0; from < symbols.Length;)
                {
                    // As far as the keys to lend go. Programs read the keyboard's mapping when they get to it, so these
                    // keys get other characters only when the window has read them all.
                    int free = Free().Count() * PerLentKey, to = from;
                    var strange = new HashSet<uint>();
                    while (to < symbols.Length && (Find(symbols[to], 1) != null || strange.Contains(symbols[to]) || strange.Count < free))
                        if (Find(symbols[to++], 1) == null)
                            strange.Add(symbols[to - 1]);
                    Dictionary<uint, (byte Key, bool Shift)> lent = Lend(strange, cancellationToken);
                    ManyChanges |= lent.Count > 0 && ++rounds > 1;
                    while (from < to)
                    {
                        x.Alone(() =>
                        {
                            goOn();
                            for (int end = Math.Min(from + 16, to); from < end; from++)
                            {
                                (byte key, bool shifted, _) = lent.TryGetValue(symbols[from], out var one) ? (one.Key, one.Shift, (byte)0)
                                    : Find(symbols[from], 1)!.Value;
                                _typed.UnionWith(shifted ? [shift, key] : [key]);
                                if (shifted)
                                    Fake(KeyPress, shift);
                                Fake(KeyPress, key);
                                Fake(KeyRelease, key);
                                if (shifted)
                                    Fake(KeyRelease, shift);
                            }
                        });
                        if (from == to ? lent.Count > 0 : ++bursts % 4 == 0)
                            Taken();
                    }
                }
            }
            finally
            {
                TakeBack();
            }
        }

        private void Load(CancellationToken cancellationToken)
        {
            int count = x.MaxKeycode - x.MinKeycode + 1;
            XReply mapping = x.Ask(new XRequest(101).U8(x.MinKeycode, (byte)count).U16(0), cancellationToken);
            _perKey = mapping.U8(1);
            _symbols = Enumerable.Range(0, count * _perKey).Select(i => mapping.U32(32 + i * 4)).ToArray();
        }

        // The key that gives `symbol`: alone or with Shift, in the first or the second layout.
        private (byte Key, bool Shift, byte Group)? Find(uint symbol, int groups)
        {
            for (int column = 0; column < Math.Min(_perKey, groups * 2); column++)
                for (int key = 0; key * _perKey < _symbols.Length; key++)
                    if (_symbols[key * _perKey + column] == symbol)
                        return ((byte)(x.MinKeycode + key), column % 2 == 1, (byte)(column / 2));
            return null;
        }

        private IEnumerable<byte> Free() => Enumerable.Range(0, _symbols.Length / Math.Max(1, _perKey))
            .Where(key => _symbols.AsSpan(key * _perKey, _perKey).IndexOfAnyExcept(0u) < 0).Select(key => (byte)(x.MinKeycode + key));

        private Dictionary<uint, (byte Key, bool Shift)> Lend(IReadOnlyCollection<uint> symbols, CancellationToken cancellationToken)
        {
            Dictionary<byte, uint[]> lent = Free().Zip(symbols.Chunk(PerLentKey)).ToDictionary(pair => pair.First, pair => pair.Second);
            if (lent.Values.Sum(characters => characters.Length) < symbols.Count || lent.Count > 0 && !Remap(lent, cancellationToken))
                throw new ComputerException("This keyboard has no free key to type such characters with.");
            return lent.SelectMany(key => key.Value.Select((symbol, at) => (symbol, key.Key, Shift: at == 1))).ToDictionary(one => one.symbol, one => (one.Key, one.Shift));
        }

        /// <summary>
        /// Give these keys their characters, and the other ones that were lent back what they had. In one request (XkbSetMap, which has to name
        /// all keys from the first to the last): the server tells every program about each, and window managers and Qt
        /// read the whole keyboard anew then.
        /// </summary>
        private bool Remap(IReadOnlyDictionary<byte, uint[]> characters, CancellationToken cancellationToken)
        {
            const ushort Symbols = 2;
            if (Xkb(cancellationToken) is not { } xkb)
                return false;
            byte first = _lent.Keys.Concat(characters.Keys).Min(), count = (byte)(_lent.Keys.Concat(characters.Keys).Max() - first + 1);
            XReply map = x.Ask(new XRequest(xkb, 8).U16(CoreKeyboard, 0, Symbols).U8(0, 0, first, count, 0, 0, 0, 0).U16(0).U8(new byte[6]).U16(0), cancellationToken);
            if (!map.Ok)
                return false;
            var keys = new List<byte[]>();
            for (int i = 0, at = 40; i < count; i++)
            {
                // Of a key: the types of its four groups, their number, their width, the number of symbols; then the symbols.
                byte key = (byte)(first + i);
                byte[] now = map.Data.AsSpan(at, 8 + 4 * map.U16(at + 6)).ToArray();
                at += now.Length;
                if (characters.TryGetValue(key, out uint[]? given))
                {
                    // The first types are those of keys with one symbol and with a second one for Shift.
                    byte width = (byte)given.Length;
                    _lent.TryAdd(key, now);
                    keys.Add([(byte)(width - 1), 0, 0, 0, 1, width, width, 0, .. given.SelectMany(BitConverter.GetBytes)]);
                }
                else
                    keys.Add(_lent.GetValueOrDefault(key, now));
            }
            x.Tell(new XRequest(xkb, 9).U16(CoreKeyboard, Symbols, 0).U8(map.U8(10), map.U8(11), 0, 0, first, count).U16(keys.Sum(key => key.Length / 4 - 2))
                .U8(new byte[18]).U8(keys.SelectMany(key => key).ToArray()));
            x.Sync(cancellationToken);
            foreach (byte returned in _lent.Keys.Except(characters.Keys).ToArray())
                _lent.Remove(returned);
            return true;
        }

        private void TakeBack()
        {
            if (_lent.Count > 0)
                Remap(new Dictionary<byte, uint[]>(), CancellationToken.None);
            if (_setAside is { } locks && Xkb(CancellationToken.None) != null)
                SetLocks(locks.Locks, locks.Group);
            x.Sync(CancellationToken.None);
            _setAside = null;
            _typed.Clear();
        }

        // Caps Lock off and the wanted layout on, until TakeBack.
        private void SetLocksAside(byte group, CancellationToken cancellationToken)
        {
            if (Xkb(cancellationToken) is not { } xkb)
                return;
            XReply state = x.Ask(new XRequest(xkb, 4).U16(CoreKeyboard, 0), cancellationToken);
            if (!state.Ok)
                return;
            (byte locks, byte locked) = ((byte)(state.U8(11) & CapsLock), state.U8(13));
            if (locks == 0 && locked == group)
                return;
            _setAside = (locks, locked);
            SetLocks(0, group);
        }

        private byte? Xkb(CancellationToken cancellationToken)
        {
            if (!_xkbAsked)
            {
                _xkb = x.Extension("XKEYBOARD", cancellationToken);
                if (_xkb is { } major && !x.Ask(new XRequest(major, 0).U16(1, 0), cancellationToken).Ok)
                    _xkb = null;
                _xkbAsked = true;
            }
            return _xkb;
        }

        private void SetLocks(byte locks, byte group) =>
            x.Tell(new XRequest(_xkb!.Value, 5).U16(CoreKeyboard).U8(CapsLock, locks, 1, group, 0, 0, 0, 0).U16(0));

        private void Fake(byte type, byte detail) => x.Tell(FakeInput(xtest, type, detail, 0, 0, 0));

        /// <summary>XTEST's request to act as if a key or button went down or up, or the pointer moved to a point of <paramref name="root"/>.</summary>
        public static XRequest FakeInput(byte xtest, byte type, byte detail, uint root, int pointX, int pointY) =>
            new XRequest(xtest, 2).U8(type, detail, 0, 0).U32(0, root, 0, 0).U16(pointX, pointY).U32(0, 0);
    }
}
