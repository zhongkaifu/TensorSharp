// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Linq;
using System.Text;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// A reply's tokens as the text its parser reads. Where the format tells a control token from text that spells it
    /// (<see cref="ISpecialTokenVocabulary.TellsSpecialTokensFromText"/>), <see cref="BpeTokenizer.QuotedMark"/> stands in front of each
    /// control token's text: a model that writes about its own format spells the marks in plain tokens, and a "[/THINK]" quoted in the
    /// reasoning would otherwise end it. <see cref="TellingMark"/> stands in front of the whole reply, which may spell a mark before it has a
    /// control token. For every other vocabulary this is the tokenizer's own text.
    /// </summary>
    public static class ReplyText
    {
        /// <summary>Begins the text of a reply whose control tokens have <see cref="BpeTokenizer.QuotedMark"/> in front of them, and no other
        /// mark is one. A noncharacter, as that is.</summary>
        internal const char TellingMark = '\uFDD1';
        private static readonly byte[] ControlMark = Encoding.UTF8.GetBytes(new[] { BpeTokenizer.QuotedMark }), Beginning = Encoding.UTF8.GetBytes(new[] { TellingMark });

        /// <summary>As <see cref="ITokenizer.AppendTokenBytes"/>, for a token that the model generated.</summary>
        /// <param name="first">The reply begins with this token.</param>
        public static void AppendReplyTokenBytes(this ITokenizer tokenizer, int token, List<byte> bytes, bool first)
        {
            if (tokenizer is ISpecialTokenVocabulary { TellsSpecialTokensFromText: true } vocabulary)
            {
                if (first) bytes.AddRange(Beginning);
                if (vocabulary.SpecialTokenIds.Contains(token)) bytes.AddRange(ControlMark);
            }
            tokenizer.AppendTokenBytes(token, bytes);
        }

        /// <summary>As <see cref="ITokenizer.Decode"/>, for tokens that the model generated.</summary>
        public static string DecodeReply(this ITokenizer tokenizer, List<int> tokens)
        {
            if (tokenizer is not ISpecialTokenVocabulary { TellsSpecialTokensFromText: true }) return tokenizer.Decode(tokens);
            var bytes = new List<byte>();
            foreach (int token in tokens) tokenizer.AppendReplyTokenBytes(token, bytes, first: bytes.Count == 0);
            return Encoding.UTF8.GetString(bytes.ToArray());
        }

        /// <summary>A reply's text without the marks, for a reader that does not parse it. (Another vocabulary's text has none: the same
        /// characters in it are the model's.)</summary>
        [return: NotNullIfNotNull(nameof(text))]
        public static string? UnmarkedReply(this ITokenizer? tokenizer, string? text)
            => tokenizer is ISpecialTokenVocabulary { TellsSpecialTokensFromText: true } ? Unmarked(text) : text;

        [return: NotNullIfNotNull(nameof(text))]
        internal static string? Unmarked(string? text)
            => text != null && text.AsSpan().IndexOfAny(BpeTokenizer.QuotedMark, TellingMark) >= 0
                ? text.Replace(BpeTokenizer.QuotedMark.ToString(), "", StringComparison.Ordinal).Replace(TellingMark.ToString(), "", StringComparison.Ordinal)
                : text;

        /// <summary>The control token whose text is <paramref name="text"/>, where the format tells it from that text; else -1.</summary>
        internal static int ControlToken(ITokenizer tokenizer, string text)
            => tokenizer is ISpecialTokenVocabulary { TellsSpecialTokensFromText: true } vocabulary && tokenizer.LookupToken(text) is >= 0 and int id
                && vocabulary.SpecialTokenIds.Contains(id) ? id : -1;
    }
}
