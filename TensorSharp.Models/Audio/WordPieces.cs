// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Globalization;

namespace TensorSharp.Models.Audio
{
    /// <summary>Where the words of a text end that comes in a model's tokens.</summary>
    public static class WordPieces
    {
        /// <summary>A word goes on, or may, from one token to the next: one without text is a part of a character, or not known yet.</summary>
        public static bool GoOn(string token, string next) => token.Length > 0 && IsWithin(token[^1]) && (next.Length == 0 || IsWithin(next[0]));

        /// <summary>It is part of a word of a writing that sets its words apart. (Those that do not come after all others in Unicode, but for the Korean one.)</summary>
        private static bool IsWithin(char c) => c is < '\u2e80' or >= '\uac00' and <= '\ud7a3'
            && (char.IsLetterOrDigit(c) || c is '\'' or '\u2019' || char.GetUnicodeCategory(c) is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark);
    }
}
