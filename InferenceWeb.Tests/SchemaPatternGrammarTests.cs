using System;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using TensorSharp.Runtime.Grammar;

namespace InferenceWeb.Tests;

/// <summary>
/// The grammar of a string schema with a <c>pattern</c>: it takes the JSON text of the strings that the pattern matches and no
/// other; or, where the pattern has a construct without a grammar, of every string.
/// </summary>
public class SchemaPatternGrammarTests
{
    /// <summary>Characters that mean something to a pattern, to a character class of it or of the grammar, or to JSON, and a few
    /// that do not.</summary>
    private const string Alphabet = "ab-,.\"\\\n\t 0_^$/]é一~";

    /// <summary>What never stands inside a JSON string: a control character as it is, a quote with more of the string behind it, a
    /// backslash before something it has no meaning for.</summary>
    private static readonly string[] NotJson = { "\n", "\t", "\0", "\"a", "\\a", "\\-" };

    private static GrammarMatcher Matcher(string keywords) =>
        new(Grammar.FromJsonSchema("{\"type\":\"string\"," + keywords + "}"));

    private static string Pattern(string pattern) => "\"pattern\":" + JsonSerializer.Serialize(pattern);

    private static GrammarState Follow(GrammarMatcher matcher, GrammarState state, string text)
    {
        foreach (Rune rune in text.EnumerateRunes()) state = matcher.AcceptCodePoint(state, (uint)rune.Value);
        return state;
    }

    private static string Json(string text) => string.Concat(text.Select(c => c switch
    {
        '"' => "\\\"",
        '\\' => "\\\\",
        '\n' => "\\n",
        '\r' => "\\r",
        '\t' => "\\t",
        _ => c.ToString(),
    }));

    private static bool Takes(GrammarMatcher matcher, string text) =>
        Follow(matcher, matcher.InitialState, "\"" + Json(text) + "\"").CanTerminate;

    /// <summary>
    /// Every string of up to three of the alphabet's characters, against .NET's own regular expressions.
    /// </summary>
    [Theory]
    // JSON Schema searches for a pattern: without an anchor anything may come before the match or after it
    [InlineData("ab")]
    [InlineData("^ab")]
    [InlineData("b$")]
    [InlineData("^$")]
    [InlineData("a|^b")]
    [InlineData("^a$|^b$")]
    [InlineData("^$|^[a-b-]+$")]
    [InlineData("^(a|b)$")]
    [InlineData("^(?:|a|-b)$")]
    // classes
    [InlineData("^[ab]+$")]
    [InlineData("^[a-]+$")]
    [InlineData("^[-a]+$")]
    [InlineData("^[+--]+$")]
    [InlineData("^[ -~]+$")]
    [InlineData("^[]^-]+$|^[\\]^-]+$", true)]
    [InlineData(@"^[\^\-\]]+$")]
    [InlineData(@"^[\.-_]+$")]
    [InlineData(@"^[,-\.]+$")]
    [InlineData(@"^[\u0020-\u007E]*$")]
    [InlineData(@"^[a-\u4e00]{2}$")]
    [InlineData(@"^[\u4e00-\u9fa5]{2,3}$")]
    [InlineData(@"^[\w-.]$")]
    [InlineData(@"^[\w\s-]+$")]
    [InlineData(@"^[\d,]+$")]
    [InlineData("^[^,]*$")]
    [InlineData("^[^a-b]{1,2}$")]
    [InlineData(@"^[^""\\]+$")]
    [InlineData(@"^[^\s-]+$")]
    [InlineData(@"^[\S]\D\W$")]
    [InlineData("^.{2}$")]
    [InlineData("^.*a.*$")]
    // characters that JSON writes with a backslash
    [InlineData("^\"a?\"$")]
    [InlineData(@"^a\\b$")]
    [InlineData(@"^a\nb$")]
    [InlineData(@"^\t?-$")]
    [InlineData(@"^a\/b$")]
    // quantifiers
    [InlineData("^a{2}$")]
    [InlineData("^a{0}b$")]
    [InlineData("^a{1,2}-?$")]
    [InlineData("^a{2,}$")]
    [InlineData("^(a-?)+$")]
    [InlineData("^(?:a|b0){1,2}$")]
    [InlineData("^(a|){2}b$")]
    [InlineData("^(a?b?)?0*$")]
    [InlineData("^(a*)*$")]
    [InlineData("^(a|b?)+$")]
    [InlineData("^(a?){2,}$")]
    [InlineData("a{2,}b?")]
    [InlineData("(a|ab)(b|-)?$")]
    [InlineData("a.{0,1}b|^-")]
    [InlineData("^(a?b?-?){1,2}$")]
    [InlineData("^((a|ab)-?){2,}$")]
    [InlineData("^(a|ab|b){2,3}$")]
    [InlineData("^ab|^a-b?$|ab?$|a0")]
    [InlineData("^(ab|abb?-?|a|ab|a[b-])$")]
    [InlineData("^(?:-?(a|ab|b){1,2}){1,2}$")]
    [InlineData(@"^\x61\t?$")]
    [InlineData(@"^[\x20-\x7E]+$")]
    [InlineData(@"^[^\0-\x1F]+$")]
    public void AGrammar_TakesWhatItsPatternMatches(string pattern, bool forEcmaOnly = false)
    {
        // (.NET reads `[]^-]` as one class of three characters, ECMA-262 as an empty one: such a pattern has no grammar)
        if (forEcmaOnly)
        {
            Assert.True(Takes(Matcher(Pattern(pattern)), "anything"));
            return;
        }
        var regex = new Regex(pattern, RegexOptions.ECMAScript);
        Agree(pattern, Matcher(Pattern(pattern)), regex.IsMatch);
    }

    /// <summary>
    /// A string's length beside its pattern, and several patterns of one string, which zod writes as an <c>allOf</c>: the grammar takes
    /// what agrees with all of them.
    /// </summary>
    [Theory]
    [InlineData("^a+$", null, 2, -1)]
    [InlineData("^a+$", null, 0, 2)]
    [InlineData("b", null, 1, 2)]
    [InlineData("^$|a", null, 0, 1)]
    [InlineData("^a", "b$", 0, -1)]
    [InlineData("a", "b", 0, 2)]
    [InlineData("^[ab]+$", "^[b-]*$", 2, 3)]
    [InlineData("^.*$", "^[^a]*$", 0, -1)]
    [InlineData("^b", "^(?!a)", 0, 2)]   // (the second has no grammar, and holds for every string that the first matches)
    public void AGrammar_TakesWhatAllOfItsKeywordsAllow(string pattern, string? second, int min, int max)
    {
        string keywords = second == null ? Pattern(pattern) : "\"allOf\":[{" + Pattern(pattern) + "},{" + Pattern(second) + "}]";
        if (min > 0) keywords += ",\"minLength\":" + min;
        if (max >= 0) keywords += ",\"maxLength\":" + max;
        Regex[] all = new[] { pattern, second }.OfType<string>().Select(text => new Regex(text, RegexOptions.ECMAScript)).ToArray();
        Agree(keywords, Matcher(keywords), text => text.Length >= min && (max < 0 || text.Length <= max) && all.All(regex => regex.IsMatch(text)));
    }

    /// <summary>
    /// A part that comes several times has a place in the automaton for each of its copies, but for those that another one makes
    /// superfluous. Here the copies differ in length, so that a string stands in some of them and not in others between.
    /// </summary>
    [Theory]
    [InlineData("^(a|aaa){3,}$")]
    [InlineData("^(a|aaa){1,3}$")]
    [InlineData("^(a|aaa){2}$")]
    [InlineData("^((a|aaa){2,}b?){2,}$")]
    [InlineData("^((a|aaa){0,2}b?){1,3}$")]
    [InlineData("^((a|aaa){3,}|b){2,3}$")]
    [InlineData("^(a{2,3}|b){2,3}-?$")]
    [InlineData("^((a|ab){1,2}-?){2,3}$")]
    [InlineData("^(?:(a|aaa){2,}|a-){2}$")]
    [InlineData("^((ab?){2,}-?){2,}$")]
    [InlineData("(a|aaa){2,3}-")]
    [InlineData("b(a|aaa){3,}$")]
    public void AGrammar_TakesEveryNumberOfCopies(string pattern)
    {
        var regex = new Regex(pattern, RegexOptions.ECMAScript);
        Agree(pattern, Matcher(Pattern(pattern)), regex.IsMatch, "ab-", 8);
    }

    private static void Agree(string pattern, GrammarMatcher matcher, Func<string, bool> matchesIt, string alphabet = Alphabet, int longest = 3)
    {
        int matches = 0, others = 0;
        void Check(string text, GrammarState state)
        {
            bool takes = Follow(matcher, state, "\"").CanTerminate;
            if (!text.EndsWith('\n'))   // (.NET's `$` also stands before a last line break)
            {
                bool expected = matchesIt(text);
                Assert.True(expected == takes, $"{pattern} on \"{Json(text)}\": the pattern says {expected}, its grammar {takes}");
                if (expected) matches++;
                else others++;
            }
            Assert.All(NotJson, wrong => Assert.True(Follow(matcher, state, wrong).IsDead, $"{pattern}: \"{Json(text)} goes on with {Json(wrong)}"));
            if (text.Length < longest)
                foreach (char c in alphabet) Check(text + c, Follow(matcher, state, Json(c.ToString())));
        }
        Check("", Follow(matcher, matcher.InitialState, "\""));
        Assert.True(matches > 0 && others > 0);
    }

    /// <summary>Patterns of real schemas, each with a string it matches and one it does not.</summary>
    [Theory]
    [InlineData(@"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$", "a.b-c@d-e.org", "a b@d.org")]
    [InlineData(@"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?$",
        "1.2.3-rc.1", "1.02.3")]
    [InlineData(@"^$|^(?:[0-9a-zA-Z+/]{4})*(?:(?:[0-9a-zA-Z+/]{2}==)|(?:[0-9a-zA-Z+/]{3}=))?$", "SGVsbG8=", "SGVsbG8")]
    [InlineData(@"^(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?$", "14:30:00", "14:30:00Z")]
    [InlineData(@"^[a-zA-Z\u00C0-\u017F' -]+$", "José Núñez-O'Neill", "José_")]
    [InlineData(@"^[\u4e00-\u9fa5]{2,4}$", "张伟", "一-")]
    [InlineData("^[一-龥]{2,4}$", "张伟", "一-")]
    [InlineData("^https?://", "https://example.org/a?b=\"c\"", "ftp://example.org")]
    [InlineData("@", "someone@example.org", "someone")]
    [InlineData(@"^[\w\s.,:;!?-]+$", "Two lines:\nthe second.\t- End", "a/b")]
    [InlineData(@"^\S+$", "a-b", "a\u00A0b")]
    [InlineData(@"^[\--\/]+$", "-./", ",")]   // (a range from the dash on, which .NET reads as two characters)
    [InlineData("^[😀-🙏]+$", "😀🙏", "☺")]
    [InlineData(@"^[\uD83D\uDE00-\uD83D\uDE4F]$", "😀", "a")]
    [InlineData("^.$", "😀", "ab")]
    [InlineData(@"^(0-|\d:)$", "7:", "7-")]
    [InlineData("^a😀?b$", "a😀b", "a☺b")]
    public void AGrammar_ServesThePatternsOfSchemas(string pattern, string good, string bad)
    {
        GrammarMatcher matcher = Matcher(Pattern(pattern));
        Assert.True(Takes(matcher, good));
        Assert.False(Takes(matcher, bad));
    }

    /// <summary>What has no grammar leaves its string free, and the rest of the schema as it is.</summary>
    [Theory]
    [InlineData("(?<=a)b")]
    [InlineData("^(?!a)b$")]
    [InlineData("^(?<name>a)$")]
    [InlineData(@"^(a)\1$")]
    [InlineData(@"\bword\b")]
    [InlineData(@"^\p{L}+$")]
    [InlineData("^a+?$")]
    [InlineData("a^b")]
    [InlineData("a$b")]
    [InlineData("^(^a$)$")]
    [InlineData("^a{2,1}$")]
    [InlineData("^a{2,99999999999}$")]
    [InlineData("^[a$")]
    [InlineData("^[b-a]$")]
    [InlineData("^(a$")]
    [InlineData("^a)$")]
    [InlineData("^a{,2}$")]
    [InlineData("^+$")]
    [InlineData(@"^\ud83d$")]
    [InlineData(@"^\u0001$")]
    [InlineData("^a\\")]
    // what an automaton of a sensible size cannot tell apart
    [InlineData("^(a|b)*a(a|b){30}$")]
    [InlineData("^((a{0,30}){0,30}){0,30}$")]
    [InlineData("^(((a{0,99}){0,99}){0,99}){0,99}$")]
    public void APatternWithoutAGrammar_LeavesItsStringFree(string pattern)
    {
        var matcher = new GrammarMatcher(Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{\"s\":{\"type\":\"string\"," + Pattern(pattern)
            + "},\"n\":{\"type\":\"integer\"}},\"required\":[\"s\",\"n\"],\"additionalProperties\":false}"));
        GrammarState state = Follow(matcher, matcher.InitialState, "{\"s\": \"anything \\\"at\\\" all\", \"n\": ");
        Assert.True(Follow(matcher, state, "7}").CanTerminate);
        Assert.True(Follow(matcher, state, "\"7\"").IsDead);
    }

    [Fact]
    public void GroupsWithoutAnEnd_LeaveTheStringFree() =>
        Assert.True(Takes(Matcher(Pattern("^" + new string('(', 100_000) + "a" + new string(')', 100_000) + "$")), "anything"));

    /// <summary>Alternatives that begin alike share what they have in common, of which there may be more than calls inside calls.</summary>
    [Fact]
    public void AlternativesThatPartLate_AreHeldTo()
    {
        string common = new('a', 20_000);
        GrammarMatcher matcher = Matcher(Pattern($"^({common}b|{common}c|{common[..150]}d)$"));
        GrammarState state = Follow(matcher, matcher.InitialState, "\"" + common);
        Assert.True(Follow(matcher, state, "b\"").CanTerminate);
        Assert.True(Follow(matcher, state, "c\"").CanTerminate);
        Assert.True(Follow(matcher, state, "d").IsDead);
        Assert.True(Takes(matcher, common[..150] + "d"));
        Assert.False(Takes(matcher, common[..150] + "b"));
    }

    /// <summary>
    /// A reply may match a pattern in as many ways as it has characters. Each was followed by itself, with its own count of what it had
    /// matched, and a thousand characters took half a minute: at any time a reply stands at one place of the pattern.
    /// </summary>
    [Theory]
    [InlineData(".{10,2000}", "name of")]
    [InlineData(".{1,4000}", "")]
    [InlineData("^.{10,2000}$", "name of")]
    [InlineData("a.{0,2000}b", "name of")]
    [InlineData("[a-z ]{3,2000}@?", "NAME OF")]
    [InlineData(@"^(\w+\W*){10,1000}$", "name of a, b")]
    [InlineData(@"^(\S+\s?){1,1000}$", " name")]
    [InlineData("^([a-z]|[a-z ,]{2}|name |[0-9])*$", "Name of")]
    [InlineData("^(.*a|n.*)*$", "of")]
    [InlineData(null, "name of person 1000")]
    public void ALongReply_StandsAtOnePlaceOfAPattern(string? pattern, string other)
    {
        pattern ??= string.Join('|', Enumerable.Range(0, 600).Select(i => "name of person " + i * 7919 % 1000 + "[^0]"));
        GrammarMatcher matcher = Matcher(Pattern(pattern));
        Assert.False(Takes(matcher, other));
        GrammarState state = Follow(matcher, matcher.InitialState, "\"");
        for (int i = 0; i < 1000; i++)
        {
            state = matcher.AcceptCodePoint(state, "name of person 0, a b c "[i % 24]);
            Assert.InRange(state.Stacks.Length, 1, 40);   // (of the ways on from there one for each kind of character)
        }
        Assert.True(Follow(matcher, state, "\"").CanTerminate);
    }

    /// <summary>Of a string that a pattern holds for, whatever comes next, nothing is counted any more.</summary>
    [Theory]
    [InlineData(".{10,2000}")]
    [InlineData("^.{10,2000}")]
    public void APatternThatHolds_HasNoMorePlaces(string pattern) =>
        Assert.InRange(Grammar.FromJsonSchema("{\"type\":\"string\"," + Pattern(pattern) + "}").RuleCount, 11, 100);

    /// <summary>No text begins that cannot end: neither where only a character that JSON does not write could follow, nor where the
    /// string is as long as it may be.</summary>
    [Theory]
    [InlineData("^(a\\x01|b)$", "", "a")]
    [InlineData("^(a\\x01|b)$", "", "bb")]
    [InlineData("^(ab-|b)$", ",\"maxLength\":2", "a")]
    [InlineData("^a+$", ",\"maxLength\":2", "aaa")]
    public void ATextThatCannotEnd_DoesNotBegin(string pattern, string length, string text)
    {
        GrammarMatcher matcher = Matcher(Pattern(pattern) + length);
        GrammarState state = Follow(matcher, matcher.InitialState, "\"" + text[..^1]);
        Assert.False(state.IsDead);
        Assert.True(Follow(matcher, state, text[^1..]).IsDead);
    }

    /// <summary>A pattern that a schema has more than once is compiled once, but for each length of its own.</summary>
    [Fact]
    public void OnePatternOfSeveralStrings_KeepsTheLengthOfEach()
    {
        var matcher = new GrammarMatcher(Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"pattern\":\"^x+$\",\"maxLength\":2},"
            + "\"b\":{\"type\":\"string\",\"pattern\":\"^x+$\",\"maxLength\":3},\"c\":{\"type\":\"string\",\"pattern\":\"^x+$\"}},\"required\":[\"a\",\"b\",\"c\"],\"additionalProperties\":false}"));
        GrammarState state = Follow(matcher, matcher.InitialState, "{\"a\": \"xx");
        Assert.True(Follow(matcher, state, "x").IsDead);
        state = Follow(matcher, state, "\", \"b\": \"xxx");
        Assert.True(Follow(matcher, state, "x").IsDead);
        Assert.True(Follow(matcher, state, "\", \"c\": \"xxxxx\"}").CanTerminate);
    }

    /// <summary>The states of a pattern beside a length are the product of both. Where that is too many the pattern holds alone.</summary>
    [Fact]
    public void ALengthThatMultipliesAPattern_IsLeftOut()
    {
        GrammarMatcher matcher = Matcher(Pattern("^([a-z]{1,40}-)+$") + ",\"maxLength\":90000");
        Assert.True(Takes(matcher, "a-row-"));
        Assert.False(Takes(matcher, "a-row"));
    }

    /// <summary>What the patterns of a schema may cost, they may together: a hundred that are too large took a hundred times as long.</summary>
    [Fact]
    public void PatternsBeyondWhatASchemaMayCost_AreLeftOut()
    {
        static Grammar Behind(int large) => Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{"
            + string.Concat(Enumerable.Range(0, large).Select(i => $"\"p{i}\":{{\"type\":\"string\",{Pattern("^(a|b)*a(a|b){" + (30 + i) + "}$")}}},"))
            + "\"last\":{\"type\":\"string\"," + Pattern("^a$") + "}},\"required\":[\"last\"],\"additionalProperties\":false}");
        foreach ((int large, bool held) in new[] { (2, true), (100, false) })
        {
            var matcher = new GrammarMatcher(Behind(large));
            Assert.Equal(held, Follow(matcher, matcher.InitialState, "{\"last\": \"b").IsDead);
            Assert.True(Follow(matcher, matcher.InitialState, "{\"last\": \"a\"}").CanTerminate);
        }
    }

    /// <summary>Every validator checks a pattern and not every one a format: the grammar keeps to the pattern where it has both, and to
    /// the format where the pattern has no grammar.</summary>
    [Theory]
    [InlineData("^\\d{2}:\\d{2}$", "time", "14:30", "14:30:00Z")]
    [InlineData("^(?=2)", "date", "2026-12-27", "2026")]
    public void APattern_ComesBeforeAFormat(string pattern, string format, string good, string bad)
    {
        GrammarMatcher matcher = Matcher("\"format\":\"" + format + "\"," + Pattern(pattern));
        Assert.True(Takes(matcher, good));
        Assert.False(Takes(matcher, bad));
    }
}
