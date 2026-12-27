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
    public void AGrammar_TakesWhatItsPatternMatches(string pattern, bool forEcmaOnly = false)
    {
        // (.NET reads `[]^-]` as one class of three characters, ECMA-262 as an empty one: such a pattern has no grammar)
        if (forEcmaOnly)
        {
            Assert.True(Takes(Matcher(Pattern(pattern)), "anything"));
            return;
        }
        var regex = new Regex(pattern, RegexOptions.ECMAScript);
        GrammarMatcher matcher = Matcher(Pattern(pattern));
        int matches = 0, others = 0;
        void Check(string text, GrammarState state)
        {
            bool takes = Follow(matcher, state, "\"").CanTerminate;
            if (!text.EndsWith('\n'))   // (.NET's `$` also stands before a last line break)
            {
                bool expected = regex.IsMatch(text);
                Assert.True(expected == takes, $"{pattern} on \"{Json(text)}\": the pattern says {expected}, its grammar {takes}");
                if (expected) matches++;
                else others++;
            }
            Assert.All(NotJson, wrong => Assert.True(Follow(matcher, state, wrong).IsDead, $"{pattern}: \"{Json(text)} goes on with {Json(wrong)}"));
            if (text.Length < 3)
                foreach (char c in Alphabet) Check(text + c, Follow(matcher, state, Json(c.ToString())));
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
    [InlineData("^(a*)*$")]
    [InlineData("^(a|b?)+$")]
    [InlineData("^(a?){2,}$")]
    [InlineData("^[a$")]
    [InlineData("^[b-a]$")]
    [InlineData("^(a$")]
    [InlineData("^a)$")]
    [InlineData("^a{,2}$")]
    [InlineData("^+$")]
    [InlineData(@"^\ud83d$")]
    [InlineData(@"^\u0001$")]
    [InlineData("^a\\")]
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
