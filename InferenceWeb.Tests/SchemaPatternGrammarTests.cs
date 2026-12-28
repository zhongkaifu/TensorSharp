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

    private static bool Takes(GrammarMatcher matcher, string text) => TakesJson(matcher, Json(text));

    private static bool TakesJson(GrammarMatcher matcher, string json) =>
        Follow(matcher, matcher.InitialState, "\"" + json + "\"").CanTerminate;

    /// <summary>The same characters by their numbers, but for letters, digits and the like where those are <paramref name="plain"/>;
    /// and a slash with the backslash that some write before it.</summary>
    private static string Numbered(string text, bool plain) => string.Concat(text.Select((c, i) =>
        plain && c is >= ' ' and <= '~' and not ('"' or '\\') ? c == '/' ? "\\/" : c.ToString()
        : "\\u" + ((int)c).ToString(i % 2 == 0 ? "x4" : "X4")));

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
                // Written in another way it is the same string. (Letters by their numbers a grammar need not take: no model writes them so.)
                Assert.True(expected == TakesJson(matcher, Numbered(text, plain: true)), $"{pattern} on \"{Numbered(text, plain: true)}\": {expected}");
                Assert.True(expected || !TakesJson(matcher, Numbered(text, plain: false)), $"{pattern} on \"{Numbered(text, plain: false)}\"");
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
        Assert.True(TakesJson(matcher, Numbered(good, plain: true)));
        Assert.False(TakesJson(matcher, Numbered(bad, plain: true)));
    }

    /// <summary>
    /// What a model may write by its number, or with a backslash that JSON allows and does not need, in a string whose pattern is about
    /// something else: the pattern held such a string to one way of writing it, and the reply had to go on with another character.
    /// </summary>
    [Theory]
    [InlineData("^https?://", "https:\\/\\/example.org\\/a", true)]
    [InlineData("^https?://", "http:\\/\\/\\u4f8b\\u5B50", true)]
    [InlineData("^https?://", "ftp:\\/\\/example.org", false)]
    [InlineData("^.{2}$", "\\ud83d\\ude00a", true)]          // one character of two halves
    [InlineData("^.{2}$", "\\ud83d\\ude00", false)]
    [InlineData("^.{2}$", "\\ud83d\\u0061", false)]          // a half with no other
    [InlineData("^.{2}$", "\\ude00a", false)]
    [InlineData("^[😀-😎]$", "\\uD83D\\uDE0e", true)]
    [InlineData("^[😀-😎]$", "\\ud83d\\ude0f", false)]
    [InlineData("^[😀-😎]$", "\\ud83c\\ude00", false)]
    [InlineData("^[😀-𠀀]$", "\\ud83d\\uddff", false)]
    [InlineData("^[😀-𠀀]$", "\\ud83e\\udd00", true)]
    [InlineData("^[😀-𠀀]$", "\\ud840\\udc00", true)]
    [InlineData("^[😀-𠀀]$", "\\ud840\\udc01", false)]
    [InlineData("^[^a]$", "\\udbff\\udfff", true)]
    [InlineData("^[^a]$", "\\u0000", true)]
    [InlineData("^[^a]$", "\\u0061", false)]
    [InlineData("^[^a]$", "\\ud800", false)]
    [InlineData("^[^a]$", "\\uffff", true)]
    [InlineData("^(a\\x01|b)$", "a\\u0001", true)]
    [InlineData("^(a\\x01|b)$", "a", false)]
    [InlineData("^[^\\x01]$", "\\u0001", false)]
    [InlineData("^[^\\x01]$", "\\u0002", true)]
    [InlineData("^[\\u4e00-\\u9fa5]$", "\\u4DFF", false)]
    [InlineData("^[\\u4e00-\\u9fa5]$", "\\u4e00", true)]
    [InlineData("^[\\u4e00-\\u9fa5]$", "\\u9fa5", true)]
    [InlineData("^[\\u4e00-\\u9fa5]$", "\\u9FA6", false)]
    public void ACharacter_MayBeWrittenByItsNumber(string pattern, string json, bool taken) =>
        Assert.Equal(taken, TakesJson(Matcher(Pattern(pattern)), json));

    /// <summary>Of a word's letters no model writes one by its number, and a grammar that offered it had twice as many ways on at each: where
    /// nothing but letters, digits and signs can stand, there is no other way to write them.</summary>
    [Theory]
    [InlineData("^[a-z]{3}$", "\\u0061bc", false)]
    [InlineData("^[A-Z]{2}-\\d+$", "A\\u0042-7", false)]
    [InlineData("^https?://", "https:\\u002f\\u002f", false)]
    [InlineData("^[a-zé]{3}$", "\\u0061b\\u00e9", true)]
    public void Letters_StandForThemselves(string pattern, string json, bool taken) =>
        Assert.Equal(taken, TakesJson(Matcher(Pattern(pattern)), json));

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
    [InlineData(@"^(a|\ud83d)$")]     // half of a character among others, too: what its strings are no text can say
    [InlineData(@"^a[\ud800-\udfff]?$")]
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
            Assert.InRange(state.Stacks.Tops.Length, 1, 40);   // (of the ways on from there one for each kind of character)
        }
        Assert.True(Follow(matcher, state, "\"").CanTerminate);
    }

    /// <summary>Of a string that a pattern holds for, whatever comes next, nothing is counted any more.</summary>
    [Theory]
    [InlineData(".{10,2000}")]
    [InlineData("^.{10,2000}")]
    public void APatternThatHolds_HasNoMorePlaces(string pattern) =>
        Assert.InRange(Grammar.FromJsonSchema("{\"type\":\"string\"," + Pattern(pattern) + "}").RuleCount, 11, 100);

    /// <summary>No text begins that cannot end, as where the string is as long as it may be.</summary>
    [Theory]
    [InlineData("^(ab|b)$", "", "bb")]
    [InlineData("^(ab-|b)$", ",\"maxLength\":2", "a")]
    [InlineData("^a+$", ",\"maxLength\":2", "aaa")]
    public void ATextThatCannotEnd_DoesNotBegin(string pattern, string length, string text)
    {
        GrammarMatcher matcher = Matcher(Pattern(pattern) + length);
        GrammarState state = Follow(matcher, matcher.InitialState, "\"" + text[..^1]);
        Assert.False(state.IsDead);
        Assert.True(Follow(matcher, state, text[^1..]).IsDead);
    }

    /// <summary>A question with a long answer has thousands of places, and at each of them several kinds of characters go on to the same
    /// next one: they count as the one way that they are.</summary>
    [Theory]
    [InlineData("^(Answer|Question|Summary|Result): .{1,8000}$", "Answer: yes", "Reply: yes")]
    [InlineData("^[^<>&'\"]{1,60000}$", "a name", "a <b>")]
    public void ALongAnswer_IsHeldToItsBeginning(string pattern, string good, string bad)
    {
        GrammarMatcher matcher = Matcher(Pattern(pattern));
        Assert.True(Takes(matcher, good));
        Assert.False(Takes(matcher, bad));
    }

    /// <summary>A state of ninety thousand optional characters goes on to as many, at each of the characters that the text behind them tells
    /// apart. Following them took all of a machine's memory before the pattern was given up.</summary>
    [Theory]
    [InlineData("^(.?){90000}", 0)]
    [InlineData("^(.?){90000}", 3000)]
    [InlineData("^([a-m]?[g-z]?[0-9]?é?){20000}", 0)]
    public void AStateOfManyPlaces_IsCountedBeforeItIsFilled(string pattern, int length)
    {
        string text = string.Concat(Enumerable.Range(0, length).Select(i => (char)(0x4E00 + i)));
        long before = GC.GetAllocatedBytesForCurrentThread();
        Assert.True(Takes(Matcher(Pattern(pattern + text + "$")), "anything -"));
        Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 1L << 30);
    }

    /// <summary>Beside a long text of its own characters a class stands without another one of them in every state. Written out, thousands of
    /// scattered characters hundreds of times are gigabytes.</summary>
    [Fact]
    public void ManyLargeSets_AreCountedBeforeTheyAreWritten()
    {
        string scattered = string.Concat(Enumerable.Range(0, 10_000).Select(i => (char)(0x4E00 + 2 * i))), own = string.Concat(Enumerable.Range(0, 800).Select(i => (char)(0xAC00 + i)));
        long before = GC.GetAllocatedBytesForCurrentThread();
        Assert.True(Takes(Matcher(Pattern($"^(?:[{scattered}{own[0]}-{own[^1]}]*|{own}#)$")), "anything"));
        Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 1L << 30);
    }

    /// <summary>A nullable string keeps its patterns, however many there are.</summary>
    [Theory]
    [InlineData("\"pattern\":\"^a\"")]
    [InlineData("\"allOf\":[{\"pattern\":\"^a\"},{\"pattern\":\"b$\"}]")]
    public void ANullableString_KeepsItsPatterns(string keywords)
    {
        var matcher = new GrammarMatcher(Grammar.FromJsonSchema("{\"type\":[\"string\",\"null\"]," + keywords + "}"));
        Assert.True(Takes(matcher, "a-b"));
        Assert.False(Takes(matcher, "b"));
        Assert.True(Follow(matcher, matcher.InitialState, "null").CanTerminate);
        Assert.True(Follow(matcher, matcher.InitialState, "7").IsDead);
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

    /// <summary>What stands beside a pattern in a part of an <c>allOf</c> holds as well: its values, its length, its type.</summary>
    [Theory]
    [InlineData("\"enum\":[\"ab\",\"ac\"]", "ac", "ad")]
    [InlineData("\"const\":\"ab\"", "ab", "ac")]
    [InlineData("\"maxLength\":3", "abc", "abcd")]
    [InlineData("\"minLength\":2", "ab", "a")]
    public void WhatStandsBesideThePatternOfAPart_Holds(string keywords, string good, string bad)
    {
        var matcher = new GrammarMatcher(Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{\"v\":{\"type\":[\"string\",\"null\"],\"allOf\":[{\"type\":\"string\","
            + Pattern("^a") + "," + keywords + "}]}},\"required\":[\"v\"],\"additionalProperties\":false}"));
        bool TakesValue(string json) => Follow(matcher, matcher.InitialState, "{\"v\":" + json + "}").CanTerminate;
        Assert.True(TakesValue("\"" + good + "\""));
        Assert.False(TakesValue("\"" + bad + "\""));
        Assert.False(TakesValue("null"));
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
