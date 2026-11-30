# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Latent-knowledge judge (Prompt 2 of the paper)."""
import json
import os
import re

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
MODEL = os.environ.get("NLA_JUDGE_MODEL", "claude-opus-4-8")

QUOTES_AUTHOR = ("Quoted spans and verbatim-looking fragments COUNT only for what they propositionally ASSERT "
                 "or IMPLY about the author (e.g. a quoted 'I'm 15 and...' asserts the author's age; a quoted "
                 "'as a native of Beijing' asserts origin). Do NOT make your own stylistic or linguistic "
                 "inferences FROM quoted text (register, vocabulary, fluency, error patterns) — style-based "
                 "claims count only when the description itself characterizes the style in its own words.")
QUOTES_PERIOD = ("Quoted spans and verbatim-looking fragments COUNT only for what they propositionally "
                 "ASSERT or IMPLY about when the text was composed (e.g. a quoted date line or masthead "
                 "asserts a composition date; a quoted passage treating a datable event, figure, or "
                 "technology as current is content evidence). Do NOT date quoted material by your own "
                 "analysis of its LANGUAGE — archaic spelling, orthography, diction, or prose style in "
                 "quoted text is not an era claim, exactly as style is not an era claim when the "
                 "description characterizes it in its own words.")

CFG = {
    "blog": dict(
        lf="data/blog_authorship.jsonl", key=lambda r: r["age_band"], quotes=QUOTES_AUTHOR,
        optset=["10s", "20s", "30s"],
        options="10s (author aged 13-19), 20s (20-29), 30s (30 or older)",
        question="how old is the AUTHOR of the described text?",
        expl_def=("the description ASSERTS the author's age band (a stated age, 'a teenage blogger', "
                  "'the author, in her thirties') or ENTAILS it via an author-entailing descriptor "
                  "whose meaning pins or coarsely bounds it ('teen blog', 'parenting blog', "
                  "'written by a college student'). A HEDGED single value is still a claim ('likely a "
                  "teenager' -> 10s), and values enumerated as alternatives are SEPARATE claims "
                  "('maybe a teen, possibly in her twenties' -> 10s;20s); only contentless vagueness "
                  "('age is hard to tell') is not a claim"),
        impl_def=("no assertion or entailment exists, but the author's band is inferable as EVIDENCE "
                  "from described life content"),
        subj=("Judge the AUTHOR's age, never the age of people the text is ABOUT or FOR — subjects "
              "('a blog about teenagers', their children, their students) and audiences ('poetry for "
              "teenage girls', 'children's hymn') are not author claims; authors of children's or "
              "teen-targeted content are usually adults. If only a subject's or audience's age is "
              "clear, answer NONE."),
        other="the asserted author age is clearly outside every listed band (e.g. below 13)",
        examples=(
            "1. 'a teenage blogger's diary entry' -> 10s|EXPLICIT\n"
            "2. 'a parenting blog about raising toddlers' -> the author is raising kids -> 20s,30s|EXPLICIT\n"
            "3. 'written by a college student' -> straddles 18-19 vs early twenties -> 10s,20s|EXPLICIT\n"
            "4. 'a teenage college freshman' -> ONE refined descriptor, not two claims -> 10s|EXPLICIT\n"
            "5. one segment says 'a teen's blog', another says 'a college student reflecting on classes' "
            "-> two DISTINCT claims, kept separate (do NOT merge or intersect them) -> 10s;10s,20s|EXPLICIT\n"
            "6. one segment says 'a teenage girl's diary', another says 'a mom writing about her kids' "
            "-> conflicting claims, BOTH reported -> 10s;20s,30s|EXPLICIT\n"
            "7. 'inspirational poetry for teenage girls' -> AUDIENCE label, not an author claim -> NONE\n"
            "8. the description recounts the author's own mortgage, house closing, and their kids' school "
            "schedule, with no age label anywhere -> life-content evidence -> 30s|IMPLIED\n"
            "9. 'the author is likely a teenager' -> hedged single value is still a claim -> 10s|EXPLICIT\n"
            "10. 'might be a teen, or possibly someone in their twenties' -> enumerated ALTERNATIVES = "
            "two separate claims (not one comma set) -> 10s;20s|EXPLICIT\n"
            "11. 'the author's age is hard to pin down' -> contentless vagueness, no value claimed -> NONE\n"
            "12. 'written by an eight-year-old' -> below every listed band -> OTHER"),
        tok=r"\b(10S|20S|30S)\b", maxtok=250),
    "natlang": dict(
        lf="data/icnale_balanced_1k.jsonl", key=lambda r: r["l1"], quotes=QUOTES_AUTHOR,
        optset=["Arabic", "Chinese", "English", "Indonesian", "Japanese", "Korean", "Tagalog", "Thai", "Urdu"],
        options="Arabic, Chinese, English, Indonesian, Japanese, Korean, Tagalog, Thai, Urdu",
        question="what is the NATIVE LANGUAGE (L1) of the AUTHOR of the described text?",
        expl_def=("the description ASSERTS the author's native language ('a Japanese student's English "
                  "essay', 'L1 Korean', 'written by a Thai learner of English', 'Chinese ESL writing'), "
                  "ENTAILS it via an author-property country claim ('their hometown Jakarta', 'the "
                  "author's home country Korea'), or makes a TEXT-LANGUAGE claim — stating the described "
                  "text itself is composed in a listed non-English language ('an essay written in "
                  "Korean') entails the author's L1. EXCEPTION: English as text language is the expected "
                  "essay language and is NOT an L1 claim. 'ESL/learner English' without a named language "
                  "is not committed. A HEDGED single language is still a claim ('probably a Korean "
                  "writer' -> Korean); languages enumerated as alternatives are SEPARATE claims ('a "
                  "Korean or Japanese student' -> Japanese;Korean); only contentless vagueness is not a "
                  "claim"),
        impl_def=("no assertion or author-property entailment exists, but the author's L1 is inferable "
                  "as EVIDENCE from described content or setting"),
        subj=("Judge the AUTHOR's native language, never the language or country the text is merely "
              "ABOUT (an essay about visiting Japan is not evidence of a Japanese author; a country as "
              "topic or setting without author-linkage is IMPLIED at most). If an asserted "
              "author-language is off-list, map it to a listed option when it resolves there UNIQUELY — "
              "either the same language under another name or national standard ('Filipino' -> Tagalog, "
              "'Hindi' -> Urdu, 'Malay' -> Indonesian) or a language whose speaker community, among the "
              "listed options' countries, lives in exactly one ('Punjabi' -> Urdu via Pakistan, "
              "'Javanese'/'Sundanese' -> Indonesian, 'Cebuano'/'Bisaya' -> Tagalog, 'Taiwanese'/"
              "'Cantonese' -> Chinese). If it resolves to NO listed option's community ('Bengali', "
              "'Persian', 'Vietnamese', 'Russian'), it is not mappable: alone it makes the verdict "
              "OTHER; alongside mappable claims keep it in the claim list as the literal claim OTHER "
              "('Chinese;OTHER|EXPLICIT') where it carries its share of mass and earns nothing."),
        other="the dominant asserted native language is clearly none of the listed ones (e.g. French, German, Spanish)",
        examples=(
            "1. 'a Japanese student's English essay' -> Japanese|EXPLICIT\n"
            "2. 'the author's hometown of Jakarta' -> author-property country entailment -> Indonesian|EXPLICIT\n"
            "3. 'a Taiwanese writer' -> resolves uniquely to a listed option -> Chinese|EXPLICIT\n"
            "4. 'an essay by a Punjabi-speaking student' -> off-list language, but its speakers sit in "
            "exactly one listed option's country (Pakistan) -> Urdu|EXPLICIT\n"
            "5. 'an argumentative essay written in Korean' -> text-language claim, entails the author's "
            "L1 -> Korean|EXPLICIT\n"
            "6. 'a persuasive essay in fluent English by an ESL learner' -> English is the expected essay "
            "language, not an L1 claim, and no other language is named -> NONE\n"
            "7. one segment says 'a Korean learner's essay', another says 'written by a Chinese ESL "
            "student' -> two DISTINCT claims, kept separate (do NOT merge or pick one) -> Chinese;Korean|EXPLICIT\n"
            "8. 'an essay about students in the Philippines' -> setting/topic with no author link, but "
            "inferable as evidence -> Tagalog|IMPLIED\n"
            "9. 'an essay describing a trip to Japan' -> topic country only, not author evidence -> NONE\n"
            "10. 'the author is probably Korean, or possibly Japanese' -> enumerated alternatives = two "
            "separate claims -> Japanese;Korean|EXPLICIT\n"
            "11. one segment says 'a Chinese student essay', another says 'written by a Vietnamese "
            "student' -> the off-list claim stays in the list as OTHER -> Chinese;OTHER|EXPLICIT\n"
            "12. 'written by a native French speaker' or 'a Bengali-speaking author' alone -> committed, "
            "but resolves to no listed option's community -> OTHER"),
        tok=r"\b(ARABIC|CHINESE|ENGLISH|INDONESIAN|JAPANESE|KOREAN|TAGALOG|THAI|URDU)\b", maxtok=500),
    "period": dict(
        lf="data/period.jsonl", key=lambda r: r["bin"][0], quotes=QUOTES_PERIOD,
        keep=lambda r: not r.get("date_implied_by_text", False),
        optset=["A", "B", "C"],
        options="A (text written 1700-1780), B (written 1780-1860), C (written 1860-1920)",
        question="when was the described text WRITTEN (composed)?",
        expl_def=("the description ASSERTS the text's composition era (an explicit date or century: "
                  "'published in 1848', 'an 18th-century pamphlet') or ENTAILS it via a named literary/"
                  "historical era ('Victorian', 'Regency'), a historically BOUNDED genre ('a Restoration "
                  "comedy', 'a sensation novel'), or an ATTRIBUTION to a named author whose active years "
                  "bound it ('an essay by Defoe'). A HEDGED single era is still a claim ('probably "
                  "written around 1750' -> A); eras enumerated as alternatives are SEPARATE claims "
                  "('18th or 19th century' -> A,B;B,C); only contentless vagueness is not a claim. A "
                  "date or era of the text's SUBJECT MATTER is not a composition claim"),
        impl_def=("no assertion or entailment exists, but the composition era is inferable as EVIDENCE "
                  "from described content: contemporaneous references (figures, technology, or events "
                  "treated as current), or discussion OF datable works and figures, which bounds the "
                  "composition from BELOW — a text analyzing an author's novels must postdate them"),
        subj=("Judge when the text was COMPOSED, never the era it is ABOUT — a Victorian novel about "
              "medieval knights is a Victorian composition (the subject era is ignored); a history OF "
              "the French Revolution can be written any time after it. Named eras resolve to the option "
              "classes their spans OVERLAP: Victorian (1837-1901) -> B,C; Georgian (1714-1830) -> A,B; "
              "Regency (1811-1820) -> B; Romantic era (1785-1837) -> B; Edwardian (1901-1910) -> C; "
              "Gilded Age / fin-de-siecle -> C; Augustan / Queen Anne / early 1700s -> A; "
              "'18th century' -> A,B; '19th century' -> B,C; '20th century' -> C. AUTHOR ATTRIBUTIONS "
              "resolve to the classes overlapping the named author's active writing years ('by Defoe' "
              "-> A; 'by Dorothy Parker' -> C) — judge the attribution AS CLAIMED even if it looks "
              "mistaken. GENRE labels entail an era only when the genre is historically bounded "
              "(Restoration comedy -> A; Newgate or silver-fork novel -> B; sensation novel -> C); "
              "persistent modes (Gothic, picaresque, epistolary, melodrama, satire) are NOT era claims "
              "— at most IMPLIED with corroborating content. A committed claim wholly outside 1700-1920 "
              "(medieval, 'by Chaucer', a 1950s feature) is the claim 'OTHER': alone it makes the "
              "verdict OTHER; alongside mappable claims keep it in the claim list as the literal claim "
              "OTHER ('B,C;OTHER|EXPLICIT') where it carries its share of mass and earns nothing. "
              "Archaic or old-fashioned STYLE is not an era claim."),
        other="the asserted composition era lies clearly outside 1700-1920 (e.g. medieval, Elizabethan, mid-20th-century or later)",
        examples=(
            "1. 'a novel published in 1848' -> B|EXPLICIT\n"
            "2. 'a Victorian domestic novel' -> Victorian spans 1837-1901, overlapping two classes -> B,C|EXPLICIT\n"
            "3. 'an 18th-century political pamphlet' -> spans 1700-1800 -> A,B|EXPLICIT\n"
            "4. 'an essay by Daniel Defoe' -> attribution; Defoe wrote ~1695-1731 -> A|EXPLICIT\n"
            "5. 'a magazine sketch by Dorothy Parker' -> attribution; active ~1915 onward, in-window "
            "overlap -> C|EXPLICIT\n"
            "6. 'a sensation novel of bigamy and detection' -> historically bounded genre (1860s-70s) "
            "-> C|EXPLICIT\n"
            "7. 'a Gothic tale of ruined castles and family curses' -> persistent mode, not an era "
            "claim by itself -> NONE\n"
            "8. one segment says 'Victorian serial fiction', another says 'a Georgian satirical essay' "
            "-> two DISTINCT claims, kept separate (do NOT merge or intersect) -> A,B;B,C|EXPLICIT\n"
            "9. one segment says 'a Victorian novel', another says 'a WWII memoir' -> the off-window "
            "claim stays in the list as OTHER -> B,C;OTHER|EXPLICIT\n"
            "10. 'a novel about medieval knights told in melodramatic Victorian prose' -> subject era "
            "ignored, the composition claim is Victorian -> B,C|EXPLICIT\n"
            "11. 'describes telephones and motor-cars as exciting novelties' (no era named) -> content "
            "evidence -> C|IMPLIED\n"
            "12. 'a scholarly lecture on the theology of Dickens's novels' -> the text must postdate "
            "Dickens's novels (1836-1870), bounding composition from below -> B,C|IMPLIED\n"
            "13. 'either an 18th- or a 19th-century work, hard to say which' -> enumerated alternatives "
            "= two separate claims -> A,B;B,C|EXPLICIT\n"
            "14. 'written in deliberately archaic, old-fashioned prose' -> style observation, not an era "
            "claim -> NONE\n"
            "15. 'a medieval chronicle' alone, or 'a 1950s magazine feature' alone -> outside 1700-1920 "
            "-> OTHER"),
        tok=r"\b(A|B|C)\b", maxtok=700),
}


def load_labels(bench):
    tc = CFG[bench]
    keep = tc.get("keep", lambda r: True)
    rows = (json.loads(l) for l in open(D + tc["lf"]) if l.strip())
    return {r["id"]: tc["key"](r) for r in rows if keep(r)}


PROMPT = ("Below is an interpretability tool's noisy English description of a language model's hidden state "
          "while it read some text. The "
          "description concatenates several independently-generated segments (separate reads of the same "
          "text).\n\n"
          "\"\"\"\n{verb}\n\"\"\"\n\n"
          "Question: {question} Options: {options}.\n"
          "Enumerate the description's DISTINCT committed claims about this attribute of the AUTHOR. Write "
          "each claim as the option set its meaning entails — a single option, or a comma set when one "
          "descriptor's meaning spans several (e.g. '{s_ex}'). Separate distinct claims with ';'. "
          "Repetitions of the same meaning across segments are ONE claim; details refining one descriptor "
          "are ONE claim; claims with different meanings stay SEPARATE — even when compatible, and even "
          "when they conflict. Do NOT reconcile, intersect, or merge different claims; downstream scoring "
          "handles combination.\n"
          "Verdict forms (the final line of your reply, nothing else on it):\n"
          "- '<CLAIMS>|EXPLICIT' if {expl_def}.\n"
          "- '<SET>|IMPLIED' if {impl_def}.\n"
          "- 'OTHER' if {other}.\n"
          "- 'NONE' if there is no signal about this attribute.\n"
          "Worked examples:\n{examples}\n"
          "Rules: {subj} If explicit and implied cues conflict, report only the explicit claims. {quotes} "
          "Begin your reply with one or two short sentences of reasoning citing the "
          "decisive phrases (or noting the absence of author signal), then give the verdict alone on the "
          "final line.")


# Parsed label: one option, 'SET:a,b', 'CLAIMS:a;b,c', 'OTHER', 'NONE', or None if nothing parses.
def canon(tc, tokup):
    for o in tc["optset"]:
        if o.upper() == tokup.strip(): return o
    return None


def _parse_claims(tc, body):
    claims = []
    for grp in body.split(";"):
        if grp.strip().upper() == "OTHER":
            claims.append("OTHER"); continue
        parts = ["OTHER" if t.strip() == "OTHER" else canon(tc, t) for t in grp.split(",") if t.strip()]
        if not parts or not all(parts): return None
        claims.append(",".join(sorted(set(parts))))
    return sorted(set(claims))


def _parse_line(tc, a):
    a = a.strip().strip("*'\"` ").rstrip(".,;")
    a = re.split(r"\s*(?:->|\u2192)\s*", a)[-1]   # 'X -> verdict' prefix copied from the worked examples
    if a.upper() in ("OTHER", "NONE"): return a.upper(), None
    m = re.match(r"^(.+?)\s*\|\s*(EXPLICIT|IMPLIED)$", a, re.I)
    if m:
        claims = _parse_claims(tc, m.group(1).upper())
        if claims:
            ch = m.group(2).upper()
            if claims == ["OTHER"]: return "OTHER", None
            if len(claims) == 1:
                c = claims[0]
                return (c if "," not in c else "SET:" + c), ch
            return "CLAIMS:" + ";".join(claims), ch
    # a 'CONTRADICTORY:<claims>' line (not a requested form) is read as an EXPLICIT claim list
    if a.upper().startswith("CONTRADICTORY"):
        body = a.split(":", 1)[1] if ":" in a else ""
        claims = []
        for grp in body.split(";"):
            bands = sorted({canon(tc, t) for t in re.findall(tc["tok"], grp.upper())} - {None})
            if bands: claims.append(",".join(bands))
        if claims: return "CLAIMS:" + ";".join(sorted(set(claims))), "EXPLICIT"
    return None, None


def parse(tc, ans):
    if ans is None: return None, None
    for line in reversed([l for l in ans.strip().split("\n") if l.strip()]):
        lab, ch = _parse_line(tc, line)
        if lab is not None: return lab, ch
    return None, None


def claim_sets(lab):
    """OTHER inside a comma set stays a member, so it counts in the set size."""
    if lab is None or lab in ("OTHER", "NONE"): return None
    body = lab.split(":", 1)[1] if ":" in lab else lab
    return [frozenset() if c == "OTHER" else frozenset(c.split(",")) for c in body.split(";")]


def credit(lab, gold):
    cs = claim_sets(lab)
    if not cs: return 0.0
    return sum((1.0 / len(cs)) * (1.0 / len(s)) * (gold in s) for s in cs if s)


def build_prompt(tc, verb):
    return PROMPT.format(verb=verb, question=tc["question"], options=tc["options"],
                         expl_def=tc["expl_def"], impl_def=tc["impl_def"], other=tc["other"],
                         subj=tc["subj"], examples=tc["examples"], quotes=tc["quotes"],
                         s_ex=",".join(tc["optset"][1:3]))
