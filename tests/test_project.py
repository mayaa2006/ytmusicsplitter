"""Project / list import, name round-trips and length-first matching (offline)."""

from pathlib import Path

import pytest

from ytsplit import project as pj



SECTION_1 = """\
1_The Weeknd - Blinding Lights (Lyrics)_(Vocals).wav
1_The Weeknd - Blinding Lights (Lyrics)_(Instrumental).wav
1_Welcome to the Black Parade_(Vocals).wav
1_Welcome to the Black Parade_(Instrumental).wav
1_yt1z.net - Ethel Cain – Sun Bleached Flies Lyrics (320 KBps)_(Vocals).wav
1_amagraphismeweb.fr - Ethel Cain - F ck Me Eyes_(Instrumental).wav
1_amagraphismeweb.fr - Family Tree (Intro) (Official Visualizer) - Ethel Cain_(Vocals).wav
1_amagraphismeweb.fr - Jesus Christ - Brand New_(Vocals).wav
1_www.gal-estaudois.fr - KOMM, SUSSER TOD M-10 Director s Edit Version Evangelion Finally_(Vocals).wav
1_yt1z.xyz - Rise Against - The Dirt Whispered_(Vocals).wav
1_The Gaslight Anthem - Great Expectations (Official Audio) - SideOneDummy (youtube)_(Vocals).wav
1_yt1z.xyz - yeule - Anthems For a Seventeen Year-Old Girl (320 KBps)_(Vocals).wav
1_bloghub.fr - Lorde - The Louvre (Audio) (320 KBps)_(Vocals).wav
1_yt1z.xyz - Lorde - A World Alone_(Vocals).wav
1_www.shellac.co.za - Lorde - Supercut (Audio) (320 KBps)_(Vocals).wav
1_9run.ca - Lorde - Glory And Gore (320 KBps)_(Instrumental).wav
1_yt1z.xyz - Laura Les - Haunted (Lyrics)_(Vocals).wav
1_yt1z.net - Foxy Shazam - Oh Lord (Lyrics) (320 KBps)_(Vocals).wav
1_ytdl.canehill.info - Paramore-Hard Times (Audio) (320 KBps)_(Vocals).wav
1_Taylor Swift - New Romantics (Audio)_(Vocals).wav
1_www.gal-estaudois.fr - Florence The Machine - Dog Days Are Over (Lyrics)_(Vocals).wav
"""


def test_txt_list_keeps_exact_names(tmp_path):
    f = tmp_path / "list.txt"
    f.write_text(SECTION_1, encoding="utf-8")
    pl = pj.load(f)
    assert sorted(pl.files) == sorted(SECTION_1.splitlines())  # byte-for-byte, en dash included
    assert len(pl.sources) == 19  # vocals + instrumental of one song share a download
    assert not pl.skipped
    q = {s.name: s.query for s in pl.sources}
    assert q["yt1z.net - Ethel Cain – Sun Bleached Flies Lyrics (320 KBps)"] == "Ethel Cain – Sun Bleached Flies Lyrics"
    assert q["amagraphismeweb.fr - Ethel Cain - F ck Me Eyes"] == "Ethel Cain - F*ck Me Eyes"
    assert q["www.gal-estaudois.fr - KOMM, SUSSER TOD M-10 Director s Edit Version Evangelion Finally"] == \
        "KOMM, SUSSER TOD M-10 Director's Edit Version Evangelion Finally"
    assert q["www.gal-estaudois.fr - Florence The Machine - Dog Days Are Over (Lyrics)"] == \
        "Florence + The Machine - Dog Days Are Over (Lyrics)"
    assert q["The Gaslight Anthem - Great Expectations (Official Audio) - SideOneDummy (youtube)"] == \
        "The Gaslight Anthem - Great Expectations (Official Audio) - SideOneDummy"
    assert q["ytdl.canehill.info - Paramore-Hard Times (Audio) (320 KBps)"] == "Paramore-Hard Times (Audio)"


def test_mixcraft_project_reads_files_and_lengths(sample_project):
    pl = pj.load(sample_project)
    assert pl.output_dir == r"D:\mashup\source"
    assert sorted(pl.files) == sorted(SECTION_1.splitlines())
    assert {f for f, _ in pl.skipped} == {"Choir Ahh.ogg", "Orchestra Hit Reversed [83].wav"}
    by = {s.query: s for s in pl.sources}
    assert by["The Weeknd - Blinding Lights (Lyrics)"].length == pytest.approx(199.041, abs=1e-3)
    assert by["Ethel Cain – Sun Bleached Flies Lyrics"].length == pytest.approx(492.936, abs=1e-3)
    assert by["Foxy Shazam - Oh Lord (Lyrics)"].length == pytest.approx(250.102, abs=1e-3)
    assert by["The Weeknd - Blinding Lights (Lyrics)"].clips == 43
    assert {o.stem for o in by["Welcome to the Black Parade"].outputs} == {"Vocals", "Instrumental"}


def test_txt_extras_url_and_length(tmp_path):
    f = tmp_path / "l.txt"
    f.write_text("2_Song A_(Vocals).wav | https://youtu.be/abc | 3:19.041\n2_Song A_(Drums).wav\n"
                 "2_Song A_(Synth).wav\n# comment\nrandom.wav\n3_Thing_(Kazoo solo).wav\n", encoding="utf-8")
    pl = pj.load(f)
    (s,) = pl.sources
    assert s.url == "https://youtu.be/abc" and s.pinned and s.length == pytest.approx(199.041)
    keys, opts = s.needs()
    assert keys == ["vocals", "instruments/drums", "extra/synth"]
    assert opts["instruments"] and opts["instruments_by_name"] == ["synth"]
    assert {w.split(":")[0] for _, w in pl.skipped} == {"not a split file (no section number or _(Stem) in the name)",
                                                        "unknown stem 'Kazoo solo'"}


def test_stem_names():
    assert pj.stem_target("Vocals")[0] == "vocals"
    assert pj.stem_target("No Vocals")[0] == "instrumental"
    assert pj.stem_target("Backing Vocals")[0] == "voices/backing_vocals"
    assert pj.stem_target("hi-hat")[0] == "drums/hihat"
    assert pj.stem_target("Electric guitar")[0] == "extra/electric_guitar"
    assert pj.stem_target("Strings")[0] == "extra/strings"
    assert pj.parse_filename("1_A - B (Live)_(Vocals).wav") == ("1", "A - B (Live)", "Vocals")


def _fake(results_by_query):
    calls = []

    def search(q, limit):
        calls.append(q)
        return results_by_query.get(q, [])
    return search, calls


def _r(title, dur, vid, channel="x"):
    return {"title": title, "duration": dur, "url": f"https://www.youtube.com/watch?v={vid}", "channel": channel}


def test_length_beats_title():
    s = pj.Source(name="yt1z.net - Foxy Shazam - Oh Lord (Lyrics) (320 KBps)",
                  query="Foxy Shazam - Oh Lord (Lyrics)", length=250.102)
    search, calls = _fake({"Foxy Shazam - Oh Lord (Lyrics)": [
        _r("Oh Lord - Foxy Shazam (Lyric Video) HBO Max's Peacemaker Season 2 Song", 236, "peace"),
        _r("Foxy Shazam - Oh Lord (Official Video)", 262, "official"),
        _r("Foxy Shazam - Oh Lord (Lyrics)", 250, "lyrics"),
        _r("Foxy Shazam - Oh Lord (Live at Lollapalooza)", 250, "live"),
    ]})
    pj.match(s, search, pause=0)
    assert s.status == "matched" and s.url.endswith("lyrics")
    assert calls == ["Foxy Shazam - Oh Lord (Lyrics)"]  # stopped after the first good query


def test_no_length_match_needs_review_then_hand_pick():
    s = pj.Source(name="Welcome to the Black Parade", query="Welcome to the Black Parade", length=314.437)
    search, calls = _fake({
        "Welcome to the Black Parade": [_r("My Chemical Romance - Welcome To The Black Parade [Official Music Video]",
                                           311, "mv"),
                                        _r("Welcome to the Black Parade (cover)", 314, "cover")],
        "Welcome to the Black Parade audio": [_r("Welcome to the Black Parade", 290, "short")],
    })
    pj.match(s, search, pause=0)
    assert s.status == "review" and "closest" in s.note
    assert len(calls) == 2
    assert s.candidates[0]["url"].endswith("mv")  # the cover is pushed down despite its length
    pj.choose_candidate(s, 0)
    assert s.status == "matched" and s.pinned and "shifted" in s.note


def test_pinned_is_not_searched():
    s = pj.Source(name="x", query="x", url="https://youtu.be/keep", pinned=True)
    search, calls = _fake({})
    pj.match(s, search)
    assert not calls and s.url == "https://youtu.be/keep"


def test_json_round_trip_and_reuse(tmp_path, sample_project):
    pl = pj.load(sample_project)
    pl.sources[0].url, pl.sources[0].status, pl.sources[0].pinned = "https://youtu.be/A", "matched", True
    pl.save(tmp_path / pj.MATCHES_FILE)
    back = pj.ProjectList.from_json((tmp_path / pj.MATCHES_FILE).read_text(encoding="utf-8"))
    assert back.files == pl.files and back.sources[0].url == "https://youtu.be/A"
    fresh = pj.load(sample_project)
    assert pj.reuse_matches(fresh, tmp_path) == 1
    assert fresh.sources[0].url == "https://youtu.be/A"


def test_runner_skips_existing_and_reports(tmp_path):
    s = pj.Source(name="A", outputs=[pj.Output("1_A_(Vocals).wav", "Vocals")])
    (tmp_path / "1_A_(Vocals).wav").write_bytes(b"x")
    r = pj.Runner(tmp_path, tmp_path, tmp_path)
    assert r.run(s).status == "done"
    t = pj.Source(name="B", outputs=[pj.Output("1_B_(Vocals).wav", "Vocals")], status="review")
    assert r.run(t).status == "skipped"
    rep = pj.write_report(pj.ProjectList([s, t]), tmp_path)
    assert rep.read_text(encoding="utf-8").startswith("1_B_(Vocals).wav\tskipped")
