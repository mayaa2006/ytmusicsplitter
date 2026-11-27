from pathlib import Path

import numpy as np
import pytest

from ytsplit import audio
from ytsplit.backends.uvr import parse_stem_name
from ytsplit.cli import build_parser, options_from_args
from ytsplit.download import Track, expand_inputs, is_url, safe_filename
from ytsplit.models import STAGES
from ytsplit.pipeline import Options, Pipeline


@pytest.mark.parametrize(
    "name,expected",
    [
        ("input_(Vocals)_model_bs_roformer_ep_317_sdr_12.wav", "vocals"),
        ("input_(Instrumental)_UVR-MDX-NET-Voc_FT.wav", "instrumental"),
        ("input_(No Woodwinds)_17_HP-Wind_Inst-UVR.wav", "no woodwinds"),
        ("My Song (Remix)_(hh)_MDX23C-DrumSep.wav", "hh"),
        ("input_(Drums).wav", "drums"),
        ("nothing_here.wav", None),
    ],
)
def test_parse_stem_name(name, expected):
    assert parse_stem_name(name) == expected


def test_is_url_and_safe_filename():
    assert is_url("https://youtu.be/abc")
    assert is_url("ytsearch5:lofi beats")
    assert not is_url("/home/me/song.mp3")
    assert safe_filename('AC/DC: "Back" <In> Black?') == "AC_DC_ _Back_ _In_ Black_"


def test_expand_inputs(tmp_path: Path):
    (tmp_path / "a.mp3").write_bytes(b"")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.flac").write_bytes(b"")
    (tmp_path / "notes.md").write_text("x")
    lst = tmp_path / "list.txt"
    lst.write_text(f"# comment\nhttps://example.com/v\n\n{tmp_path / 'sub'}\n")
    out = expand_inputs([str(lst), str(tmp_path / "a.mp3")])
    assert out[0] == "https://example.com/v"
    assert out[1].endswith("b.flac")
    assert out[2].endswith("a.mp3")


def test_every_stage_has_balanced_model():
    for spec in STAGES.values():
        assert spec.model_for("balanced")
        assert spec.model_for("fast") and spec.model_for("best")


def test_cli_options():
    a = build_parser().parse_args(["x.wav", "--all", "--extra", "synth,strings", "--extra", "brass", "--model", "vocals=foo.ckpt"])
    o = options_from_args(a)
    assert o.instruments and o.drum_kit and o.lead_backing and o.gender
    assert o.extra == ["synth", "strings", "brass"]
    assert o.extra_source == "other"
    assert o.model("vocals") == "foo.ckpt"
    a = build_parser().parse_args(["x.wav", "--extra", "synth"])
    assert options_from_args(a).extra_source == "instrumental"


def test_display_name_and_output_dir(tmp_path):
    t = Track(source="u", title="Song", artist="Band", track_id="abc")
    assert t.display_name == "Band - Song"
    t2 = Track(source="u", title="Band - Song", artist="Band")
    assert t2.display_name == "Band - Song"
    p = Pipeline.__new__(Pipeline)
    assert p.output_dir_for(t, tmp_path).name == "Band - Song [abc]"


def test_audio_roundtrip_and_encode(tmp_path):
    sr = 44100
    x = (0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype(np.float32)
    src = audio.write(tmp_path / "a.wav", np.stack([x, x], 1), sr)
    assert not audio.is_silent(src)
    assert audio.is_silent(audio.write(tmp_path / "s.wav", np.zeros((sr, 2), np.float32), sr))
    out = audio.encode(src, tmp_path / "out" / "tone.v2", "flac", {"title": "t"})
    assert out.name == "tone.v2.flac" and out.exists()
    y = audio.resample(np.stack([x, x], 1), 44100, 16000)
    assert abs(len(y) - 16000) <= 1


def test_residual(tmp_path):
    sr = 8000
    a = np.random.rand(sr, 2).astype(np.float32)
    b = (a * 0.25).astype(np.float32)
    pa, pb = audio.write(tmp_path / "a.wav", a, sr), audio.write(tmp_path / "b.wav", b, sr)
    r, _ = audio.read(Pipeline._residual(pa, pb, tmp_path / "r.wav"))
    assert np.allclose(r, a * 0.75, atol=1e-5)


def test_instrument_names():
    from ytsplit.cli import _instrument_list

    assert _instrument_list(["Synth, sax", "bowed strings", "synth"]) == ["synth", "saxophone", "bowed_strings"]
    with pytest.raises(SystemExit):
        _instrument_list(["kazoo"])


def test_mega53_sources_are_valid():
    from ytsplit.models import MEGA53_SOURCES, MEGA53_STEMS, STAGES

    six = {v for v in STAGES["instruments"].stem_map.values() if v}
    for stem, parts in MEGA53_SOURCES.items():
        assert stem in MEGA53_STEMS
        assert set(parts) <= six


def test_mix(tmp_path):
    sr = 8000
    a = np.random.rand(sr, 2).astype(np.float32)
    pa = audio.write(tmp_path / "a.wav", a, sr)
    pb = audio.write(tmp_path / "b.wav", a * 2, sr)
    m, _ = audio.read(Pipeline._mix([pa, pb], tmp_path / "m.wav"))
    assert np.allclose(m, a * 3, atol=1e-5)
