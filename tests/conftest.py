"""Shared fixtures. ``sample_project`` writes a synthetic Mixcraft (.mx9) project in the same
binary layout as a real one: a RIFF 'MXC3' file whose 'ClpA' chunks (one per clip) hold the
source path (cp1252, at byte 8) and the source length in ms (double, at byte 568)."""

import struct

import pytest

# (file name, source length in ms, clip count) - section 1 of a real mashup project
SAMPLE_CLIPS = [
    ('1_Welcome to the Black Parade_(Instrumental).wav', 314437, 9),
    ('1_The Weeknd - Blinding Lights (Lyrics)_(Instrumental).wav', 199041, 17),
    ('1_amagraphismeweb.fr - Ethel Cain - F ck Me Eyes_(Instrumental).wav', 365227, 1),
    ('1_www.gal-estaudois.fr - Florence The Machine - Dog Days Are Over (Lyrics)_(Vocals).wav', 253051, 1),
    ('1_yt1z.net - Ethel Cain – Sun Bleached Flies Lyrics (320 KBps)_(Vocals).wav', 492936, 31),
    ('1_www.shellac.co.za - Lorde - Supercut (Audio) (320 KBps)_(Vocals).wav', 277641, 1),
    ('1_www.gal-estaudois.fr - KOMM, SUSSER TOD M-10 Director s Edit Version Evangelion Finally_(Vocals).wav', 472549, 14),
    ('1_yt1z.net - Foxy Shazam - Oh Lord (Lyrics) (320 KBps)_(Vocals).wav', 250102, 2),
    ('Choir Ahh.ogg', 6000, 1),
    ('1_The Weeknd - Blinding Lights (Lyrics)_(Vocals).wav', 199041, 26),
    ('1_yt1z.xyz - Rise Against - The Dirt Whispered_(Vocals).wav', 189127, 12),
    ('1_The Gaslight Anthem - Great Expectations (Official Audio) - SideOneDummy (youtube)_(Vocals).wav', 185260, 10),
    ('1_amagraphismeweb.fr - Jesus Christ - Brand New_(Vocals).wav', 318485, 24),
    ('1_ytdl.canehill.info - Paramore-Hard Times (Audio) (320 KBps)_(Vocals).wav', 182091, 2),
    ('1_Welcome to the Black Parade_(Vocals).wav', 314437, 2),
    ('1_9run.ca - Lorde - Glory And Gore (320 KBps)_(Instrumental).wav', 210791, 1),
    ('Orchestra Hit Reversed [83].wav', 1263, 1),
    ('1_bloghub.fr - Lorde - The Louvre (Audio) (320 KBps)_(Vocals).wav', 271209, 7),
    ('1_yt1z.xyz - Lorde - A World Alone_(Vocals).wav', 294266, 6),
    ('1_amagraphismeweb.fr - Family Tree (Intro) (Official Visualizer) - Ethel Cain_(Vocals).wav', 221565, 2),
    ('1_yt1z.xyz - yeule - Anthems For a Seventeen Year-Old Girl (320 KBps)_(Vocals).wav', 213531, 8),
    ('1_Taylor Swift - New Romantics (Audio)_(Vocals).wav', 230481, 2),
    ('1_yt1z.xyz - Laura Les - Haunted (Lyrics)_(Vocals).wav', 102168, 3),
]


def _chunk(cid: bytes, body: bytes) -> bytes:
    return cid + struct.pack("<I", len(body)) + body + (b"\0" if len(body) & 1 else b"")


def build_mx9(clips=SAMPLE_CLIPS, folder=r"D:\mashup\source") -> bytes:
    body = b"MXC3" + _chunk(b"PROJ", b"\0" * 64)
    for name, ms, count in clips:
        path = (folder + "\\" + name) if name.startswith("1_") else r"C:\Tools\Mixcraft\loops\Film Score" + "\\" + name
        for k in range(count):
            clip = bytearray(1144)
            clip[0:8] = struct.pack("<d", 1.5)
            raw = path.encode("cp1252")
            clip[8:8 + len(raw)] = raw
            clip[536:544] = struct.pack("<d", 100000.0 + 1000 * k)  # position on the timeline
            clip[544:552] = struct.pack("<d", 2000.0)  # clip length
            clip[552:560] = struct.pack("<d", 500.0 * k)  # offset into the source
            clip[568:576] = struct.pack("<d", float(ms))  # source length
            body += _chunk(b"ClpA", bytes(clip)) + _chunk(b"Env4", b"\0" * 32)
    return b"RIFF" + struct.pack("<I", len(body)) + body


@pytest.fixture
def sample_project(tmp_path):
    p = tmp_path / "blinding lights mashup.mx9"
    p.write_bytes(build_mx9())
    return p
