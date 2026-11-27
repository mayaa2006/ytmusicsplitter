"""Model registry: which open-source model is used for which stage at each quality level.

All of these are free, open-weight models. The UVR-family / RoFormer / Demucs checkpoints are
downloaded automatically by ``audio-separator`` on first use.

Quality levels:
  fast      - lighter models, usable on CPU
  balanced  - single state-of-the-art RoFormer models (default)
  best      - multi-model ensembles where available (slowest, highest quality)

Any entry can be overridden from the CLI with ``--model STAGE=MODEL_FILENAME`` (or an
audio-separator ensemble preset name prefixed with ``preset:``).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class StageSpec:
    """How to run one separation stage and how to name what comes out of it."""

    # audio-separator model filename, or "preset:<name>" for an ensemble preset
    models: dict[str, str]
    # maps lower-cased stem name reported by the model -> output track name.
    # A value of None means "discard this stem".
    stem_map: dict[str, str | None] = field(default_factory=dict)
    description: str = ""

    def model_for(self, quality: str) -> str:
        return self.models.get(quality) or self.models["balanced"]


STAGES: dict[str, StageSpec] = {
    # 1. Vocals vs. everything else ------------------------------------------------------
    "vocals": StageSpec(
        models={
            "fast": "UVR-MDX-NET-Voc_FT.onnx",
            "balanced": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",  # BS-RoFormer (viperx) 12.97 SDR
            "best": "preset:vocal_balanced",  # BS-RoFormer Resurrection + MelBand Big Beta 6X ensemble
        },
        stem_map={
            "vocals": "vocals",
            "instrumental": "instrumental",
            "other": "instrumental",
            "no vocals": "instrumental",
        },
        description="Lead+backing vocals vs. instrumental",
    ),
    # 2. Multi-instrument split (run on the instrumental) ---------------------------------
    "instruments": StageSpec(
        models={
            "fast": "htdemucs_6s.yaml",  # Demucs v4 6-stem
            "balanced": "BS-Roformer-SW.ckpt",  # BS-RoFormer SW 6-stem (jarredou)
        },
        stem_map={
            "drums": "drums",
            "bass": "bass",
            "guitar": "guitar",
            "piano": "piano",
            "other": "other",
            "vocals": None,  # input is already the instrumental; drop residual bleed
        },
        description="Drums, bass, guitar, piano and other",
    ),
    # 3. Drum kit split (run on drums) -----------------------------------------------------
    "drumkit": StageSpec(
        models={"balanced": "MDX23C-DrumSep-aufr33-jarredou.ckpt"},
        stem_map={
            "kick": "kick",
            "snare": "snare",
            "toms": "toms",
            "hh": "hihat",
            "ride": "ride",
            "crash": "crash",
        },
        description="Kick, snare, toms, hi-hat, ride, crash",
    ),
    # 4. Woodwinds (offline UVR model, no text prompts needed) ------------------------------
    "woodwinds": StageSpec(
        models={"balanced": "17_HP-Wind_Inst-UVR.pth"},
        stem_map={"woodwinds": "woodwinds", "no woodwinds": None},
        description="Woodwind instruments",
    ),
    # 5. Lead vs backing vocals (run on vocals) ---------------------------------------------
    "karaoke": StageSpec(
        models={
            "fast": "UVR_MDXNET_KARA_2.onnx",
            "balanced": "mel_band_roformer_karaoke_becruily.ckpt",
            "best": "preset:karaoke",
        },
        stem_map={
            "vocals": "lead_vocals",
            "instrumental": "backing_vocals",
            "other": "backing_vocals",
            "no vocals": "backing_vocals",
            "karaoke": "backing_vocals",
        },
        description="Lead vocal vs. backing vocals / harmonies",
    ),
    # 6. Male vs female voices (run on vocals) ----------------------------------------------
    "gender": StageSpec(
        models={"balanced": "bs_roformer_male_female_by_aufr33_sdr_7.2889.ckpt"},
        stem_map={"male": "male_vocals", "female": "female_vocals"},
        description="Male vs. female voices",
    ),
    # 7. Optional cleanup of vocals ----------------------------------------------------------
    "dereverb": StageSpec(
        models={"balanced": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"},
        stem_map={"noreverb": "vocals_dry", "no reverb": "vocals_dry", "reverb": "vocals_reverb"},
        description="Remove reverb from the vocal stem",
    ),
}

# Text-prompted ("separate anything") model used for instruments that have no dedicated model
# (synth, strings, brass, organ, violin, saxophone, sound effects, ...).
SAM_AUDIO_MODELS = {
    "fast": "facebook/sam-audio-small",
    "balanced": "facebook/sam-audio-small",  # small scores best on "music" in the SAM-Audio paper
    "best": "facebook/sam-audio-large",
}

# Neural speaker separation (2 overlapping speakers).
SPEAKER_SEPARATION_MODEL = "MossFormer2_SS_16K"

# Speaker diarization (N speakers, non-overlapping speech e.g. podcasts / interviews).
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"

# Friendly aliases -> text prompt for SAM-Audio. Anything not listed is passed through as-is.
EXTRA_PROMPTS = {
    "synth": "synthesizer",
    "synthesizer": "synthesizer",
    "strings": "string section",
    "violin": "violin",
    "cello": "cello",
    "brass": "brass section",
    "trumpet": "trumpet",
    "sax": "saxophone",
    "saxophone": "saxophone",
    "organ": "organ",
    "flute": "flute",
    "pad": "synthesizer pad",
    "keys": "keyboard",
    "harp": "harp",
    "choir": "choir singing",
    "percussion": "percussion",
    "acoustic guitar": "acoustic guitar",
    "electric guitar": "electric guitar",
}


# ---------------------------------------------------------------------------------------------
# Community single-instrument models: "MVSep Mega 53 Stems" (BS-RoFormer) by ZFTurbo, publicly
# released in github.com/ZFTurbo/Music-Source-Separation-Training (release v1.0.21, MIT repo).
# We use the per-stem re-split on Hugging Face (one ~78 MB checkpoint per instrument) so only
# the instruments you ask for are downloaded. Referenced as "mega53:<stem>".
# ---------------------------------------------------------------------------------------------
MEGA53_REPO = "https://huggingface.co/noblebarkrr/BS-Roformer-MVSep-Mega-53-stems/resolve/main/v1"

# stem id -> friendly label, grouped for the GUI
MEGA53_GROUPS: dict[str, dict[str, str]] = {
    "Keys": {"piano": "Piano", "digital-piano": "Digital piano", "keys": "Keyboards (all)", "organ": "Organ",
             "harpsichord": "Harpsichord", "synth": "Synth"},
    "Strings": {"strings": "Strings (ensemble)", "bowed_strings": "Bowed strings", "violin": "Violin",
                "viola": "Viola", "cello": "Cello", "double-bass": "Double bass", "harp": "Harp"},
    "Guitars & plucked": {"electric-guitar": "Electric guitar", "acoustic-guitar": "Acoustic guitar",
                          "banjo": "Banjo", "mandolin": "Mandolin", "ukulele": "Ukulele", "sitar": "Sitar",
                          "dobro": "Dobro"},
    "Brass": {"brass": "Brass (all)", "trumpet": "Trumpet", "trombone": "Trombone", "french-horn": "French horn",
              "tuba": "Tuba"},
    "Woodwinds": {"saxophone": "Saxophone", "flute": "Flute", "clarinet": "Clarinet", "oboe": "Oboe",
                  "bassoon": "Bassoon", "harmonica": "Harmonica", "accordion": "Accordion"},
    "Percussion": {"percussion": "Percussion (all)", "tambourine": "Tambourine", "congas": "Congas",
                   "timpani": "Timpani", "marimba": "Marimba", "glockenspiel": "Glockenspiel", "bells": "Bells",
                   "triangle": "Triangle", "wind-chimes": "Wind chimes"},
}
MEGA53_STEMS: dict[str, str] = {k: v for g in MEGA53_GROUPS.values() for k, v in g.items()}


def mega53_files(stem: str) -> tuple[str, str]:
    """(checkpoint filename, config filename) for a Mega-53 stem."""
    return f"bs_mega_53stem_{stem}_mvsep.ckpt", f"bs_mega_53stem_{stem}_mvsep_config.yaml"


# Which leftover audio each Mega-53 instrument is separated from. Running e.g. "strings" on the
# full instrumental makes it grab guitars; running it on the 6-stem split's "other" (guitar,
# piano, drums and bass already removed) doesn't. Values are stems of the "instruments" stage
# that get summed to form the input.
MEGA53_SOURCES: dict[str, tuple[str, ...]] = {
    **{k: ("piano", "other") for k in ("piano", "digital-piano", "keys", "synth", "harpsichord")},
    **{k: ("guitar",) for k in ("electric-guitar", "acoustic-guitar", "banjo", "mandolin", "ukulele", "dobro",
                                 "sitar")},
    "double-bass": ("bass", "other"),
    **{k: ("drums", "other") for k in ("percussion", "tambourine", "congas", "timpani", "triangle")},
}
MEGA53_DEFAULT_SOURCE: tuple[str, ...] = ("other",)
