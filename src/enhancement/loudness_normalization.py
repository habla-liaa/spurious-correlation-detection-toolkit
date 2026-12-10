"""Loudness normalizations: each one converts the audio to mono, resamples it and brings it to LOUDNESS_TARGET.
- 'ffmpeg_normalize': EBU R128 with ffmpeg-normalize. It falls back to a time-varying (dynamic) gain when the audio
  does not fit its true peak and loudness range targets.
- 'strict_linear': a single gain per audio, kept in 32-bit float so peaks above 0 dBFS are not clipped.
"""
import json
import math
import subprocess

from src.utils import log


LOUDNESS_TARGET = -23.0  # LUFS, ffmpeg-normalize's default


def run_ffmpeg(command, error_message, original_file, indent):
    result = subprocess.run(command, capture_output=True)
    stderr = result.stderr.decode('utf-8', 'ignore')
    if result.returncode != 0:
        log(f"{error_message} for file: {original_file}", indent=indent)
        raise ValueError(f"{error_message}: {stderr}")
    return stderr


def measure_integrated_loudness(audio_file, original_file, indent):
    """Integrated loudness (LUFS), measured with the first pass of ffmpeg's loudnorm."""
    stderr = run_ffmpeg(["ffmpeg", "-hide_banner", "-nostats", "-i", str(audio_file), "-af",
                         f"loudnorm=I={LOUDNESS_TARGET}:print_format=json", "-f", "null", "-"],
                        "Error measuring the loudness", original_file, indent)
    loudness = float(json.loads(stderr[stderr.rindex('{'):stderr.rindex('}') + 1])['input_i'])
    if not math.isfinite(loudness):
        log(f"Could not measure the loudness of file: {original_file}", indent=indent)
        raise ValueError(f"Error measuring the loudness (silent audio?): {loudness}")
    return loudness


def strict_linear(original_file, output_file, sample_rate, indent):
    temp_mono_file = output_file.with_name(f"._mono_{output_file.stem}.wav")
    temp_norm_file = output_file.with_name(f"._norm_{output_file.stem}.wav")

    try:
        run_ffmpeg(["ffmpeg", "-y", "-i", str(original_file), "-ac", "1", "-c:a", "pcm_f32le", str(temp_mono_file)],
                   "Error converting to mono", original_file, indent)
        gain = LOUDNESS_TARGET - measure_integrated_loudness(temp_mono_file, original_file, indent)
        run_ffmpeg(["ffmpeg", "-y", "-i", str(temp_mono_file), "-af", f"volume={gain:.6f}dB", "-ar", str(sample_rate),
                    "-c:a", "pcm_f32le", str(temp_norm_file)], "Error applying the loudness gain", original_file, indent)
    except Exception:
        temp_norm_file.unlink(missing_ok=True)
        raise
    finally:
        temp_mono_file.unlink(missing_ok=True)
    return temp_norm_file


def ffmpeg_normalize(original_file, output_file, sample_rate, indent):
    temp_mono_file = output_file.with_name(f"._mono_{output_file.stem}.wav")
    temp_norm_file = output_file.with_name(f"._norm_{output_file.stem}.wav")

    try:
        to_mono = ["ffmpeg", "-y", "-i", str(original_file), "-ac", "1", "-c:a", "pcm_s16le", str(temp_mono_file)]
        mono_result = subprocess.run(to_mono, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if mono_result.returncode != 0 or not temp_mono_file.exists():
            error_msg = mono_result.stderr.decode('utf-8', 'ignore')
            log(f"Failed converting to mono for file: {original_file}", indent=indent)
            raise ValueError(f"Error converting to mono: {error_msg}")

        to_norm = ["ffmpeg-normalize", str(temp_mono_file), "-o", str(temp_norm_file), "-c:a", "pcm_s16le", "-f",
                   "--sample-rate", str(sample_rate)]
        try_with_range_target = subprocess.run(to_norm + ['--keep-loudness-range-target'], capture_output=True)

        if try_with_range_target.returncode != 0:
            try_with_lra_20 = subprocess.run(to_norm + ['--loudness-range-target', '20'], capture_output=True)

            if try_with_lra_20.returncode != 0 and not temp_norm_file.exists():
                error_msg = try_with_lra_20.stderr.decode('utf-8', 'ignore')
                log(f"ffmpeg-normalize failed completely: {error_msg}", indent=indent)
                raise ValueError(f"Error normalizing audio: {error_msg}")
    except Exception:
        temp_norm_file.unlink(missing_ok=True)
        raise
    finally:
        temp_mono_file.unlink(missing_ok=True)
    return temp_norm_file


NORMALIZATIONS = {
    'ffmpeg_normalize': {'function': ffmpeg_normalize, 'subset_tag': '', 'audios_dir_tag': '', 'float_output': False},
    'strict_linear': {'function': strict_linear, 'subset_tag': 'linear', 'audios_dir_tag': '-strict_linear',
                      'float_output': True},
}


def check_normalization(name):
    if name not in NORMALIZATIONS:
        raise ValueError(f"Invalid normalization: {name!r}. Must be one of {list(NORMALIZATIONS)}")
    return name
