import math

import torch
from comfy_api.latest import IO

from .. import external
from ..utils import fixup_waveform
from ._types import schema


class AudioFromBatchNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="AudioFromBatch",
            description="Can be used to extract batch items from AUDIO.",
            inputs=[
                IO.Audio.Input("audio"),
                IO.Int.Input(
                    "start",
                    default=0,
                    min=-9999,
                    tooltip="Start index (zero-based). Negative indexes count from the end.",
                ),
                IO.Int.Input("length", default=1, min=0),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(cls, *, audio: dict, start: int, length: int) -> IO.NodeOutput:
        waveform = audio["waveform"]
        if not waveform.ndim == 3:
            raise ValueError("Expected 3D waveform")
        batch = waveform.shape[0]
        if start < 0:
            start = batch + start
        if start < 0:
            raise ValueError("Start index is out of range")
        new_waveform = waveform[start : start + length].clone()
        return IO.NodeOutput(audio | {"waveform": new_waveform})


class WaveformNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="Waveform Image",
            description="Creates a waveform image from audio.",
            inputs=[
                IO.Audio.Input("audio"),
                IO.Int.Input("width", default=800, min=1),
                IO.Int.Input("height", default=200, min=1),
                IO.String.Input("background_rgb", default="000020"),
                IO.String.Input(
                    "left_rgb",
                    default="e0a080",
                    tooltip="Used for both channels in the case of mono audio.",
                ),
                IO.String.Input("right_rgb", default="80e0a0"),
                IO.Combo.Input(
                    "mode",
                    options=["normal", "rescaled", "log", "log_rescaled"],
                    default="rescaled",
                ),
                IO.Float.Input(
                    "log_factor",
                    default=10.0,
                    min=0.0,
                    step=0.01,
                ),
                IO.Int.Input("oversampling", default=4, min=1),
            ],
            outputs=[IO.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        *,
        audio: dict,
        width: int,
        height: int,
        background_rgb: str,
        left_rgb: str,
        right_rgb: str,
        mode: str,
        log_factor: float,
        oversampling: int,
    ) -> IO.NodeOutput:
        height = max(1, height // 2)
        n = int(background_rgb, 16)
        brgb = tuple(((n >> (i * 8)) & 255) / 255 for i in range(2, -1, -1))
        n = int(left_rgb, 16)
        lrgb = tuple(((n >> (i * 8)) & 255) / 255 for i in range(2, -1, -1))
        n = int(right_rgb, 16)
        rrgb = tuple(((n >> (i * 8)) & 255) / 255 for i in range(2, -1, -1))
        waveform = audio["waveform"]
        if waveform.ndim == 1:
            waveform = waveform[None, None]
        elif waveform.ndim == 2:
            waveform = waveform[None]
        elif waveform.ndim != 3:
            errstr = f"Unexpected number of dimensions in waveform, expected 1-3, got {waveform.ndim}"
            raise ValueError(errstr)
        waveform = waveform[:, :2, ...].to(dtype=torch.float64)
        waveform = torch.nn.functional.interpolate(
            waveform.unsqueeze(2),
            size=(height, min(waveform.shape[-1], width * oversampling)),
            mode="nearest-exact",
        ).movedim(1, -1)
        waveform = waveform.abs().clamp(0, 1)
        if mode in {"log", "log_rescaled"}:
            waveform = (
                (waveform * log_factor).log1p() / math.log1p(log_factor)
            ).clamp_(0, 1)
        if mode in {"rescaled", "log_rescaled"}:
            waveform = (waveform / waveform.max()).nan_to_num_().clamp_(0, 1)
        channels = waveform.shape[-1]
        hmask = torch.linspace(
            1.0, 0.0, height + 1, dtype=waveform.dtype, device=waveform.device
        )[1:].view(1, height, 1, 1)
        left_channel = waveform[..., 0:1]
        limg = torch.cat(
            tuple(
                torch.where(left_channel > hmask, fpixval, bpixval)
                for fpixval, bpixval in zip(lrgb, brgb, strict=False)
            ),
            dim=-1,
        )
        if channels >= 2:
            right_channel = waveform[..., 1:]
            rimg = torch.cat(
                tuple(
                    torch.where(right_channel > hmask, fpixval, bpixval)
                    for fpixval, bpixval in zip(rrgb, brgb, strict=False)
                ),
                dim=-1,
            )
        else:
            rimg = limg
        result = torch.cat((limg, rimg.flip(dims=(1,))), dim=1)
        if result.shape[2] != width:
            result = torch.nn.functional.interpolate(
                result.movedim(-1, 1),
                size=(height * 2, width),
                mode="bicubic",
            ).movedim(1, -1)
        return IO.NodeOutput(result.to(device="cpu", dtype=torch.float32))


class AudioLevelsNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="AudioLevels",
            description="The values in the waveform range for -1 to 1. This node allows you to scale audio to a percentage of that range.",
            inputs=[
                IO.Audio.Input("audio"),
                IO.Float.Input(
                    "scale",
                    default=0.95,
                    min=0.0,
                    max=1.0,
                    step=0.001,
                    tooltip="Percentage where 1.0 indicates 100% of the maximum allowed value in an audio tensor. You can use 1.0 to make it as loud as possible without actually clipping.",
                ),
                IO.Boolean.Input(
                    "per_channel",
                    default=False,
                    tooltip="When enabled, the levels for each channel will be scaled independently. For multi-channel audio (like stereo) enabling this will not preserve the relative levels between the channels so probably should be left disabled most of the time.",
                ),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(cls, *, audio: dict, scale: float, per_channel: bool) -> IO.NodeOutput:
        waveform = audio["waveform"].to(device="cpu", copy=True)
        if waveform.ndim == 1:
            waveform = waveform[None, None, ...]
        elif waveform.ndim == 2:
            waveform = waveform[None, ...]
        elif waveform.ndim != 3:
            raise ValueError("Unexpected number of dimensions in waveform!")
        max_val = (
            waveform.abs().flatten(start_dim=2 if per_channel else 1).max(dim=-1).values
        )
        max_val = max_val[..., None] if per_channel else max_val[..., None, None]
        # Max could be 0, multiplying by 0 is fine in that case.
        waveform *= (scale / max_val).nan_to_num()
        return IO.NodeOutput(audio | {"waveform": waveform.clamp(-1.0, 1.0)})


class AudioAsLatentNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="AudioAsLatent",
            description="This node allows you to rearrange AUDIO to look like a LATENT. Can be useful if you want to apply some latent operations to AUDIO. Can be reversed with the ACETricks LatentAsAudio node.",
            inputs=[
                IO.Audio.Input("audio"),
                IO.Boolean.Input(
                    "use_width",
                    default=True,
                    tooltip="When enabled, you'll get a 4 channel with height 1 and the audio audio data in the width dimension, otherwise the opposite.",
                ),
            ],
            outputs=[IO.Latent.Output()],
        )

    @classmethod
    def execute(cls, *, audio: dict, use_width: bool) -> IO.NodeOutput:
        waveform = audio["waveform"].to(device="cpu", copy=True)
        if waveform.ndim == 1:
            waveform = waveform[None, None, ...]
        elif waveform.ndim == 2:
            waveform = waveform[None, ...]
        elif waveform.ndim != 3:
            raise ValueError("Unexpected number of dimensions in waveform!")
        waveform = waveform.unsqueeze(2) if use_width else waveform[..., None]
        return IO.NodeOutput({"samples": waveform})


class LatentAsAudioNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="LatentAsAudio",
            description="This node lets you rearrange a LATENT to look like AUDIO. Mainly useful for getting back after using the ACETricks AudioAsLatent node and performing some operations. If you connect the optional audio input it will use whatever non-waveform parameters exist in it (can be stuff like the sample rate), otherwise it will just add sample_rate: 41000 and the waveform.",
            inputs=[
                IO.Latent.Input("latent"),
                IO.Combo.Input(
                    "values_mode",
                    options=["rescale", "clamp"],
                    default="rescale",
                ),
                IO.Boolean.Input(
                    "use_width",
                    default=True,
                    tooltip="When enabled, takes the audio data from the first item in the width dimension, otherwise height.",
                ),
                IO.Audio.Input(
                    "audio_opt",
                    optional=True,
                    tooltip="Optional audio to use as a reference for sample rate and possibly other values.",
                ),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(
        cls,
        *,
        latent: dict,
        values_mode: str,
        use_width: bool,
        audio_opt: dict | None = None,
    ) -> IO.NodeOutput:
        samples = latent["samples"]
        if samples.ndim != 4:
            raise ValueError("Expected a 4D latent but didn't get one")
        samples = (samples[..., 0, :] if use_width else samples[..., 0]).to(
            device="cpu", copy=True
        )
        if audio_opt is None:
            audio_opt = {"sample_rate": 44100}
        result = audio_opt | {"waveform": samples}
        if values_mode == "clamp":
            result["waveform"] = samples.clamp(-1.0, 1.0)
        elif torch.any(samples.abs() > 1.0):
            return AudioLevelsNode.execute(audio=result, per_channel=False, scale=1.0)
        return IO.NodeOutput(result)


class MonoToStereoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="MonoToStereo",
            description="Can convert mono AUDIO to stereo. It will leave AUDIO that's already stereo alone. Note: Always adds a batch dimension if it doesn't exist and moves to the CPU device.",
            inputs=[IO.Audio.Input("audio")],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(cls, *, audio: dict) -> IO.NodeOutput:
        waveform = audio["waveform"].to(device="cpu")
        if waveform.ndim == 2:
            waveform = waveform[None]
        elif waveform.ndim == 1:
            waveform = waveform[None, None]
        channels = waveform.shape[1]
        audio = audio.copy()
        if channels == 1:
            waveform = waveform.repeat(1, 2, 1)
        audio["waveform"] = waveform
        return IO.NodeOutput(audio)


class SetAudioDtypeNode(IO.ComfyNode):
    DESCRIPTION = "Advanced node that allows the datatype of the audio waveform. The 16 and 8 bit types are not recommended."
    FUNCTION = "go"
    CATEGORY = "audio/acetricks"
    RETURN_TYPES = ("AUDIO",)

    _ALLOWED_DTYPES = (
        "float64",
        "float32",
        "float16",
        "bfloat16",
        "float8_e4m3fn",
        "float8_e5m2",
    )

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="SetAudioDtype",
            description="Advanced node that allows the datatype of the audio waveform. The 16 and 8 bit types are not recommended.",
            inputs=[
                IO.Audio.Input("audio"),
                IO.Combo.Input(
                    "dtype",
                    options=list(cls._ALLOWED_DTYPES),
                    default="float64",
                ),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(cls, *, audio: dict, dtype: str) -> IO.NodeOutput:
        if dtype not in cls._ALLOWED_DTYPES:
            raise ValueError("Bad dtype")
        waveform = audio["waveform"]
        dt = getattr(torch, dtype)
        if waveform.dtype != dt:
            audio = audio | {"waveform": waveform.to(dtype=dt)}
        return IO.NodeOutput(audio)


class AudioBlendNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        external.ensure_blend_modes()
        if not external.BLEND_MODES:
            raise RuntimeError  # Impossible
        return schema(
            node_id="AudioBlend",
            description="Blends two AUDIO inputs together. If you have ComfyUI-bleh installed you will have access to many additional blend modes.",
            inputs=[
                IO.Audio.Input("audio_a"),
                IO.Audio.Input("audio_b"),
                IO.Float.Input(
                    "audio_b_strength",
                    default=0.5,
                    min=-9999.0,
                    max=9999.0,
                    step=0.001,
                ),
                IO.Combo.Input(
                    "blend_mode",
                    options=list(external.BLEND_MODES),
                    default="lerp",
                ),
                IO.Combo.Input(
                    "length_mismatch_mode",
                    options=["shrink", "blend"],
                    default="shrink",
                    tooltip="Shrink mode will return audio matching whatever the shortest input was. Blend will blend up to the shortest input's size and use unblended longer input to fill the rest. Note that this adjustment occurs before blending.",
                ),
                IO.Combo.Input(
                    "normalization_mode",
                    options=["clamp", "levels", "levels_per_channel", "none"],
                    default="levels",
                    tooltip="Clamp will just clip the result to ensure it is within the permitted range. Levels will rebalance it so the maximum value is the maximum value for the permitted range. Levels per channel is the same, except the maximum value is determined separately per channel. Setting this to none is not recommended unless you are planning to do your own normalization as it may leave invalid values in the audio latent.",
                ),
                IO.Combo.Input(
                    "result_template",
                    options=["a", "b"],
                    default="a",
                    tooltip="AUDIOs contain metadata like sampling rate. The result will be based on the metadata from the audio input you select here, with the blended result as the waveform in it.",
                ),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(
        cls,
        *,
        audio_a: dict,
        audio_b: dict,
        audio_b_strength: float,
        blend_mode: str,
        length_mismatch_mode: str,
        normalization_mode: str,
        result_template: str,
    ) -> IO.NodeOutput:
        wa = fixup_waveform(audio_a["waveform"])
        wb = fixup_waveform(audio_b["waveform"])
        if wa.dtype != wb.dtype:
            wa = wa.to(dtype=torch.float32)
            wb = wb.to(dtype=torch.float32)
        if wa.shape[:-1] != wb.shape[:-1]:
            errstr = f"Unexpected batch or channels shape mismatch in audio. audio_a has shape {wa.shape}, audio_b has shape {wb.shape}"
            raise ValueError(errstr)
        blend_function = external.BLEND_MODES[blend_mode]
        walen, wblen = wa.shape[-1], wb.shape[-1]
        if walen != wblen:
            if length_mismatch_mode == "shrink":
                minlen = min(walen, wblen)
                wa = wa[..., :minlen]
                wb = wb[..., :minlen]
            elif walen > wblen:
                wb_temp = wa.clone()
                wb_temp[..., :wblen] = wb
                wb = wb_temp
            else:
                wa_temp = wb.clone()
                wa_temp[..., :walen] = wa
                wa = wa_temp
            walen = wblen = wa.shape[-1]
        result = blend_function(wa, wb, audio_b_strength)
        result_audio = audio_a.copy() if result_template == "a" else audio_b.copy()
        if normalization_mode == "clamp":
            result = result.clamp_(min=-1.0, max=1.0)
        elif normalization_mode in {"levels", "levels_per_channel"}:
            result = AudioLevelsNode.execute(
                audio={"waveform": result},
                scale=1.0,
                per_channel=normalization_mode == "levels_per_channel",
            ).result[0]["waveform"]
        result_audio["waveform"] = result
        return IO.NodeOutput(result_audio)


class Fix25hzNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return schema(
            node_id="Fix25Hz",
            description="TBD",
            inputs=[
                IO.Audio.Input("audio"),
                IO.Float.Input(
                    "strength",
                    default=1.0,
                    min=-999.0,
                    max=999.0,
                    step=0.001,
                ),
                IO.Int.Input("reprojection_passes", default=0, min=0),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def check_audio(
        cls,
        *,
        waveform: torch.Tensor,
        label: str,
        sample_rate: float,
        start_time: float = 0.0,
        secs: float = 4.0,
    ) -> None:
        offset = int(start_time * sample_rate)
        chunk_len = int(sample_rate * secs)
        wav = waveform[..., offset : offset + chunk_len].squeeze(0)
        print(f"\n=== {label} - {wav.shape}")
        x = wav.mean(0).float()

        # 1. Check high-band (>2 kHz) envelope modulation spectrum at 200 Hz (5 ms resolution)
        hop = round(sample_rate / 200)
        spec = torch.stft(
            x, 1024, hop_length=hop, window=torch.hann_window(1024), return_complex=True
        )
        freqs = torch.fft.rfftfreq(1024, 1.0 / sample_rate)
        hf_env = spec[freqs > 2000].abs().mean(0)  # (T,)
        hf_env = hf_env - hf_env.mean()
        mod_mag = torch.fft.rfft(hf_env).abs()
        mod_freqs = torch.fft.rfftfreq(len(hf_env), d=hop / sample_rate)
        for target in (12.5, 25.0, 37.5, 50.0, 75.0, 100.0):
            mask = (mod_freqs - target).abs() < 2.0
            print(f"Mod[orig] {target:5.1f} Hz peak: {mod_mag[mask].max().item():.4f}")

        # 2. Check frame-to-frame spectral correlation at 1920-sample (25 Hz) boundaries vs mid-frame
        # Using short 240-sample (5 ms) non-overlapping frames
        frames = x[: (len(x) // 1920) * 1920].view(
            -1, 8, 240
        )  # (latents, 8 subframes, 240)
        sub_spec = torch.fft.rfft(frames, dim=-1).abs()
        corr_boundary = (sub_spec[1:, 0] * sub_spec[:-1, 7]).sum(-1) / (
            sub_spec[1:, 0].norm(dim=-1) * sub_spec[:-1, 7].norm(dim=-1) + 1e-8
        )
        corr_interior = (sub_spec[:, 4] * sub_spec[:, 3]).sum(-1) / (
            sub_spec[:, 4].norm(dim=-1) * sub_spec[:, 3].norm(dim=-1) + 1e-8
        )
        print(
            f"Spectral cosine sim — 25Hz boundary: {corr_boundary.mean():.4f}, interior: {corr_interior.mean():.4f}",
        )
        # 1. Exact modulation peaks vs neighboring bins
        for target in (23.0, 25.0, 27.0, 48.0, 50.0, 52.0):
            idx = (mod_freqs - target).abs().argmin()
            print(f"Mod[new] {mod_freqs[idx]:5.2f} Hz: {mod_mag[idx].item():.4f}")

        # 2. All 8 subframe transitions (0->1 ... 7->0)
        sims = []
        for i in range(8):
            a = sub_spec[:-1, i] if i == 7 else sub_spec[:, i]
            b_next = sub_spec[1:, 0] if i == 7 else sub_spec[:, i + 1]
            c_sim = (a * b_next).sum(-1) / (a.norm(dim=-1) * b_next.norm(dim=-1) + 1e-8)
            sims.append(f"{i}->{(i + 1) % 8}:{c_sim.mean():.4f}")
        print("Subframe sims:", "  ".join(sims))
        # Add inside check_audio (using the full 4s clip or secs=4.0):
        spec4k = torch.stft(
            x,
            4096,
            hop_length=480,
            window=torch.hann_window(4096, device=x.device),
            return_complex=True,
        )
        freqs4k = torch.fft.rfftfreq(4096, 1.0 / sample_rate, device=x.device)
        hf = spec4k[freqs4k > 2000]  # (bins, frames)
        mag = hf.abs() + 1e-12

        # Split into quieter frames (tails/gaps) vs louder frames
        frame_rms = mag.pow(2).mean(0).sqrt()
        q_mask = frame_rms <= frame_rms.quantile(0.30)

        for tag, m, c_hf in [
            ("ALL", mag, hf),
            ("QUIET_30%", mag[:, q_mask], hf[:, q_mask]),
        ]:
            flatness = torch.exp(m.log().mean(0)) / m.mean(0)
            crest = m.max(0).values / m.mean(
                0
            )  # high = sparse spiky bins ("musical noise")

            phase_diff = c_hf[1:] * c_hf[:-1].conj()
            phase_diff = phase_diff / (phase_diff.abs() + 1e-12)
            interbin_coh = phase_diff.mean(0).abs()

            cep = torch.fft.irfft(m.log(), dim=0).abs().mean(1)
            top_v, top_i = cep[4:1024].topk(5)
            peaks = [(int(i) + 4, round(float(v), 4)) for v, i in zip(top_v, top_i)]

            print(
                f"[{tag}] flatness={flatness.mean():.4f}  crest={crest.mean():.2f}  "
                f"phase_coh={interbin_coh.mean():.4f}  comb_peaks={peaks}",
            )

        # Drop into check_audio on original (secs=4.0), replacing the previous prints:
        spec4k = torch.stft(
            x,
            4096,
            hop_length=480,
            window=torch.hann_window(4096, device=x.device),
            return_complex=True,
        )
        freqs4k = torch.fft.rfftfreq(4096, 1.0 / sample_rate, device=x.device)
        hf_all = spec4k[freqs4k > 2000].abs() + 1e-12
        q_mask = hf_all.pow(2).mean(0).sqrt() <= hf_all.pow(2).mean(0).sqrt().quantile(
            0.30
        )

        print("--- Per-band QUIET_30% ---")
        for lo, hi in (
            (2000, 4000),
            (4000, 8000),
            (8000, 12000),
            (12000, 16000),
            (16000, 24000),
        ):
            m = spec4k[(freqs4k >= lo) & (freqs4k < hi)].abs()[:, q_mask] + 1e-12
            rms_db = 20.0 * torch.log10(m.pow(2).mean().sqrt())
            flat = (torch.exp(m.log().mean(0)) / m.mean(0)).mean()
            crest = (m.max(0).values / m.mean(0)).mean()
            print(
                f"{lo:5d}-{hi:5d} Hz: level={rms_db:6.1f} dB  flatness={flat:.4f}  crest={crest:.2f}"
            )

        # Per-bin modulation spectrum (>4 kHz, 200 Hz frame rate)
        hop = round(sample_rate / 200)
        spec1k = torch.stft(
            x,
            1024,
            hop_length=hop,
            window=torch.hann_window(1024, device=x.device),
            return_complex=True,
        )
        freqs1k = torch.fft.rfftfreq(1024, 1.0 / sample_rate, device=x.device)
        m_hf = spec1k[freqs1k > 4000].abs()
        m_hf_z = m_hf - m_hf.mean(-1, keepdim=True)
        per_bin_mod = torch.fft.rfft(m_hf_z, dim=-1).abs().mean(0)
        mod_f = torch.fft.rfftfreq(m_hf.shape[-1], d=hop / sample_rate, device=x.device)
        mods = [
            f"{mod_f[i]:.2f}:{per_bin_mod[i]:.4f}"
            for target in (21, 23, 25, 27, 29, 48, 50, 52)
            for i in [(mod_f - target).abs().argmin()]
        ]
        print("Per-bin mod (>4k):", "  ".join(mods))

        # High-passed (>4 kHz) waveform autocorrelation at 20 ms, 30 ms (control), 40 ms
        X = torch.fft.rfft(x)
        xf = torch.fft.rfftfreq(len(x), 1.0 / sample_rate, device=x.device)
        x_hp = torch.fft.irfft(X * (xf > 4000), n=len(x))
        denom = x_hp.pow(2).sum() + 1e-12
        for lag in (960, 1440, 1920):
            # ac = (x_hp[lag:] * x_hp[:-lag]).abs().sum() / denom  # normalized |corr|
            # Also signed and max over +/-4 samples around lag
            signed = max(
                float((x_hp[k:] * x_hp[:-k]).sum().abs() / denom)
                for k in range(lag - 4, lag + 5)
            )
            print(
                f"HP >4k autocorr lag {lag:4d} ({lag * 1000 / sample_rate:4.1f} ms): max|signed|={signed:.5f}"
            )

    @classmethod
    def execute(
        cls,
        *,
        audio: dict,
        strength: float,
        reprojection_passes: int,
    ) -> IO.NodeOutput:
        waveform = audio["waveform"]
        sample_rate = audio.get("sample_rate", 48000.0)
        orig_shape = waveform.shape
        orig_dtype = waveform.dtype
        if waveform.ndim == 1:
            waveform = waveform[None, None]
        elif waveform.ndim == 2:
            waveform = waveform[None]
        elif waveform.ndim != 3:
            errstr = f"Unexpected number of dimensions in waveform, expected 1-3, got {waveform.ndim}"
            raise ValueError(errstr)
        b, c, n = waveform.shape
        cls.check_audio(
            waveform=waveform, label="original", sample_rate=sample_rate, secs=4.0
        )
        x = waveform.reshape(b * c, n).float()
        F = torch.nn.functional

        eps = 1e-8
        n_fft = 1024
        hop = max(1, round(sample_rate / 200.0))  # 240 @ 48 kHz -> 200 Hz
        window = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)

        spec = torch.stft(
            x,
            n_fft=n_fft,
            hop_length=hop,
            window=window,
            return_complex=True,
        )
        mag = spec.abs()
        num_bins, num_frames = mag.shape[-2:]

        # 1. Smooth magnitude with exact notches at 25, 50, 75, and 100 Hz
        kernel = torch.tensor(
            (1 / 16, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 16),
            device=x.device,
            dtype=x.dtype,
        )[None, None]
        mag_padded = F.pad(
            mag.reshape(b * c * num_bins, 1, num_frames),
            (4, 4),
            mode="replicate",
        )
        mag_smooth = F.conv1d(mag_padded, kernel).reshape(b * c, num_bins, num_frames)

        # 2. Crossover weighting (0 below 2.5 kHz, ramping to 1.0 at 5.0 kHz)
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate, device=x.device)
        freq_weight = (
            ((freqs - 2500.0) / (5000.0 - 2500.0)).clamp(0.0, 1.0).view(1, num_bins, 1)
        )

        # 3. HF transient gate (only on >2.5 kHz so bass/kicks don't turn off HF smoothing)
        hf_mask = freqs > 2500.0
        hf_energy = mag[:, hf_mask].pow(2).sum(dim=1, keepdim=True).sqrt_()
        prev_kernel = torch.tensor(
            (0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            device=x.device,
            dtype=x.dtype,
        )[None, None]
        prev_hf = F.conv1d(F.pad(hf_energy, (5, 5), mode="replicate"), prev_kernel)
        rise_ratio = hf_energy / prev_hf.clamp_min(1e-7)
        decay_gate = 1.0 - ((rise_ratio - 1.35) / 0.8).clamp(0.0, 1.0)

        # 4. Spectral flatness gate (2.5-15 kHz): protect tonal harmonics, target noise/reverb
        band_mask = (freqs >= 2500.0) & (freqs <= 15000.0)
        m_band = mag[:, band_mask].clamp_min(eps)
        flatness = m_band.log().mean(dim=1, keepdim=True).exp_() / m_band.mean(
            dim=1,
            keepdim=True,
        )
        flatness_gate = ((flatness - 0.40) / 0.25).clamp(0.0, 1.0)

        # 5. Exact LF / HF split
        x_hf = torch.istft(
            spec * freq_weight,
            n_fft=n_fft,
            hop_length=hop,
            window=window,
            length=n,
        )
        x_lf = x - x_hf

        # 6. Synthesize decorrelated stereo HF noise matching mag_smooth
        target_hf_mag = mag_smooth * freq_weight
        gen = torch.Generator(device=x.device).manual_seed(42)
        spec_n = torch.stft(
            torch.randn_like(x, generator=gen),
            n_fft=n_fft,
            hop_length=hop,
            window=window,
            return_complex=True,
        )
        spec_n = spec_n * (target_hf_mag / spec_n.abs().clamp_min_(eps))
        y_hf_noise = torch.istft(
            spec_n,
            n_fft=n_fft,
            hop_length=hop,
            window=window,
            length=n,
        )

        for _ in range(1 + max(0, reprojection_passes)):
            spec_n2 = torch.stft(
                y_hf_noise,
                n_fft=n_fft,
                hop_length=hop,
                window=window,
                return_complex=True,
            )
            spec_n2 = spec_n2 * (target_hf_mag / spec_n2.abs().clamp_min(eps))
            y_hf_noise = torch.istft(
                spec_n2,
                n_fft=n_fft,
                hop_length=hop,
                window=window,
                length=n,
            )

        # 7. Constant-power crossfade on HF band
        p = (strength * decay_gate * flatness_gate).clamp(0.0, 1.0)
        p_samp = (
            F.interpolate(
                p,
                size=n,
                mode="linear",
                align_corners=True,
            )
            .squeeze(1)
            .clamp_(0.0, 1.0)
        )
        y_hf = (1.0 - p_samp).sqrt_() * x_hf + p_samp.sqrt() * y_hf_noise

        y = x_lf + y_hf
        print(
            f"SHAPE: x={x.shape}, p={p.shape}, y={y.shape}, y_hf={y_hf.shape}, y_hf_noise={y_hf_noise.shape},  x_lf={x_lf.shape}, orig={orig_shape}",
        )
        y = y.reshape(orig_shape).to(dtype=orig_dtype)
        # y = (x_lf + y_hf).reshape(*orig_shape[:-1], -1).to(dtype=orig_dtype)
        cls.check_audio(waveform=y, label="final", sample_rate=sample_rate, secs=4.0)
        return IO.NodeOutput(audio | {"waveform": y})


#
#
#         b, c, n = waveform.shape
#         cls.check_audio(waveform=waveform, label="original", sample_rate=sample_rate)
#         x = waveform.reshape(b * c, n).float()
#         F = torch.nn.functional  # noqa: N806
#
#         eps = 1e-8
#         n_fft = 1024
#         hop = max(
#             1, round(sample_rate / 200.0)
#         )  # 240 @ 48 kHz -> 200 Hz (8 frames = 25 Hz)
#         window = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
#
#         spec = torch.stft(
#             x, n_fft=n_fft, hop_length=hop, window=window, return_complex=True
#         )
#         mag = spec.abs()  # (bc, num_bins, num_frames)
#         num_bins, num_frames = mag.shape[-2:]
#
#         # Zero-phase 9-tap kernel for 200 Hz STFT: exact notches at 25, 50, 75, and 100 Hz
#         kernel = torch.tensor(
#             (1 / 16, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 16),
#             device=x.device,
#             dtype=x.dtype,
#         )[None, None]
#         mag_padded = F.pad(
#             mag.reshape(b * c * num_bins, 1, num_frames),
#             (4, 4),
#             mode="replicate",
#         )
#         mag_smooth = F.conv1d(mag_padded, kernel).reshape(b * c, num_bins, num_frames)
#
#         # Frequency weighting: 0 below 1.5 kHz, ramping to 1.0 above 4.0 kHz
#         freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate, device=x.device)
#         freq_weight = (
#             ((freqs - 1500.0) / (4000.0 - 1500.0)).clamp(0.0, 1.0).view(1, num_bins, 1)
#         )
#
#         # Transient gate: compare against previous 5 frames (25 ms history)
#         prev_kernel = torch.tensor(
#             (0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
#             device=x.device,
#             dtype=x.dtype,
#         )[None, None]
#         # prev_padded = F.pad(
#         #     mag.reshape(b * c * num_bins, 1, num_frames),
#         #     (5, 5),
#         #     mode="replicate",
#         # )
#         # prev_avg = F.conv1d(prev_padded, prev_kernel).reshape(
#         #     b * c,
#         #     num_bins,
#         #     num_frames,
#         # )
#         # rise_ratio = mag / prev_avg.clamp_min(1e-7)
#         # transient_protect = ((rise_ratio - 1.35) / 0.8).clamp(0.0, 1.0)
#         # decay_gate = 1.0 - transient_protect
#
#         # Broadband transient gate: sum energy across bins (or >1.5 kHz bins) instead of per-bin
#         frame_energy = mag.pow(2).sum(dim=1, keepdim=True).sqrt()  # (bc, 1, num_frames)
#         prev_energy_padded = F.pad(frame_energy, (5, 5), mode="replicate")
#         prev_energy_avg = F.conv1d(prev_energy_padded, prev_kernel)
#
#         rise_ratio = frame_energy / prev_energy_avg.clamp_min(1e-7)
#         transient_protect = ((rise_ratio - 1.35) / 0.8).clamp(
#             0.0,
#             1.0,
#         )  # (bc, 1, num_frames)
#         decay_gate = 1.0 - transient_protect
#
#         blend = (strength * freq_weight * decay_gate).clamp(0.0, 1.0)
#         mag_out = mag * (1.0 - blend) + mag_smooth * blend
#
#         # Reconstruct without mutating mag_out
#         spec_out = spec * (mag_out / mag.clamp_min(eps))
#         y = torch.istft(spec_out, n_fft=n_fft, hop_length=hop, window=window, length=n)
#         cls.check_audio(
#             waveform=y.reshape(orig_shape),
#             label="before reproj",
#             sample_rate=sample_rate,
#         )
#         for _ in range(reprojection_passes):
#             spec2 = torch.stft(
#                 y,
#                 n_fft=n_fft,
#                 hop_length=hop,
#                 window=window,
#                 return_complex=True,
#             )
#             spec2 = spec2 * (mag_out / spec2.abs().clamp_min(eps))
#             y = torch.istft(spec2, n_fft=n_fft, hop_length=hop, window=window, length=n)
#
#         y = y.reshape(orig_shape).to(dtype=orig_dtype)
#         cls.check_audio(waveform=y, label="final", sample_rate=sample_rate)
#         return IO.NodeOutput(audio | {"waveform": y})
