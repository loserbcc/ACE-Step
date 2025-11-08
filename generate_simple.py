#!/usr/bin/env python3
"""
Simple ACE-Step generation script with soundfile saving (ARM64 workaround)
"""
import torch
import soundfile as sf
from acestep.pipeline_ace_step import ACEStepPipeline

print("Loading ACE-Step model...")
pipeline = ACEStepPipeline(
    checkpoint_dir="",  # Use default cache
    dtype="bfloat16",
    torch_compile=False,
    cpu_offload=False,
    overlapped_decode=False
)

print("\nGenerating 30-second test song...")
# Simple prompt
prompt = "electronic, synth-pop, uplifting, 128 BPM"
lyrics = ""  # Instrumental

# Generate
output_dict = pipeline(
    audio_duration=30,  # 30 seconds
    prompt=prompt,
    lyrics=lyrics,
    infer_step=27,  # Fast generation
    guidance_scale=4.0,
    scheduler_type='euler',
    cfg_type='apg',
    omega_scale=10,
    manual_seeds='42',
    guidance_interval=0.5,
    guidance_interval_decay=0,
    min_guidance_scale=3,
    use_erg_tag=True,
    use_erg_lyric=True,
    use_erg_diffusion=True,
    oss_steps='',
    guidance_scale_text=0.0,
    guidance_scale_lyric=0.0,
    save_path=None  # Don't let it try to save
)

# Get the audio tensor
audio_paths = output_dict
print(f"\nGenerated audio path: {audio_paths}")

print("Done!")
