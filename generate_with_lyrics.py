#!/usr/bin/env python3
"""
Generate ACE-Step song with lyrics
"""
from acestep.pipeline_ace_step import ACEStepPipeline

print("Loading ACE-Step model...")
pipeline = ACEStepPipeline(
    checkpoint_dir="",
    dtype="bfloat16",
    torch_compile=False,
    cpu_offload=False,
    overlapped_decode=False
)

print("\nGenerating song with lyrics...")

# Prompt and lyrics
prompt = "pop rock, male vocals, guitar, upbeat, 120 BPM, major key"
lyrics = """[verse]
Walking down the street on a sunny day
Got my headphones on and I'm feeling okay
The world keeps turning but I'm here to stay
Living in the moment come what may

[chorus]
We're alive tonight
Dancing in the light
Everything's alright
We're shining bright

[verse]
Coffee in my hand and a smile on my face
Taking it slow not in any race
Finding my rhythm finding my place
Life's an adventure not a chase

[chorus]
We're alive tonight
Dancing in the light
Everything's alright
We're shining bright"""

# Generate
print(f"Prompt: {prompt}")
print(f"Lyrics preview: {lyrics[:100]}...")

output_dict = pipeline(
    audio_duration=60,  # 60 seconds
    prompt=prompt,
    lyrics=lyrics,
    infer_step=60,  # Higher quality
    guidance_scale=4.0,
    scheduler_type='euler',
    cfg_type='apg',
    omega_scale=10,
    manual_seeds='12345',
    guidance_interval=0.5,
    guidance_interval_decay=0,
    min_guidance_scale=3,
    use_erg_tag=True,
    use_erg_lyric=True,
    use_erg_diffusion=True,
    oss_steps='',
    guidance_scale_text=0.0,
    guidance_scale_lyric=1.0,  # Enable lyric conditioning
    save_path=None
)

audio_path = output_dict[0]
print(f"\n✓ Generated song with lyrics!")
print(f"  Path: {audio_path}")
print(f"  Duration: 60 seconds")
print(f"  Steps: 60")
print(f"  Style: {prompt}")
print("\nDone!")
