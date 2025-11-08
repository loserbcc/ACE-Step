#!/usr/bin/env python3
"""
Test ACE-Step inference on NVIDIA GB10 (ARM64 Grace-Blackwell)
"""

from acestep.pipeline_ace_step import ACEStepPipeline
import time

print("=" * 80)
print("ACE-Step GB10 Test - ARM64 Grace-Blackwell")
print("=" * 80)

# Initialize pipeline (will download models on first run)
print("\nInitializing ACE-Step pipeline...")
print("Note: First run will download ~8.28GB of models")
start_time = time.time()

pipeline = ACEStepPipeline.from_pretrained(
    "ACE-Step/ACE-Step-v1-3.5B",
    torch_dtype="auto",
    device_id=0
)

init_time = time.time() - start_time
print(f"✓ Pipeline initialized in {init_time:.2f}s")

# Test generation
print("\nGenerating 10-second test audio...")
print("Prompt: melodic techno, instrumental, synthesizer, 124 bpm")

gen_start = time.time()
output = pipeline(
    prompt="melodic techno, instrumental, synthesizer, 124 bpm, minor key",
    lyrics="",  # instrumental
    duration=10,  # 10 seconds for quick test
    num_inference_steps=27,  # Fast test (60 for quality)
    guidance_scale=4.0,
    seed=42
)

gen_time = time.time() - gen_start
print(f"✓ Generated in {gen_time:.2f}s")
print(f"  Speed: {gen_time/10:.2f}s per second of audio")

# Save output
output_path = "test_gb10_output.wav"
output.save(output_path)
print(f"✓ Saved to: {output_path}")

print("\n" + "=" * 80)
print("Performance Summary")
print("=" * 80)
print(f"Initialization: {init_time:.2f}s")
print(f"Generation (10s audio, 27 steps): {gen_time:.2f}s")
print(f"Real-time factor: {10/gen_time:.2f}x")
print("=" * 80)
