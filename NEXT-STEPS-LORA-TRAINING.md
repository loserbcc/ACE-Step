# ACE-Step LoRA Training - Next Steps

**Status:** Installation and testing complete ✅
**System:** elack (ARM64 GB10 - 119.7GB unified memory)
**Date:** November 8, 2025

## Phase 1: Installation & Testing ✅ COMPLETE

- [x] ACE-Step installed with ARM64 compatibility fixes
- [x] Generated 30s instrumental successfully
- [x] Generated 60s song with vocals and lyrics
- [x] Verified playback on moya
- [x] Performance validated (~2.5x real-time)

## Phase 2: LoRA Training Preparation

### Overview
Train a LoRA (Low-Rank Adaptation) model on custom MP3s to fine-tune ACE-Step for a specific music style or artist.

### Requirements

1. **Dataset Preparation**
   - Collect 50-100 MP3 files of target style/artist
   - Organize in a single directory
   - Recommended: Similar genre, tempo, and style for best results

2. **Metadata Creation**
   - Create prompts for each song (genre, instruments, tempo, mood, key)
   - Extract or write lyrics for vocal tracks
   - Format: JSON or CSV with song-to-metadata mapping

3. **Dataset Conversion**
   - Use `data/convert2hf_dataset.py` to convert MP3s to HuggingFace dataset
   - Script handles audio preprocessing and mel-spectrogram conversion

4. **Training Configuration**
   - Edit `config/trainer.yaml` for LoRA settings
   - Key parameters:
     - `lora_rank`: 128-256 (higher = more parameters, better quality)
     - `learning_rate`: 1e-4 to 5e-4
     - `batch_size`: Start with 1-2 (depends on 119GB memory)
     - `num_epochs`: 50-100

### Workflow Steps

```bash
# 1. Activate environment
cd ~/ai-infrastructure/audio-generation/ace-step/ACE-Step
source .venv/bin/activate

# 2. Organize your MP3s
mkdir -p training_data/my_music_style
# Copy your MP3s here

# 3. Create metadata file
# training_data/metadata.json:
# {
#   "song1.mp3": {
#     "prompt": "indie rock, electric guitar, drums, 140 BPM, minor key",
#     "lyrics": "[verse]\n...\n[chorus]\n..."
#   }
# }

# 4. Convert to HuggingFace dataset
python data/convert2hf_dataset.py \
  --audio_dir training_data/my_music_style \
  --metadata training_data/metadata.json \
  --output_dir training_data/hf_dataset

# 5. Configure training
# Edit config/trainer.yaml:
# - Set dataset path
# - Configure LoRA rank and learning rate
# - Set output directory

# 6. Launch training
python trainer.py \
  --config config/trainer.yaml \
  --lora_rank 256 \
  --num_epochs 100

# 7. Monitor training
# - Check tensorboard logs
# - Validate with checkpoints
# - Generate test samples periodically
```

### GB10 Advantages for Training

- **119.7GB Unified Memory:** No VRAM constraints
- **High LoRA rank:** Can use r=256 comfortably (vs r=64 on limited VRAM)
- **Batch size:** Can use larger batches for faster training
- **Gradient checkpointing:** Optional (plenty of memory)

### Expected Training Time

- **50 songs, 100 epochs, r=256:** ~12-24 hours (estimate)
- **Checkpoint every 10 epochs:** Allows early stopping if quality is good
- **Validation:** Generate samples every 5-10 epochs to monitor quality

### Files to Review

- `data/convert2hf_dataset.py` - Dataset preparation script
- `trainer.py` - Main training script
- `config/trainer.yaml` - Training configuration
- `config/model.yaml` - Model architecture config

### Key Training Parameters

| Parameter | Recommended | Notes |
|-----------|-------------|-------|
| lora_rank | 128-256 | Higher = better quality, more VRAM |
| learning_rate | 1e-4 to 5e-4 | Start conservative |
| batch_size | 2-4 | GB10 can handle larger |
| gradient_accumulation | 2-4 | Effective batch size multiplier |
| num_epochs | 50-100 | Monitor overfitting |
| warmup_steps | 500-1000 | Stabilize early training |
| save_steps | 500 | Checkpoint frequency |

### Tips for Best Results

1. **Consistent Dataset:** Use songs with similar production quality
2. **Accurate Prompts:** Detailed descriptions improve conditioning
3. **Lyric Alignment:** If training on vocals, ensure lyrics match audio
4. **Validation Set:** Hold out 10% for validation
5. **Early Stopping:** Monitor validation loss, stop if overfitting
6. **Experiment:** Try different LoRA ranks and learning rates

### Troubleshooting

- **OOM errors:** Reduce batch_size or lora_rank
- **Slow convergence:** Increase learning_rate slightly
- **Overfitting:** Reduce num_epochs or increase dropout
- **Poor quality:** Increase lora_rank or collect more data

## Next Actions

Once you have your MP3 collection ready:

1. Create the `training_data/` directory structure
2. Write metadata.json with prompts and lyrics
3. Run dataset conversion
4. Review and adjust `config/trainer.yaml`
5. Launch training with monitoring

The GB10 system is ideal for this - you have more memory than most LoRA training setups, which means you can train higher-quality adapters.
