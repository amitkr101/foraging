# Emergence of Prediction via Neuroevolution

This project implements a neuroevolution experiment to study whether **predictive behavior** can emerge in artificial agents navigating a 2D foraging environment with periodic, temporally hidden rewards.

## Overview

Agents must learn to forage for nectar from flowers that bloom periodically. The key challenge: **bloom states are hidden** unless the agent is directly on the flower, and there are **no explicit time signals**. Agents must develop internal representations of time and prediction through evolution alone.

## Installation

```bash
pip3 install pygame neat-python matplotlib numpy
```

Or use the requirements file:
```bash
pip3 install -r requirements.txt
```

## Quick Start

### Run a basic experiment (Condition A - Fixed Periodic):
```bash
python3 main.py --flowers 3 --generations 50 --condition A
```

### Run with visualization:
```bash
python3 main.py --flowers 3 --generations 50 --condition A --visualize
```

### Run with video recording:
```bash
python3 main.py --flowers 3 --generations 50 --condition A --visualize --record
```

## Experimental Conditions

- **Condition A (Main)**: Fixed periodic bloom schedules - agents should learn to predict
- **Condition B (Control)**: Randomized bloom schedules each episode - no predictability
- **Condition C (Ablation)**: Pre-bloom sensory cue added - easier prediction
- **Condition D (Ablation)**: Reduced travel cost - less pressure to optimize timing

## Command Line Arguments

### Environment Parameters
- `--flowers N`: Number of flowers in environment (default: 3)
- `--episode-length N`: Episode length in timesteps (default: 5000)
- `--condition {A,B,C,D}`: Experimental condition (default: A)

### Evolution Parameters
- `--population N`: Population size (default: 50)
- `--generations N`: Number of generations (default: 50)
- `--config PATH`: NEAT config file path (default: neat_config.txt)

### Visualization & Evaluation
- `--visualize`: Show pygame visualization of best agent
- `--record`: Record video frames of best agent
- `--evaluate PATH`: Evaluate a saved genome (skips evolution)
- `--output-dir PATH`: Custom output directory (default: results/<timestamp>)

## Examples

### Compare Conditions A and B:
```bash
# Condition A - Fixed schedules (should learn prediction)
python3 main.py --flowers 4 --generations 100 --condition A --visualize

# Condition B - Random schedules (control, no prediction possible)
python3 main.py --flowers 4 --generations 100 --condition B --visualize
```

### Large-scale experiment:
```bash
python3 main.py --flowers 5 --population 100 --generations 200 --condition A
```

### Evaluate a saved genome:
```bash
python3 main.py --evaluate results/2026-01-01_16-30-00/winner_genome.pkl --visualize
```

## Output Files

All results are saved to `results/<timestamp>/`:

- `winner_genome.pkl`: Best evolved genome
- `evolution_stats.pkl`: Evolution statistics
- `fitness_over_generations.png`: Fitness progression plot
- `arrival_time_histogram.png`: Distribution of arrival times
- `reward_trajectory.png`: Reward over time
- `energy_trajectory.png`: Energy over time
- `position_heatmap.png`: Agent movement heatmap
- `metrics.csv`: Detailed behavioral metrics
- `frames/`: Video frames (if --record used)
- `args.txt`: Experiment parameters

## Project Structure

```
foraging/
├── main.py                 # Main entry point
├── environment.py          # Foraging environment with blooming flowers
├── agent.py               # RNN agent using NEAT
├── evolution.py           # Neuroevolution system
├── visualization.py       # Analysis and plotting tools
├── neat_config.txt        # NEAT configuration
├── requirements.txt       # Python dependencies
└── results/              # Output directory
    └── <timestamp>/      # Individual experiment results
```

## Key Features

### Environment
- 600×600 pixel grid-based world
- Periodic blooming flowers (period: 200-500 steps, bloom window: 20 steps)
- Hidden bloom states (only visible when agent overlaps)
- Energy system with decay and movement costs

### Agent
- Recurrent neural network (RNN) controller
- No explicit time inputs
- Inputs: relative positions, distances, energy, reward flag
- Actions: up, down, left, right, stay

### Evolution
- NEAT (NeuroEvolution of Augmenting Topologies)
- Population-based evolution
- Fitness = total reward - energy penalties
- Mutation of weights and network structure

### Analysis
- Behavioral metrics (arrival times, waiting behavior, route patterns)
- Representational analysis (hidden state recordings)
- Comprehensive visualizations

## Success Criteria

The experiment demonstrates emergent prediction if:
1. Agents in Condition A arrive before bloom significantly more than controls
2. Performance collapses in Condition B (shuffled schedules)
3. Internal representations encode future reward timing

## Creating Videos

If you use `--record`, frames are saved to `results/<timestamp>/frames/`. To create a video:

```bash
ffmpeg -framerate 30 -i results/<timestamp>/frames/frame_%04d.png -c:v libx264 -pix_fmt yuv420p results/<timestamp>/episode.mp4
```

## Troubleshooting

### Pygame display issues on macOS
If you get display errors, try:
```bash
export SDL_VIDEODRIVER=x11
```

### Low fitness scores
- Increase generations: `--generations 100`
- Increase population: `--population 100`
- Adjust NEAT config parameters in `neat_config.txt`

## Citation

Based on the specification: "Emergence of Predictive Behavior via Neuro-Evolution"

## License

MIT License
