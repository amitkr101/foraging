# Quick Start Guide

## Installation

```bash
cd /Users/amitkumar/Documents/Developer/foraging
pip3 install -r requirements.txt
```

## Running Experiments

### Test Run (Quick)
```bash
python3 main.py --flowers 2 --population 10 --generations 5 --condition A --episode-length 1000
```

### Standard Experiment (Recommended)
```bash
python3 main.py --flowers 3 --population 50 --generations 50 --condition A
```

### Large-Scale Experiment
```bash
python3 main.py --flowers 5 --population 100 --generations 200 --condition A
```

### Compare Conditions
```bash
# Condition A - Fixed periodic schedules (should learn prediction)
python3 main.py --flowers 3 --generations 100 --condition A

# Condition B - Random schedules (control)
python3 main.py --flowers 3 --generations 100 --condition B

# Condition C - With pre-bloom cues
python3 main.py --flowers 3 --generations 100 --condition C

# Condition D - Reduced travel cost
python3 main.py --flowers 3 --generations 100 --condition D
```

### With Visualization
```bash
python3 main.py --flowers 3 --generations 50 --condition A --visualize
```

### With Video Recording
```bash
python3 main.py --flowers 3 --generations 50 --condition A --visualize --record
```

## Understanding Results

Results are saved to `results/<timestamp>/`:

- `winner_genome.pkl` - Best evolved genome
- `fitness_over_generations.png` - Evolution progress
- `arrival_time_histogram.png` - When agents arrive at flowers
- `reward_trajectory.png` - Reward over time
- `energy_trajectory.png` - Energy management
- `position_heatmap.png` - Movement patterns
- `metrics.csv` - Detailed statistics

## Success Indicators

Look for:
1. **Increasing fitness** over generations
2. **Bloom collections > 0** in final agents
3. **Arrival times** clustered near bloom start (Condition A)
4. **Better performance** in Condition A vs B

## Troubleshooting

### Low fitness scores
- Increase generations: `--generations 100`
- Increase population: `--population 100`
- Longer episodes: `--episode-length 10000`

### Pygame display issues (macOS)
```bash
export SDL_VIDEODRIVER=x11
```

## Next Steps

1. Run Condition A with good parameters
2. Run Condition B as control
3. Compare results
4. Analyze hidden states for time representation
