# Evolutionary Image Reconstruction

An evolutionary algorithm that evolves populations of semi-transparent sprites to approximate a target image through genetic operations.

## Overview

This project uses genetic algorithms to reconstruct images by placing thousands of colored, semi-transparent number sprites on a canvas. Each "individual" in the population represents a complete image composed of multiple sprites.

## How It Works

### Core Concepts

**Sprites (Genes)**: Each sprite is a single symbol with properties:
- Position (x, y coordinates)
- Size (8-40 pixels)
- Symbol
- Color (RGB values)
- Alpha (transparency: 0.3-1.0)

**Individuals**: A collection of sprites that form a complete candidate image.

**Population**: A group of individuals that evolve together over generations.

### Evolutionary Process

1. **Initialization**: Random population of individuals created with random sprite configurations
2. **Fitness Evaluation**: Each individual is rendered and compared to the target image using RMSE (Root Mean Square Error)
3. **Selection**: Fittest individuals chosen as parents using tournament selection
4. **Crossover**: Parent sprites are combined to create offspring
5. **Mutation**: Random changes applied to sprite properties with optional target-color sampling
6. **Elitism**: Top performers preserved for the next generation

The algorithm iterates until reaching a fitness threshold, generation limit, or time limit.

## Features

- **Parallel Processing**: Multi-core fitness evaluation for faster evolution
- **Adaptive Mutation**: Color sampling from target image for local refinement
- **Layer-based Rendering**: Sprites rendered by size for optimal visual results
- **Progress Tracking**: Fitness statistics and visualization
- **Multiple Outputs**: Generates variations of the best solution

## Requirements

```bash
pip install pillow numpy matplotlib
```

## Configuration

Edit `config.py` to adjust algorithm parameters:

```python
NUM_SPRITES = 20000         # Sprites per individual (higher = more detail)
POPULATION_SIZE = 10        # Population size (higher = better exploration)
CPU_CORES = 8               # CPU cores for parallel processing
MAX_GENERATIONS = 500       # Maximum generations before stopping
TIME_LIMIT = 180            # Maximum runtime in seconds
CHEATING_RATE = 0.8         # Probability of sampling target colors during mutation
```

### Parameter Guide

- **NUM_SPRITES**: Controls image detail. 10,000-30,000 recommended for 512x512 images
- **POPULATION_SIZE**: 8-20 works well; higher values slow evolution but improve exploration
- **CHEATING_RATE**: 0.7-0.9 recommended; helps convergence by biasing mutations toward target colors
- **TIME_LIMIT**: Adjust based on desired quality vs. runtime tradeoff

## Usage

### Basic Usage

```bash
python algorithm.py <input_image_path> [output_name]
```

### Examples

```bash
# Process an image into MyOutput.png
python algorithm.py landscape.png MyOutput
```

### Output Files

For each run, the algorithm generates:

1. **Reconstructed Images**: 5 variations of the best solution
   - `Output1_1.jpg` - `Output1_5.jpg` - for you to pick the best one!

2. **Fitness Plot**: Evolution progress visualization
   - `Output1_plot.png` - Best and average fitness over generations

3. **Statistics File**: Performance metrics
   - `Output_stats.txt` - Detailed statistics and configuration

## Algorithm Details

### Fitness Function

Fitness is calculated as:

```
fitness = 1.0 - (RMSE / 255.0)
```

Where RMSE is the root mean square error between rendered and target pixel values. Higher fitness (closer to 1.0) indicates better image approximation.

### Genetic Operations

**Crossover (90% probability)**:
- Uniform crossover: each sprite inherited independently from parents

**Mutation (16% base rate)**:
- Position shifts (±8 pixels)
- Size adjustments (±2 pixels)
- Color perturbations (±15 per channel)
- Alpha adjustments (±0.08)
- Symbol switching (3.2% probability)
- Target-color sampling (80% during color mutation)

**Elitism**: Top 4 individuals preserved unchanged

**Selection**: Tournament selection with k=3

### Convergence Criteria

Evolution stops when:
- Fitness exceeds 0.9 (90% similarity)
- Maximum generations reached
- Time limit exceeded

## Performance Optimization

The algorithm includes several optimizations:

- **Font Caching**: Fonts loaded once and reused
- **Multiprocessing**: Parallel fitness evaluation across CPU cores
- **Layer Rendering**: Sprites batched by size for efficient drawing
- **NumPy Arrays**: Fast pixel-wise operations for fitness calculation

## Limitations

- Target images automatically resized to 512x512 pixels
- Font availability varies by system (falls back to default if necessary)
- Memory usage scales with NUM_SPRITES × POPULATION_SIZE
- Convergence time increases with image complexity
