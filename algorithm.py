import random
import time
from PIL import Image, ImageDraw, ImageFont
import os
import sys
import numpy as np
from multiprocessing import Pool
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')
from config import NUM_SPRITES, POPULATION_SIZE, CPU_CORES, MAX_GENERATIONS, TIME_LIMIT, CHEATING_RATE



def evaluate_fitness(individual, target_array, font_cache):
    """Compute fitness of an individual
       Fitness is based on pixel-wise RMSE between rendered and target images."""
    rendered = individual.render(font_cache)
    rendered_array = np.array(rendered, dtype=np.float32)

    diff = target_array - rendered_array
    mse = np.mean(diff ** 2)
    rmse = np.sqrt(mse)

    fitness = 1.0 - (rmse / 255.0)
    return max(0.0, min(1.0, fitness))

class NumberSprite:
    """A single symbol placed on the canvas.
       Acts as a 'gene' that contributes to the rendered image."""
    def __init__(self, img_width, img_height):
        self.img_width = img_width
        self.img_height = img_height
        self.x = random.randint(0, img_width - 1)
        self.y = random.randint(0, img_height - 1)
        self.size = random.randint(8, 35)
        self.symbol = random.choice(['5', '2'])
        self.color = (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255)
        )
        self.alpha = random.uniform(0.4, 1.0)

    def mutate(self, mutation_rate, target_img=None):
        """Apply randomized changes to sprite position, size, color,
           symbol, and alpha channel."""
        # Positional change
        if random.random() < mutation_rate:
            self.x = max(0, min(self.img_width - 1, self.x + random.randint(-8, 8)))
            self.y = max(0, min(self.img_height - 1, self.y + random.randint(-8, 8)))

        # Size change
        if random.random() < mutation_rate:
            self.size = max(6, min(40, self.size + random.randint(-2, 2)))

        # Color change
        if random.random() < mutation_rate:
            if target_img and random.random() < CHEATING_RATE:
                target_pixels = target_img.load()
                if 0 <= self.x < self.img_width and 0 <= self.y < self.img_height:
                    px = target_pixels[self.x, self.y]
                    blend = random.uniform(0.3, 0.6)
                    self.color = tuple(
                        int(self.color[i] * (1 - blend) + px[i] * blend)
                        for i in range(3)
                    )
            else:
                ch = random.randint(0, 2)
                delta = random.randint(-15, 15)
                c = list(self.color)
                c[ch] = max(0, min(255, c[ch] + delta))
                self.color = tuple(c)

        # Opacity change
        if random.random() < mutation_rate * 0.5:
            self.alpha = max(0.3, min(1.0, self.alpha + random.uniform(-0.08, 0.08)))

        # Occasionally switch the symbol
        if random.random() < mutation_rate * 0.2:
            self.symbol = random.choice(['5', '2'])

    def copy(self):
        """Create a deep copy of the sprite."""
        new = NumberSprite(self.img_width, self.img_height)
        new.x = self.x
        new.y = self.y
        new.size = self.size
        new.symbol = self.symbol
        new.color = self.color
        new.alpha = self.alpha
        return new


class Individual:
    """A complete candidate image formed by a collection of sprites."""
    def __init__(self, num_sprites, img_width, img_height):
        self.num_sprites = num_sprites
        self.img_width = img_width
        self.img_height = img_height
        self.fitness = 0.0
        self.sprites = [NumberSprite(img_width, img_height) for _ in range(num_sprites)]

    def render(self, font_cache):
        """Render an individual by drawing all sprites in size-sorted layers
           (larger symbols drawn first)."""
        img = Image.new('RGB', (self.img_width, self.img_height), (255, 255, 255))

        sprites_by_size = {}
        for s in self.sprites:
            sprites_by_size.setdefault(s.size, []).append(s)

        for size in sorted(sprites_by_size.keys(), reverse=True):
            layer = Image.new('RGBA', (self.img_width, self.img_height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(layer)

            # Load/cached font at correct size
            if size not in font_cache:
                try:
                    font_cache[size] = ImageFont.truetype("/System/Library/Fonts/Courier.ttc", size)
                except:
                    try:
                        font_cache[size] = ImageFont.truetype("arial.ttf", size)
                    except:
                        try:
                            font_cache[size] = ImageFont.truetype(
                                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size
                            )
                        except:
                            font_cache[size] = ImageFont.load_default()

            font = font_cache[size]

            # Paint sprites of this size onto the layer
            for s in sprites_by_size[size]:
                r, g, b = s.color
                draw.text(
                    (s.x, s.y),
                    s.symbol,
                    fill=(r, g, b, int(s.alpha * 255)),
                    font=font
                )

            img.paste(layer, (0, 0), layer)

        return img

    def copy(self):
        """Deep copy of an individual including all sprites."""
        new = Individual(self.num_sprites, self.img_width, self.img_height)
        new.sprites = [s.copy() for s in self.sprites]
        new.fitness = self.fitness
        return new


class EvolutionaryAlgorithm:
    """Population management, selection, crossover,
       mutation, fitness evaluation, and convergence logic."""
    def __init__(self, target_image_path, num_sprites, population_size, num_workers):

        self.target_img = Image.open(target_image_path).convert('RGB')
        w, h = self.target_img.size

        # Normalize target image resolution
        if (w, h) != (512, 512):
            self.target_img = self.target_img.resize((512, 512), Image.LANCZOS)

        self.img_width = 512
        self.img_height = 512
        self.target_array = np.array(self.target_img, dtype=np.float32)

        self.num_sprites = num_sprites
        self.population_size = population_size
        self.mutation_rate = 0.16
        self.elite_size = 4
        self.best_parents = 3
        self.num_workers = num_workers
        self.font_cache = {}

        # Evolution tracking
        self.generation = 0
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.best_individual = None
        self.best_images = []

    def initialize_population(self):
        """Create a population of random individuals."""
        return [Individual(self.num_sprites, self.img_width, self.img_height)
                for _ in range(self.population_size)]

    def calculate_fitness_fast(self, individual):
        """Fitness calculation without mutliprocessing"""
        rendered = individual.render(self.font_cache)
        arr = np.array(rendered, dtype=np.float32)
        diff = self.target_array - arr
        rmse = np.sqrt(np.mean(diff**2))
        return max(0.0, min(1.0, 1.0 - rmse / 255.0))

    def evaluate_population(self, population):
        """Evaluate all individuals using parallel workers."""
        if self.num_workers > 1 and len(population) > 1:
            with Pool(processes=self.num_workers) as pool:
                results = pool.starmap(
                    evaluate_fitness,
                    [(ind, self.target_array, self.font_cache) for ind in population]
                )
            for ind, fit in zip(population, results):
                ind.fitness = fit
        else:
            for ind in population:
                ind.fitness = self.calculate_fitness_fast(ind)

    def parent_selection(self, population):
        """Select a parent by choosing k random individuals
           and keeping the fittest"""
        subset = random.sample(population, self.best_parents)
        return max(subset, key=lambda i: i.fitness)

    def crossover(self, parent1, parent2):
        """Uniform crossover: each sprite is independently inherited
           from parent1 or parent2."""
        child = Individual(self.num_sprites, self.img_width, self.img_height)
        child.sprites = [
            (parent1.sprites[i] if random.random() < 0.5 else parent2.sprites[i]).copy()
            for i in range(self.num_sprites)
        ]
        return child

    def mutate(self, individual):
        """Apply mutation to each sprite with a chance of local target-color adoption."""
        for sprite in individual.sprites:
            sprite.mutate(self.mutation_rate, self.target_img)

        # Occasional color sampling from target image for local refinement
        if random.random() < 0.2:
            px = self.target_img.load()
            for _ in range(random.randint(3, 10)):
                s = random.choice(individual.sprites)
                if 0 <= s.x < self.img_width and 0 <= s.y < self.img_height:
                    s.color = px[s.x, s.y]

    def evolve(self, max_generations, time_limit, save_interval, save_for_gif=False):
        """Run full evolutionary loop until stopping criteria are met:
           - time limit exceeded
           - max generation reached
           - fitness threshold reached"""
        print("\nStarting evolution\n")
        start = time.time()

        population = self.initialize_population()
        self.evaluate_population(population)

        self.generation = 0

        while self.generation < max_generations:
            elapsed = time.time() - start
            if elapsed > time_limit:
                print("Time limit reached")
                break

            # Sort individuals by descending fitness
            population.sort(key=lambda ind: ind.fitness, reverse=True)

            best_fit = population[0].fitness
            avg_fit = sum(ind.fitness for ind in population) / len(population)
            self.best_fitness_history.append(best_fit)
            self.avg_fitness_history.append(avg_fit)

            # Track global best
            if not self.best_individual or best_fit > self.best_individual.fitness:
                self.best_individual = population[0].copy()

            # Early convergence
            if best_fit > 0.9:
                print("Converged!")
                if save_for_gif and self.generation % save_interval != 0:
                    self.best_images.append(population[0].render(self.font_cache).copy())
                break

            # Create next generation
            new_pop = [ind.copy() for ind in population[:self.elite_size]]

            while len(new_pop) < self.population_size:
                p1 = self.parent_selection(population)
                p2 = self.parent_selection(population)
                child = self.crossover(p1, p2) if random.random() < 0.9 else p1.copy()
                self.mutate(child)
                new_pop.append(child)

            self.evaluate_population(new_pop)
            population = new_pop
            self.generation += 1

        print(f"\nCompleted in {time.time() - start:.2f}s, {self.generation} generations")
        print(f"Best fitness: {self.best_individual.fitness:.6f}\n")

        return self.best_individual, time.time() - start


def plot_fitness(best_history, avg_history, output_name, image_idx):
    """Plot the evolution of best and average fitness over generations."""
    plt.figure(figsize=(10, 6))
    gen = list(range(len(best_history)))

    plt.plot(gen, best_history, 'b-', label='Best Fitness', linewidth=2)
    plt.plot(gen, avg_history, 'r-', label='Average Fitness', linewidth=2)

    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    name = f"{output_name}{image_idx}_plot.png"
    plt.savefig(name, dpi=150)
    plt.close()
    return name


def main():
    if len(sys.argv) < 2:
        print("Usage: python script.py <input_image_path> [output_name]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_name = sys.argv[2] if len(sys.argv) > 2 else "Output"

    image_idx = ''.join(filter(str.isdigit, os.path.basename(input_path))) or '1'

    print("=" * 50)
    print("Evolutionary Algorithm")
    print("=" * 50)
    print(f"Input: {input_path}")
    print("=" * 50)

    all_stats = []
    all_best_images = []

    ea = EvolutionaryAlgorithm(
        target_image_path=input_path,
        num_sprites=NUM_SPRITES,
        population_size=POPULATION_SIZE,
        num_workers=CPU_CORES
    )

    #for gifs

    best, elapsed = ea.evolve(
        max_generations=MAX_GENERATIONS,
        time_limit=TIME_LIMIT
    )

    # Save 5 output variations per run
    print(f"Saving outputs for run...")
    for idx in range(1, 6):
        filename = f"{output_name}{image_idx}_{idx}.jpg"

        if idx == 1:
            img = best.render(ea.font_cache)
        else:
            v = best.copy()
            for _ in range((idx - 1) * 2):
                ea.mutate(v)
            img = v.render(ea.font_cache)

        img.save(filename, quality=95)
        print(f"{filename}")

    plot_name = plot_fitness(
        ea.best_fitness_history,
        ea.avg_fitness_history,
        output_name,
        image_idx
    )
    print(f"{plot_name}")

    all_stats.append({
        'generations': ea.generation,
        'time': elapsed,
        'best_fitness': best.fitness,
        'avg_fitness': ea.avg_fitness_history[-1] if ea.avg_fitness_history else 0
    })


    # Save summary info
    print(f"\n{'=' * 50}\nSaving summary")
    stats_file = f"{output_name}_stats.txt"

    with open(stats_file, 'w') as f:
        f.write("Evolution Statistics\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Symbols used: [5, 2]\n")
        f.write(f"Number of sprites: {NUM_SPRITES}\n")
        f.write(f"Population size: {POPULATION_SIZE}\n")
        f.write(f"Mutation rate: 0.16\n\n")

        average_time = sum(s['time'] for s in all_stats) / len(all_stats)
        average_gen = sum(s['generations'] for s in all_stats) / len(all_stats)
        average_fit = sum(s['best_fitness'] for s in all_stats) / len(all_stats)

        f.write("SUMMARY:\n")
        f.write(f"Average time: {average_time:.2f}s\n")
        f.write(f"Average generations: {average_gen:.1f}\n")
        f.write(f"Average best fitness: {average_fit:.6f}\n\n")

    print(f"{stats_file}")
    print(f"\n{'=' * 50}\nCOMPLETED!\n{'=' * 50}\n")


if __name__ == "__main__":
    main()
