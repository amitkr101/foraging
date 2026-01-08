"""
Evolution using NEAT
"""
import neat
import numpy as np
import pickle
import os
from typing import List, Tuple, Dict
from environment import ForagingEnvironment
from agent import RecurrentAgent, evaluate_genome
import multiprocessing as mp


class NeuroEvolution:
    """NEAT-based neuroevolution for foraging agents"""
    
    def __init__(self, 
                 config_path: str,
                 num_flowers: int,
                 condition: str,
                 episode_length: int,
                 output_dir: str,
                 population_size: int = 50,
                 num_workers: int = 1,
                 show_evolution: bool = False):
        
        self.config_path = config_path
        self.num_flowers = num_flowers
        self.condition = condition
        self.episode_length = episode_length
        self.output_dir = output_dir
        self.num_workers = num_workers
        self.population_size = population_size
        self.show_evolution = show_evolution
        
        # Calculate num_inputs
        # We now only observe the nearest 5 flowers to simplify the input space
        inputs_per_flower = 3 if self.condition != 'C' else 4
        num_inputs = 5 * inputs_per_flower + 2
        
        # Create temporary config file with correct num_inputs and pop_size
        temp_config_path = os.path.join(output_dir, 'neat_config_temp.txt')
        with open(config_path, 'r') as f:
            config_content = f.read()
        
        # Replace num_inputs and pop_size lines
        import re
        config_content = re.sub(
            r'num_inputs\s*=\s*\d+',
            f'num_inputs              = {num_inputs}',
            config_content
        )
        config_content = re.sub(
            r'pop_size\s*=\s*\d+',
            f'pop_size              = {population_size}',
            config_content
        )
        
        # Adjust elitism for small populations
        elitism = min(2, max(1, population_size // 25))
        species_elitism = min(2, max(1, population_size // 25))
        
        # Simple replacements (will replace all occurrences, but that's fine for these unique keys)
        config_content = re.sub(
            r'elitism\s*=\s*\d+',
            f'elitism            = {elitism}',
            config_content
        )
        config_content = re.sub(
            r'species_elitism\s*=\s*\d+',
            f'species_elitism      = {species_elitism}',
            config_content
        )
        
        with open(temp_config_path, 'w') as f:
            f.write(config_content)
        
        print(f"Created temp config with num_inputs={num_inputs}, pop_size={population_size}, elitism={elitism} (flowers={self.num_flowers}, condition={self.condition})")
        
        # Load NEAT config from temporary file
        self.config = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            temp_config_path
        )
        
        # Create population AFTER updating config
        self.population = neat.Population(self.config)
        
        # Add reporters
        self.population.add_reporter(neat.StdOutReporter(True))
        self.stats = neat.StatisticsReporter()
        self.population.add_reporter(self.stats)
        
        # Track best genome
        self.best_genome = None
        self.best_fitness = float('-inf')
        
        # Generation data
        self.generation_data = []
        
    def update_config_inputs(self):
        """Update number of inputs based on flowers and condition"""
        # Base inputs per flower: dx, dy, distance (3)
        # Condition C adds pre-bloom cue: +1 per flower
        inputs_per_flower = 3 if self.condition != 'C' else 4
        
        # Total inputs: flowers * inputs_per_flower + energy + reward_flag
        num_inputs = self.num_flowers * inputs_per_flower + 2
        
        # Update config
        self.config.genome_config.num_inputs = num_inputs
        print(f"Updated num_inputs to {num_inputs} (flowers={self.num_flowers}, condition={self.condition})")
        
    def eval_genome_wrapper(self, genome, config):
        """Wrapper for genome evaluation"""
        # Create environment
        env = ForagingEnvironment(
            num_flowers=self.num_flowers,
            episode_length=self.episode_length,
            condition=self.condition
        )
        
        # Evaluate
        fitness, hidden_states, metrics = evaluate_genome(genome, config, env)
        
        return fitness
    
    def eval_genomes(self, genomes, config):
        """Evaluate all genomes in population"""
        
        # If showing evolution, we use a special parallel evaluation loop
        # to visualize all agents simultaneously
        if self.show_evolution:
            import pygame
            import random
            
            if not pygame.get_init():
                pygame.init()
            
            os.environ['SDL_VIDEO_WINDOW_POS'] = "%d,%d" % (100, 100)
            screen = pygame.display.set_mode((600, 600))
            pygame.display.set_caption(f"Evolution - Condition {self.condition} (Generation {len(self.generation_data)})")
            
            # Initialize all agents and environments
            agents = []
            envs = []
            colors = []
            
            for genome_id, genome in genomes:
                agent = RecurrentAgent(genome, config)
                agent.reset()
                
                env = ForagingEnvironment(
                    num_flowers=self.num_flowers,
                    episode_length=self.episode_length,
                    condition=self.condition
                )
                
                # Make sure all environments have SAME bloom schedule for visualization consistency
                # In Condition A, they use fixed configs, so it should be fine if initialized same way
                if len(envs) > 0:
                    env.flowers = envs[0].flowers  # Share flower instances/state for sync
                
                env.reset()
                
                agents.append(agent)
                envs.append(env)
                
                # Random distinct color
                colors.append((
                    random.randint(50, 255),
                    random.randint(50, 255),
                    random.randint(50, 255)
                ))
            
            # Run simulation step-by-step
            clock = pygame.time.Clock()
            done = False
            timestep = 0
            
            while not done and timestep < self.episode_length:
                # Handle events
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return
                
                # Step all agents
                active_agents = 0
                
                for i, agent in enumerate(agents):
                    if envs[i].energy > 0:
                        obs = envs[i].get_observation()
                        action = agent.act(obs)
                        _, reward, d, _ = envs[i].step(action)
                        agent.fitness += reward
                        active_agents += 1
                
                # Render (only if active agents remain)
                if active_agents > 0:
                    # Clear screen using first env's render method (draws background & flowers)
                    # We pass None as agent color to just draw background/flowers first
                    # But wait, render draws agent too.
                    # Let's draw background manually or modify render.
                    # Simpler: Use env[0] to draw background & flowers
                    
                    screen.fill((20, 20, 30))
                    
                    # Draw flowers (from env 0)
                    envs[0].render(screen) 
                    
                    # Draw all other agents
                    for i, env in enumerate(envs):
                        if env.energy > 0:
                            # Draw just the agent triangle
                            # We can reuse the render method but it's inefficient to redraw flowers
                            # Let's just manually draw the agent triangle here for speed
                            pixel_x = env.agent_x * env.grid_size + env.grid_size // 2
                            pixel_y = env.agent_y * env.grid_size + env.grid_size // 2
                            
                            points = [
                                (pixel_x, pixel_y - 6),
                                (pixel_x - 5, pixel_y + 5),
                                (pixel_x + 5, pixel_y + 5)
                            ]
                            pygame.draw.polygon(screen, colors[i], points)
                    
                    # Draw info overlay
                    font = pygame.font.Font(None, 24)
                    info_text = f"Gen: {len(self.generation_data)+1} | Step: {timestep} | Active: {active_agents}/{len(agents)}"
                    surface = font.render(info_text, True, (255, 255, 255))
                    screen.blit(surface, (10, 10))
                    
                    pygame.display.flip()
                    clock.tick(60) # Un-comment to cap FPS if too fast
                else:
                    done = True
                
                timestep += 1
                
            # Assign fitness
            for i, (genome_id, genome) in enumerate(genomes):
                genome.fitness = agents[i].fitness
                if genome.fitness > self.best_fitness:
                    self.best_fitness = genome.fitness
                    self.best_genome = genome
                    
        else:
            # Standard sequential evaluation (no visualization)
            for genome_id, genome in genomes:
                genome.fitness = self.eval_genome_wrapper(genome, config)
                
                # Track best
                if genome.fitness > self.best_fitness:
                    self.best_fitness = genome.fitness
                    self.best_genome = genome
    
    def run(self, generations: int) -> neat.genome.DefaultGenome:
        """Run evolution for specified generations"""
        print(f"\n{'='*60}")
        print(f"Starting Evolution - Condition {self.condition}")
        print(f"Flowers: {self.num_flowers}, Episode Length: {self.episode_length}")
        print(f"Generations: {generations}")
        print(f"{'='*60}\n")
        
        # Run NEAT
        winner = self.population.run(self.eval_genomes, generations)
        
        # Save winner
        self.save_genome(winner, 'winner')
        
        print(f"\n{'='*60}")
        print(f"Evolution Complete!")
        print(f"Best fitness: {winner.fitness:.2f}")
        print(f"{'='*60}\n")
        
        return winner
    
    def save_genome(self, genome, name: str):
        """Save genome to file"""
        filepath = os.path.join(self.output_dir, f'{name}_genome.pkl')
        with open(filepath, 'wb') as f:
            pickle.dump(genome, f)
        print(f"Saved genome to {filepath}")
    
    def load_genome(self, filepath: str):
        """Load genome from file"""
        with open(filepath, 'rb') as f:
            genome = pickle.load(f)
        return genome
    
    def get_best_agent(self) -> RecurrentAgent:
        """Get agent with best genome"""
        if self.best_genome is None:
            raise ValueError("No best genome found. Run evolution first.")
        return RecurrentAgent(self.best_genome, self.config)
    
    def save_statistics(self):
        """Save evolution statistics"""
        stats_file = os.path.join(self.output_dir, 'evolution_stats.pkl')
        with open(stats_file, 'wb') as f:
            pickle.dump(self.stats, f)
        print(f"Saved statistics to {stats_file}")
