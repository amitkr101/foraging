#!/usr/bin/env python3
"""
Main script for running neuroevolution experiments on foraging task

Usage:
    python3 main.py --flowers 3 --population 50 --generations 50 --condition A --episode-length 5000
    python3 main.py --flowers 5 --population 100 --generations 100 --condition B
    python3 main.py --condition C --visualize
"""

import argparse
import os
import sys
from datetime import datetime
import pygame
import pickle

from environment import ForagingEnvironment
from agent import RecurrentAgent, evaluate_genome
from evolution import NeuroEvolution
from visualization import (
    plot_fitness_over_generations,
    plot_arrival_time_histogram,
    plot_reward_trajectory,
    plot_energy_trajectory,
    plot_position_heatmap,
    save_metrics_to_csv,
    record_episode_video,
    create_analysis_report
)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Neuroevolution experiment for predictive foraging behavior',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run Condition A with 3 flowers for 50 generations
  python3 main.py --flowers 3 --generations 50 --condition A
  
  # Run Condition B with larger population
  python3 main.py --flowers 5 --population 100 --generations 100 --condition B
  
  # Run with visualization of best agent
  python3 main.py --condition A --visualize
  
  # Evaluate a saved genome
  python3 main.py --evaluate results/2026-01-01_16-30-00/winner_genome.pkl --visualize
        """
    )
    
    # Environment parameters
    parser.add_argument('--flowers', type=int, default=3,
                        help='Number of flowers in environment (default: 3)')
    parser.add_argument('--episode-length', type=int, default=5000,
                        help='Length of each episode in timesteps (default: 5000)')
    parser.add_argument('--condition', type=str, default='A', choices=['A', 'B', 'C', 'D'],
                        help='Experimental condition: A=fixed periodic, B=random, C=pre-bloom cue, D=reduced cost (default: A)')
    
    # Evolution parameters
    parser.add_argument('--population', type=int, default=50,
                        help='Population size for evolution (default: 50)')
    parser.add_argument('--generations', type=int, default=50,
                        help='Number of generations to evolve (default: 50)')
    parser.add_argument('--config', type=str, default='neat_config.txt',
                        help='Path to NEAT config file (default: neat_config.txt)')
    
    # Visualization and evaluation
    parser.add_argument('--visualize', action='store_true',
                        help='Visualize best agent after evolution')
    parser.add_argument('--record', action='store_true',
                        help='Record video of best agent')
    parser.add_argument('--evaluate', type=str, default=None,
                        help='Path to saved genome to evaluate (skips evolution)')
    parser.add_argument('--show-evolution', action='store_true',
                        help='Visualize the evolution process in real-time')
    
    # Output
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: results/<timestamp>)')
    
    return parser.parse_args()


def setup_output_directory(output_dir=None):
    """Create output directory with timestamp"""
    if output_dir is None:
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        output_dir = os.path.join('results', timestamp)
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    return output_dir


def visualize_agent(agent, env, output_dir, record=False):
    """Visualize agent in environment"""
    pygame.init()
    screen = pygame.display.set_mode((env.width, env.height))
    pygame.display.set_caption(f"Foraging Agent - Condition {env.condition}")
    clock = pygame.time.Clock()
    
    obs = env.reset()
    agent.reset()
    done = False
    
    frames = []
    
    running = True
    while running and not done:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        
        # Agent action
        action = agent.act(obs)
        obs, reward, done, info = env.step(action)
        
        # Render
        env.render(screen)
        pygame.display.flip()
        clock.tick(60)  # 60 FPS
        
        # Record frame if needed
        if record:
            frames.append(screen.copy())
    
    # Save frames if recording
    if record and len(frames) > 0:
        frames_dir = os.path.join(output_dir, 'frames')
        os.makedirs(frames_dir, exist_ok=True)
        
        for i, frame in enumerate(frames[::5]):  # Save every 5th frame
            frame_path = os.path.join(frames_dir, f'frame_{i:04d}.png')
            pygame.image.save(frame, frame_path)
        
        print(f"\nSaved {len(frames)//5} frames to {frames_dir}")
        print(f"To create video: ffmpeg -framerate 30 -i {frames_dir}/frame_%04d.png -c:v libx264 -pix_fmt yuv420p {os.path.join(output_dir, 'episode.mp4')}")
    
    pygame.quit()
    
    # Return metrics
    return env.get_metrics()


def evaluate_best_agents(evolution, num_episodes=10):
    """Evaluate best agent over multiple episodes"""
    print(f"\nEvaluating best agent over {num_episodes} episodes...")
    
    agent = evolution.get_best_agent()
    metrics_list = []
    
    for i in range(num_episodes):
        env = ForagingEnvironment(
            num_flowers=evolution.num_flowers,
            episode_length=evolution.episode_length,
            condition=evolution.condition
        )
        
        fitness, hidden_states, metrics = evaluate_genome(
            agent.genome, evolution.config, env
        )
        metrics_list.append(metrics)
        
        print(f"Episode {i+1}/{num_episodes}: Reward={metrics['total_reward']:.2f}, Blooms={metrics['blooms_collected']}")
    
    # Calculate statistics
    avg_reward = sum(m['total_reward'] for m in metrics_list) / len(metrics_list)
    avg_blooms = sum(m['blooms_collected'] for m in metrics_list) / len(metrics_list)
    
    print(f"\nAverage Reward: {avg_reward:.2f}")
    print(f"Average Blooms Collected: {avg_blooms:.2f}")
    
    return metrics_list


def main():
    """Main execution function"""
    args = parse_args()
    
    # Setup output directory
    output_dir = setup_output_directory(args.output_dir)
    
    # Save arguments
    args_file = os.path.join(output_dir, 'args.txt')
    with open(args_file, 'w') as f:
        for arg, value in vars(args).items():
            f.write(f"{arg}: {value}\n")
    
    print("\n" + "="*60)
    print("EMERGENCE OF PREDICTION - NEUROEVOLUTION EXPERIMENT")
    print("="*60)
    print(f"Condition: {args.condition}")
    print(f"Flowers: {args.flowers}")
    print(f"Episode Length: {args.episode_length}")
    print(f"Population: {args.population}")
    print(f"Generations: {args.generations}")
    print("="*60 + "\n")
    
    # Check if evaluating existing genome
    if args.evaluate:
        print(f"Loading genome from {args.evaluate}...")
        with open(args.evaluate, 'rb') as f:
            genome = pickle.load(f)
        
        # Create config
        import neat
        config = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            args.config
        )
        
        # Create agent
        agent = RecurrentAgent(genome, config)
        
        # Create environment
        env = ForagingEnvironment(
            num_flowers=args.flowers,
            episode_length=args.episode_length,
            condition=args.condition
        )
        
        # Visualize
        if args.visualize:
            metrics = visualize_agent(agent, env, output_dir, record=args.record)
            save_metrics_to_csv(metrics, output_dir)
        
        return
    
    # Run evolution
    evolution = NeuroEvolution(
        config_path=args.config,
        num_flowers=args.flowers,
        condition=args.condition,
        episode_length=args.episode_length,
        output_dir=output_dir,
        population_size=args.population,
        show_evolution=args.show_evolution
    )
    
    winner = evolution.run(args.generations)
    
    # Save statistics
    evolution.save_statistics()
    
    # Evaluate best agents
    metrics_list = evaluate_best_agents(evolution, num_episodes=10)
    
    # Create analysis report
    create_analysis_report(evolution.stats, metrics_list, output_dir)
    
    # Visualize if requested
    if args.visualize:
        print("\nVisualizing best agent...")
        env = ForagingEnvironment(
            num_flowers=args.flowers,
            episode_length=args.episode_length,
            condition=args.condition
        )
        agent = evolution.get_best_agent()
        metrics = visualize_agent(agent, env, output_dir, record=args.record)
    
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE!")
    print(f"Results saved to: {output_dir}")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
