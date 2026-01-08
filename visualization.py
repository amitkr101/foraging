"""
Visualization and Analysis Tools
"""
import matplotlib.pyplot as plt
import numpy as np
import os
import pickle
from typing import List, Dict
import pygame


def plot_fitness_over_generations(stats, output_dir: str):
    """Plot fitness progression over generations"""
    generation = range(len(stats.most_fit_genomes))
    best_fitness = [g.fitness for g in stats.most_fit_genomes]
    avg_fitness = stats.get_fitness_mean()
    
    plt.figure(figsize=(10, 6))
    plt.plot(generation, best_fitness, label='Best Fitness', linewidth=2, color='#2ecc71')
    plt.plot(generation, avg_fitness, label='Average Fitness', linewidth=2, color='#3498db', alpha=0.7)
    plt.xlabel('Generation', fontsize=12)
    plt.ylabel('Fitness', fontsize=12)
    plt.title('Fitness Over Generations', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, 'fitness_over_generations.png')
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"Saved fitness plot to {filepath}")


def plot_arrival_time_histogram(metrics_list: List[Dict], output_dir: str):
    """Plot histogram of arrival times relative to bloom"""
    arrival_times = []
    
    for metrics in metrics_list:
        for collection in metrics.get('bloom_collections', []):
            arrival_times.append(collection['arrival_time_relative'])
    
    if len(arrival_times) == 0:
        print("No bloom collections to plot")
        return
    
    plt.figure(figsize=(10, 6))
    plt.hist(arrival_times, bins=30, color='#9b59b6', alpha=0.7, edgecolor='black')
    plt.xlabel('Arrival Time Relative to Bloom Start', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Arrival Times', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, 'arrival_time_histogram.png')
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"Saved arrival time histogram to {filepath}")


def plot_reward_trajectory(metrics: Dict, output_dir: str, filename: str = 'reward_trajectory.png'):
    """Plot reward over time for a single episode"""
    rewards = metrics['reward_history']
    
    plt.figure(figsize=(12, 6))
    plt.plot(rewards, linewidth=1, color='#e74c3c', alpha=0.7)
    plt.xlabel('Timestep', fontsize=12)
    plt.ylabel('Reward', fontsize=12)
    plt.title('Reward Over Time', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"Saved reward trajectory to {filepath}")


def plot_energy_trajectory(metrics: Dict, output_dir: str, filename: str = 'energy_trajectory.png'):
    """Plot energy over time"""
    energy = metrics['energy_history']
    
    plt.figure(figsize=(12, 6))
    plt.plot(energy, linewidth=2, color='#f39c12')
    plt.xlabel('Timestep', fontsize=12)
    plt.ylabel('Energy', fontsize=12)
    plt.title('Energy Over Time', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"Saved energy trajectory to {filepath}")


def plot_position_heatmap(metrics: Dict, output_dir: str, grid_size: int = 30):
    """Plot heatmap of agent positions"""
    positions = metrics['position_history']
    
    # Create heatmap
    heatmap = np.zeros((grid_size, grid_size))
    for x, y in positions:
        if 0 <= x < grid_size and 0 <= y < grid_size:
            heatmap[y, x] += 1
    
    plt.figure(figsize=(10, 10))
    plt.imshow(heatmap, cmap='hot', interpolation='nearest', origin='lower')
    plt.colorbar(label='Visit Count')
    plt.xlabel('X Position', fontsize=12)
    plt.ylabel('Y Position', fontsize=12)
    plt.title('Agent Position Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, 'position_heatmap.png')
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"Saved position heatmap to {filepath}")


def save_metrics_to_csv(metrics: Dict, output_dir: str, filename: str = 'metrics.csv'):
    """Save metrics to CSV file"""
    import csv
    
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Write summary
        writer.writerow(['Metric', 'Value'])
        writer.writerow(['Total Reward', metrics['total_reward']])
        writer.writerow(['Energy Remaining', metrics['energy_remaining']])
        writer.writerow(['Blooms Collected', metrics['blooms_collected']])
        writer.writerow([])
        
        # Write bloom collections
        writer.writerow(['Bloom Collections'])
        writer.writerow(['Timestep', 'Flower X', 'Flower Y', 'Arrival Time Relative'])
        for collection in metrics.get('bloom_collections', []):
            writer.writerow([
                collection['timestep'],
                collection['flower'][0],
                collection['flower'][1],
                collection['arrival_time_relative']
            ])
    
    print(f"Saved metrics to {filepath}")


def record_episode_video(env, agent, output_dir: str, filename: str = 'episode.mp4', fps: int = 30):
    """Record video of agent episode using Pygame"""
    import pygame
    
    pygame.init()
    screen = pygame.display.set_mode((env.width, env.height))
    pygame.display.set_caption("Foraging Agent")
    
    # For video recording, we'll save frames and use external tool
    # For now, just create a GIF using saved frames
    frames = []
    
    obs = env.reset()
    agent.reset()
    done = False
    
    frame_count = 0
    save_every = 5  # Save every 5th frame to reduce size
    
    while not done:
        action = agent.act(obs)
        obs, reward, done, info = env.step(action)
        
        if frame_count % save_every == 0:
            env.render(screen)
            pygame.display.flip()
            
            # Save frame
            frame_surface = screen.copy()
            frames.append(frame_surface)
        
        frame_count += 1
    
    # Save frames as images
    frames_dir = os.path.join(output_dir, 'frames')
    os.makedirs(frames_dir, exist_ok=True)
    
    for i, frame in enumerate(frames):
        frame_path = os.path.join(frames_dir, f'frame_{i:04d}.png')
        pygame.image.save(frame, frame_path)
    
    pygame.quit()
    
    print(f"Saved {len(frames)} frames to {frames_dir}")
    print(f"To create video, run: ffmpeg -framerate {fps} -i {frames_dir}/frame_%04d.png -c:v libx264 -pix_fmt yuv420p {os.path.join(output_dir, filename)}")


def create_analysis_report(stats, metrics_list: List[Dict], output_dir: str):
    """Create comprehensive analysis report"""
    print("\n" + "="*60)
    print("ANALYSIS REPORT")
    print("="*60)
    
    # Plot fitness
    plot_fitness_over_generations(stats, output_dir)
    
    # Plot arrival times
    plot_arrival_time_histogram(metrics_list, output_dir)
    
    # Plot best agent's performance
    if len(metrics_list) > 0:
        best_metrics = max(metrics_list, key=lambda m: m['total_reward'])
        plot_reward_trajectory(best_metrics, output_dir)
        plot_energy_trajectory(best_metrics, output_dir)
        plot_position_heatmap(best_metrics, output_dir)
        save_metrics_to_csv(best_metrics, output_dir)
    
    print("="*60)
    print("Analysis complete! All plots saved.")
    print("="*60 + "\n")
