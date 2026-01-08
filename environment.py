"""
Foraging Environment with Periodic Blooming Flowers
"""
import pygame
import numpy as np
import random
from typing import List, Tuple, Dict


class Flower:
    """Represents a flower with periodic blooming behavior"""
    
    def __init__(self, x: int, y: int, period: int, bloom_window: int, phase_offset: int):
        self.x = x
        self.y = y
        self.period = period  # T_i
        self.bloom_window = bloom_window  # Δt
        self.phase_offset = phase_offset  # φ_i
        
    def is_blooming(self, timestep: int) -> bool:
        """Check if flower is blooming at given timestep"""
        return (timestep + self.phase_offset) % self.period < self.bloom_window
    
    def time_to_next_bloom(self, timestep: int) -> int:
        """Calculate timesteps until next bloom"""
        current_phase = (timestep + self.phase_offset) % self.period
        if current_phase < self.bloom_window:
            return 0  # Currently blooming
        return self.period - current_phase


class ForagingEnvironment:
    """2D Foraging environment with periodic blooming flowers"""
    
    def __init__(self, 
                 width: int = 600,
                 height: int = 600,
                 num_flowers: int = 3,
                 episode_length: int = 5000,
                 condition: str = 'A',
                 grid_size: int = 20):
        
        self.width = width
        self.height = height
        self.num_flowers = num_flowers
        self.episode_length = episode_length
        self.condition = condition
        self.grid_size = grid_size
        
        # Grid dimensions
        self.grid_width = width // grid_size
        self.grid_height = height // grid_size
        
        # Agent state
        self.agent_x = 0
        self.agent_y = 0
        self.energy = 1000.0
        self.timestep = 0
        self.total_reward = 0.0
        
        # Flowers
        self.flowers: List[Flower] = []
        self.fixed_flower_configs = []  # Store for condition A
        
        # Tracking
        self.reward_history = []
        self.position_history = []
        self.energy_history = []
        self.bloom_collections = []
        
        # Initialize environment
        self._initialize_flowers()
        self._reset_agent()
        
    def _initialize_flowers(self):
        """Initialize flowers based on experimental condition"""
        self.flowers = []
        
        if self.condition == 'A':
            # Fixed periodic schedules
            if not self.fixed_flower_configs:
                # Generate and store fixed configurations
                for i in range(self.num_flowers):
                    x = random.randint(2, self.grid_width - 3)
                    y = random.randint(2, self.grid_height - 3)
                    period = random.randint(200, 500)
                    bloom_window = 100 # Increased from 20
                    phase_offset = random.randint(0, period - 1)
                    self.fixed_flower_configs.append((x, y, period, bloom_window, phase_offset))
            
            # Use fixed configurations
            for config in self.fixed_flower_configs:
                x, y, period, bloom_window, phase_offset = config
                self.flowers.append(Flower(x, y, period, bloom_window, phase_offset))
                
        elif self.condition == 'B':
            # Randomized bloom schedules each episode
            for i in range(self.num_flowers):
                x = random.randint(2, self.grid_width - 3)
                y = random.randint(2, self.grid_height - 3)
                period = random.randint(200, 500)
                bloom_window = 100 # Increased from 20
                phase_offset = random.randint(0, period - 1)
                self.flowers.append(Flower(x, y, period, bloom_window, phase_offset))
                
        elif self.condition == 'C':
            # Add sensory pre-bloom cue (similar to A but with cue)
            if not self.fixed_flower_configs:
                for i in range(self.num_flowers):
                    x = random.randint(2, self.grid_width - 3)
                    y = random.randint(2, self.grid_height - 3)
                    period = random.randint(200, 500)
                    bloom_window = 100 # Increased from 20
                    phase_offset = random.randint(0, period - 1)
                    self.fixed_flower_configs.append((x, y, period, bloom_window, phase_offset))
            
            for config in self.fixed_flower_configs:
                x, y, period, bloom_window, phase_offset = config
                self.flowers.append(Flower(x, y, period, bloom_window, phase_offset))
                
        elif self.condition == 'D':
            # Reduced travel cost (handled in step function)
            if not self.fixed_flower_configs:
                for i in range(self.num_flowers):
                    x = random.randint(2, self.grid_width - 3)
                    y = random.randint(2, self.grid_height - 3)
                    period = random.randint(200, 500)
                    bloom_window = 20
                    phase_offset = random.randint(0, period - 1)
                    self.fixed_flower_configs.append((x, y, period, bloom_window, phase_offset))
            
            for config in self.fixed_flower_configs:
                x, y, period, bloom_window, phase_offset = config
                self.flowers.append(Flower(x, y, period, bloom_window, phase_offset))
    
    def _reset_agent(self):
        """Reset agent to starting position with small jitter"""
        self.agent_x = self.grid_width // 2 + random.randint(-2, 2)
        self.agent_y = self.grid_height // 2 + random.randint(-2, 2)
        self.energy = 2000.0
        self.timestep = 0
        self.total_reward = 0.0
        self.reward_history = []
        self.position_history = []
        self.energy_history = []
        self.bloom_collections = []
    
    def reset(self):
        """Reset environment for new episode"""
        # Re-initialize flowers based on condition
        if self.condition == 'B':
            # Randomize for condition B
            self._initialize_flowers()
        
        self._reset_agent()
        return self.get_observation()
    
    def get_observation(self) -> np.ndarray:
        """
        Get agent observation (no explicit time signal)
        Returns: [relative_positions, distances, energy, reward_collected_flag, pre_bloom_cues]
        inputs for NEAREST n flowers only to simplify learning
        """
        obs = []
        
        # Calculate info for all flowers
        flower_info = []
        for i, flower in enumerate(self.flowers):
            # Toroidal distance calculation
            dx = flower.x - self.agent_x
            dy = flower.y - self.agent_y
            
            # Adjust for wrap-around
            if dx > self.grid_width / 2:
                dx -= self.grid_width
            elif dx < -self.grid_width / 2:
                dx += self.grid_width
                
            if dy > self.grid_height / 2:
                dy -= self.grid_height
            elif dy < -self.grid_height / 2:
                dy += self.grid_height
                
            distance = np.sqrt(dx**2 + dy**2)
            
            # Condition C cue
            pre_bloom_cue = 0.0
            if self.condition == 'C':
                time_to_bloom = flower.time_to_next_bloom(self.timestep)
                pre_bloom_cue = 1.0 if time_to_bloom < 50 and time_to_bloom > 0 else 0.0
                
            flower_info.append({
                'dx': dx,
                'dy': dy,
                'dist': distance,
                'cue': pre_bloom_cue
            })
            
        # Sort by distance
        flower_info.sort(key=lambda x: x['dist'])
        
        # Take nearest 5 flowers (or all if fewer)
        # Using 5 to give enough context but not overwhelm
        # Note: evolution.py num_inputs calculation must match this!
        num_observed = min(len(flower_info), 5)
        
        for i in range(num_observed):
            info = flower_info[i]
            obs.extend([
                info['dx'] / self.grid_width, 
                info['dy'] / self.grid_height, 
                info['dist'] / (self.grid_width * 1.414)
            ])
            if self.condition == 'C':
                obs.append(info['cue'])
                
        # Pad with zeros if fewer than 5 flowers (unlikely with 10 flowers, but good for safety)
        max_observed = 5
        inputs_per_flower = 4 if self.condition == 'C' else 3
        while num_observed < max_observed:
            obs.extend([0.0] * inputs_per_flower)
            num_observed += 1
        
        # Current energy (normalized)
        obs.append(self.energy / 1000.0)
        
        # Reward collected this step flag
        reward_flag = 1.0 if len(self.reward_history) > 0 and self.reward_history[-1] > 0 else 0.0
        obs.append(reward_flag)
        
        return np.array(obs, dtype=np.float32)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one timestep
        Actions: 0=up, 1=down, 2=left, 3=right (NO STAY ACTION)
        Returns: (observation, reward, done, info)
        """
        # Execute action with Wrap-around logic (Toroidal World)
        if action == 0:  # Up
            self.agent_y = (self.agent_y - 1) % self.grid_height
        elif action == 1:  # Down
            self.agent_y = (self.agent_y + 1) % self.grid_height
        elif action == 2:  # Left
            self.agent_x = (self.agent_x - 1) % self.grid_width
        elif action == 3:  # Right
            self.agent_x = (self.agent_x + 1) % self.grid_width
        
        # Energy decay
        energy_cost = 0.0  # FREE MOVEMENT to encourage exploration
        self.energy -= energy_cost
        
        # Check for flower collection
        reward = -energy_cost  # Base energy decay
        collected_bloom = False
        
        for flower in self.flowers:
            if self.agent_x == flower.x and self.agent_y == flower.y:
                if flower.is_blooming(self.timestep):
                    reward += 10.0
                    collected_bloom = True
                    self.bloom_collections.append({
                        'timestep': self.timestep,
                        'flower': (flower.x, flower.y),
                        'arrival_time_relative': 0  # Arrived during bloom
                    })
        
        self.total_reward += reward
        self.timestep += 1
        
        # Track history
        self.reward_history.append(reward)
        self.position_history.append((self.agent_x, self.agent_y))
        self.energy_history.append(self.energy)
        
        # Check termination
        done = False
        if self.energy <= 0:
            reward -= 1.0  # Death penalty
            done = True
        if self.timestep >= self.episode_length:
            done = True
        
        obs = self.get_observation()
        info = {
            'timestep': self.timestep,
            'energy': self.energy,
            'total_reward': self.total_reward,
            'collected_bloom': collected_bloom
        }
        
        return obs, reward, done, info

    def render(self, screen, agent_color=None):
        """Render environment using Pygame"""
        # If no color provided, use default blue
        if agent_color is None:
            agent_color = (0, 200, 255)
            
        # Draw flowers
        for flower in self.flowers:
            pixel_x = flower.x * self.grid_size + self.grid_size // 2
            pixel_y = flower.y * self.grid_size + self.grid_size // 2
            
            # Bloom visualization
            time_to_bloom = flower.time_to_next_bloom(self.timestep)
            is_blooming = flower.is_blooming(self.timestep)
            
            if is_blooming:
                # Blooming: Bright RED/ORANGE pulsing
                color = (255, 50, 50)
                radius = self.grid_size // 1.5  # Large
            else:
                # Waiting: Green -> Yellow gradient
                # Ratio: 0 = just finished, 1 = about to bloom
                progress = 1.0 - (time_to_bloom / flower.period)
                red = int(255 * progress)
                green = 255
                blue = 0
                color = (red, green, blue)
                radius = self.grid_size // 2
            
            # Draw flower
            pygame.draw.circle(screen, color, (pixel_x, pixel_y), int(radius))
            
            # Draw timer arc or text for debugging
            # pygame.draw.circle(screen, (255, 255, 255), (pixel_x, pixel_y), self.grid_size // 2, 1)

        # Draw agent (on top)
        agent_pixel_x = self.agent_x * self.grid_size + self.grid_size // 2
        agent_pixel_y = self.agent_y * self.grid_size + self.grid_size // 2
        
        # Agent is a triangle to distinguish from round flowers
        points = [
            (agent_pixel_x, agent_pixel_y - 6),
            (agent_pixel_x - 5, agent_pixel_y + 5),
            (agent_pixel_x + 5, agent_pixel_y + 5)
        ]
        pygame.draw.polygon(screen, agent_color, points)
    
    def get_metrics(self) -> Dict:
        """Get behavioral metrics for analysis"""
        return {
            'total_reward': self.total_reward,
            'energy_remaining': self.energy,
            'blooms_collected': len(self.bloom_collections),
            'reward_history': self.reward_history.copy(),
            'position_history': self.position_history.copy(),
            'energy_history': self.energy_history.copy(),
            'bloom_collections': self.bloom_collections.copy()
        }
