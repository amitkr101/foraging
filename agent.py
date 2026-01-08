"""
Agent with RNN controller using NEAT
"""
import neat
import numpy as np
from typing import List, Tuple


class RecurrentAgent:
    """Agent controlled by NEAT-evolved recurrent neural network"""
    
    def __init__(self, genome, config):
        self.genome = genome
        self.config = config
        self.net = neat.nn.RecurrentNetwork.create(genome, config)
        self.fitness = 0.0
        self.hidden_states_history = []
        
    def reset(self):
        """Reset agent's internal state"""
        self.net.reset()
        self.fitness = 0.0
        self.hidden_states_history = []
    
    def act(self, observation: np.ndarray) -> int:
        """
        Select action based on observation
        Returns: action index (0-4)
        """
        # Get network output
        output = self.net.activate(observation)
        
        # Record hidden states for analysis
        # NEAT RecurrentNetwork doesn't expose hidden states directly,
        # but we can store outputs for analysis
        self.hidden_states_history.append(output.copy())
        
        # Select action with highest activation
        action = np.argmax(output)
        return action
    
    def get_hidden_states(self) -> List[np.ndarray]:
        """Return history of hidden states for analysis"""
        return self.hidden_states_history.copy()


def create_neat_config(num_inputs: int, num_outputs: int = 5, hidden_size: int = 12) -> neat.Config:
    """
    Create NEAT configuration programmatically
    """
    # This will be loaded from config file instead
    pass


def evaluate_genome(genome, config, env, render=False, screen=None):
    """
    Evaluate a single genome in the environment
    Returns: fitness score
    """
    agent = RecurrentAgent(genome, config)
    agent.reset()
    
    obs = env.reset()
    done = False
    
    # If rendering, initialize pygame if not already done
    if render and screen is None:
        import pygame
        pygame.init()
        screen = pygame.display.set_mode((env.width, env.height))
        pygame.display.set_caption("Evolution in Progress")
    
    while not done:
        # Handle events to prevent freezing
        if render:
            import pygame
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return 0, [], env.get_metrics()
        
        action = agent.act(obs)
        obs, reward, done, info = env.step(action)
        agent.fitness += reward
        
        if render and screen is not None:
            env.render(screen)
            import pygame
            pygame.display.flip()
            # No delay here to keep it relatively fast, but you can see movement
    
    # Fitness is total reward minus energy penalties
    fitness = agent.fitness
    
    return fitness, agent.get_hidden_states(), env.get_metrics()
