# Initialize the DeepQNetwork Class
## Import
```python 
from RL_brain import DeepQNetwork
```

## DeepQNetwork() Parameters 
* `number_of_actions(number)` #Size of Output
* `number_of_features(number)` #Size of Input
* `learning_rate(0~1)` 
* `reward_decay(0~1)` 
* `e_greedy(0~1)` # Epsilon Greedy - Probability of choosing an action by random rather than by value comparison 
* `replace_target_iter(number)`  #Steps required to replace the target_net parameter
* `memory_size`  #Upper memory limit
* `output_graph(Boolean)`  #Whether to output tensorboard file
>Example.
```python 
    env = Maze()  # Maze from maze_env
    RL = DeepQNetwork(env.n_actions, env.n_features,
                      learning_rate=0.01,
                      reward_decay=0.9,
                      e_greedy=0.9,
                      replace_target_iter=200, 
                      memory_size=2000, 
                      output_graph=True
                      )
```
# Take action
# Learn
# Save the model
 The model will be auto save when target_net have been updated in ./save_model
# Load the saved model