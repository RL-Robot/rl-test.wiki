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
# Save or Load the model
Assume that there is a session called "sess" running.<br>
## Save variables
using `tf.train.Saver().save`

```python
# Add ops to save and restore all the variables.
saver = tf.train.Saver()
```

```python
# Save the variables to disk.
save_path = saver.save(sess, "/tmp/model.ckpt")
print("Model saved in path: %s" % save_path)
```

## Restore variables
using `tf.train.Saver().restore`
```python
# Restore variables from disk.
  saver.restore(sess, "/tmp/model.ckpt")
```

