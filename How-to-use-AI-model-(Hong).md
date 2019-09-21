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
use the function run_maze after initializing DeepQNetwork
```python
env.after(100, run_maze)
```
# Learn
using `learn(self)` to handling memory control and saving variables
```python
def learn(self):
        # check to replace target parameters
        if self.learn_step_counter % self.replace_target_iter == 0:
            self.sess.run(self.target_replace_op)
            print('\ntarget_params_replaced\n')
            self.saver.save(self.sess, export_dir)
            print('\saved model\n')
            

        # sample batch memory from all memory
        if self.memory_counter > self.memory_size:
            sample_index = np.random.choice(self.memory_size, size=self.batch_size)
        else:
            sample_index = (self.memory_counter, size=self.batch_size)
        batch_memory = self.memory[sample_index, :]

        _, cost = self.sess.run(
            [self._train_op, self.loss],
            feed_dict={
                self.s: batch_memory[:, :self.n_features],
                self.a: batch_memory[:, self.n_features],
                self.r: batch_memory[:, self.n_features + 1],
                self.s_: batch_memory[:, -self.n_features:],
            })

        self.cost_his.append(cost)

        # increasing epsilon
        self.epsilon = self.epsilon + self.epsilon_increment if self.epsilon < self.epsilon_max else self.epsilon_max
        self.learn_step_counter += 1
```
# Save or Load the model
Assume that there is a running session called "sess".<br>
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

