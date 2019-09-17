### Initialization
Import the `DeepQNetwork` class first

```python
from RL_brain import DeepQNetwork
```

Then, initialize the class  
`DeepQNetwork` requires the number of action it can take (size of output)  
`DeepQNetwork` requires the number of features provided for finding the best action (size of input)  
```python
modelRL= DeepQNetwork(number_of_actions, number_of_features,
                      learning_rate=0.01,
                      reward_decay=0.9,
                      e_greedy=0.9,
                      replace_target_iter=200,  # 每 200 步替换一次 target_net 的参数
                      memory_size=2000, # 记忆上限
                      # output_graph=True   # 是否输出 tensorboard 文件
                      )
```
number_of_actions  - the expected size of output  
number_of_features - the expected size of input  
memory_size        - the total experience it will store and the experience older than this will be forgotten  

Now you can use the modelRL for responding to environment

### Take action
use the function run_maze after initializing DeepQNetwork
```python
env.after(100, run_maze)
```
#### description of run_maze
```python
### RL is the class name of DeepQNetwork
### env is the class name of Maze
def run_maze():
    #step count
    step = 0
    # restore_model
    # RL.restore_model()
    for episode in range(300):
        # initial observation from maze
        observation = env.reset()
        while True:
            # refresh env
            env.render()

            # RL choose action based on observation
            action = RL.choose_action(observation)

            # RL take action and get next observation and reward
            observation_, reward, done = env.step(action)

            #save step into memory as experience for future learning
            RL.store_transition(observation, action, reward, observation_)
           
            if (step > 200) and (step % 5 == 0):
                RL.learn()

            # swap observation
            observation = observation_

            # break while loop when end of this episode
            if done:
                break
            step += 1

    # end of game
    print('game over')
    env.destroy()
```
Provide the features (1D array) from environment and action (1D array) will be returned

### Learn (Experience replay)
In class DeepQNetwork there have a function learn(self), this function can be use for training using the step stored in the memory, before using this function make sure the stored step are over 200.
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

### Save the model
To save an model, you can use the save_model method bundle in the RL_brain.py.

The method require user to input your model and the file name you want to save as, then the method will save the entire model as HDF5 file. This method will not return any value, but it will print out information of the model using the summary() function in TensorFlow.
```python
    # Example
    RL.save_model(model, 'my_model')

    # Output Text:
    Model: "sequential_6"
    _________________________________________________________________
    Layer (type)                 Output Shape              Param #   
    =================================================================
    dense_12 (Dense)             (None, 512)               401920    
    _________________________________________________________________
    dropout_6 (Dropout)          (None, 512)               0         
    _________________________________________________________________
    dense_13 (Dense)             (None, 10)                5130      
    =================================================================
    Total params: 407,050
    Trainable params: 407,050
    Non-trainable params: 0
    _________________________________________________________________

    # Output file: 'my_model.h5'(should be saved in the directory which are defined at RL_brain.py)
```
Before saving the model u can modify the save location by changing the var "export_dir" in RL_brain.py.
the model will save after the eval_net replaced the target_net

### Load the saved model
restore_model() can use after the DeepQNetwork have been created, if u didn't change the location of the model u can use this function without any changes.If you want to change the location you can change the var "export_dir" in RL_brain.py.
```python
    #RL.restore_model()
```





