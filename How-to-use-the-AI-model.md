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
Provide the features (1D array) from environment and action (1D array) will be returned

### Learn (Experience replay)
before experience replay the experience must be generate first use this function store_transition(), and it store 200 step
```python
if (step > 200) and (step % 5 == 0):
                RL.learn()
```
after that the experience will replay each 5 step
here is the code in RL_brain.py which chose the experience for leaning 
```python
        if self.memory_counter > self.memory_size:
            sample_index = np.random.choice(self.memory_size, size=self.batch_size)
        else:
            sample_index = (self.memory_counter, size=self.batch_size)
        batch_memory = self.memory[sample_index, :]
```



### Save the model
before saving the model u can modify the save location by changing the var "export_dir" in RL_brain.py.
the model will save after the eval_net replaced the target_net

### Load the saved model
restore_model() can use after the DeepQNetwork have been created, if u didn't change the location of the model u can use this function without any changes.If you want to change the location you can change the var "export_dir" in RL_brain.py.
```python
    #RL.restore_model()
```





