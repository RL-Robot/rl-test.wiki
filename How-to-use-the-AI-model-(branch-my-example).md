## Initialization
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

## Take action
`DeepQNetwork.choose_action(feature_observation_from_environment)`

### Parameters
The method requires the feature observed from environment (observation)  
```python
action = modelRL.choose_action(observation)
```
observation  - features with size as same as `number_of_features` defined while initializing `DeepQNetwork`  

**The observation can be a screen capture in most of the case and reshape into 1D array*

### Return value
The features should be a 1D array from environment and action (1D array) will be returned


## Learn (Experience replay)
`DeepQNetwork.learn()` is use to let the AI learn when the process is running.

### Parameters
No parameter required  
```python
modelRL.learn()
```

### Return value
None

## Save the model
To save an AI model, you can use the save_model method bundle in the RL_brain.py.
`DeepQNetwork.save_model(file_path)` 

### Parameters
The method requires the file name to save as, then the method will save the entire model as HDF5 file.
```python
# Example
modelRL.save_model(file_path='my_model')
```
file_path  - the path where the model will be saved

### Return value
None

This method will not return any value, 'my_model.h5' should now be saved in the `file_path`


## Load the saved model
`DeepQNetwork.restore_model(file_path)` 

### Parameters
The method requires the file name the model saved as
```python
modelRL.restore_model(file_path)
```
file_path  - the path where the model was saved

The modelRL object now loaded with the saved model and ready to do prediction

### Return value
None