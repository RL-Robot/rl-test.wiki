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
`DeepQNetwork.choose_action(observation)`

#### Parameters
`choose_action()` requires the feature observed from environment (observation)  
```python
action = modelRL.choose_action(observation)
```
observation  - features with size as same as `number_of_features` defined while initializing `DeepQNetwork`  

**The observation can be a screen capture in most of the case and reshape into 1D array*

#### Return value
The features should be a 1D array from environment and action (1D array) will be returned


### Learn (Experience replay)
`DeepQNetwork.learn()` is use to let the AI learn when the process is running.

#### Parameters
No parameter required  
```python
modelRL.learn()
```

#### Return value
None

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