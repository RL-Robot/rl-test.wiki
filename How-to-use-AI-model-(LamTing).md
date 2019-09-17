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


### Learn (Experience replay)
```python


```
***
### Save the model

```python
    
```

### Load the saved model

```python

```
